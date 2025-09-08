import argparse
import os
import numpy as np

import torch
from rdkit import Chem


from src import const
from src.datasets import (
    collate, get_dataloader, parse_pocket_from_pdb, parse_molecule_from_rdkit, 
    merge_pocket_ligand_graphs_design, merge_pocket_ligand_graphs_docking
)
from src.lightning import MedusaFlowModel
from src.utils import FoundNaNException, set_deterministic
from tqdm import tqdm
import time

# Global constants
N_DIMS = 3

parser = argparse.ArgumentParser()
parser.add_argument(
    'pocket', action='store', type=str,
    help='Path to the file with pocket atoms (.pdb)'
)
parser.add_argument(
    'ligand', action='store', type=str, nargs='?', default=None,
    help='Path to ligand file (required for docking mode)'
)
parser.add_argument(
    'output', action='store', type=str,
    help='Output directory (must end with .sdf)'
)
parser.add_argument(
    '--model', action='store', type=str, required=False,
    help='Path to the MedusaFlow model (optional, will use default based on mode)'
)
parser.add_argument(
    '--size', action='store', type=str, required=False, default='20',
    help='Compound size (int) or allowed size boundaries (comma-separated integers) or path to the size prediction model'
)
parser.add_argument(
    '--n_samples', action='store', type=int, required=False, default=5,
    help='Number of compounds to generate'
)
parser.add_argument(
    '--random_seed', action='store', type=int, required=False, default=None,
    help='Random seed'
)
parser.add_argument(
    '--trajectory', action='store', type=str, required=False, default=None,
    help='trajectory directory'
)
parser.add_argument(
    '--mode', action='store', type=str, required=False, default='design',
    choices=['design', 'docking'],
    help='Mode: design (generate new molecules) or docking (update existing ligand positions)'
)

def save_xyz_file(path, one_hot, positions, node_mask, names, metadata=None, append=False):
    idx2atom = const.IDX2ATOM

    for batch_i in range(one_hot.size(0)):
        mask = node_mask[batch_i].squeeze()
        n_atoms = mask.sum()
        atom_idx = torch.where(mask)[0]

        if append:
            f = open(os.path.join(path, f'{names[batch_i]}.xyz'), "a")
        else:
            f = open(os.path.join(path, f'{names[batch_i]}.xyz'), "w")

        f.write("%d\n" % n_atoms)
        if metadata is not None:
            f.write("%s\n" % ','.join([f"{k}:{v}" for k, v in metadata.items()]))
        else:
            f.write("\n")
        atoms = torch.argmax(one_hot[batch_i], dim=1)
        for atom_i in atom_idx:
            atom = atoms[atom_i].item()
            atom = idx2atom[atom]
            f.write("%s %.9f %.9f %.9f\n" % (
                atom, positions[batch_i, atom_i, 0], positions[batch_i, atom_i, 1], positions[batch_i, atom_i, 2]
            ))
        f.close()

def read_molecule(path):
    if path.endswith('.pdb'):
        return Chem.MolFromPDBFile(path, sanitize=False, removeHs=True)
    elif path.endswith('.mol'):
        return Chem.MolFromMolFile(path, sanitize=False, removeHs=True)
    elif path.endswith('.mol2'):
        return Chem.MolFromMol2File(path, sanitize=False, removeHs=True)
    elif path.endswith('.sdf'):
        return Chem.SDMolSupplier(path, sanitize=False, removeHs=True)[0]
    raise Exception('Unknown file extension')

def save_pdb_file(path, one_hot, positions, node_mask, names):
    idx2atom = const.IDX2ATOM
    # path already includes the .pdb extension
    with open(path, 'w') as f:
        for batch_i in range(one_hot.size(0)):
            mask = node_mask[batch_i].squeeze()
            atom_idx = torch.where(mask)[0]
            atoms = torch.argmax(one_hot[batch_i], dim=1)
            
            # Write MODEL header
            f.write(f"MODEL     {batch_i+1}\n")
            f.write(f"REMARK 350 Generated from {names[batch_i]}\n")
            
            # Write atoms
            for serial, atom_i in enumerate(atom_idx, start=1):
                atom_type = idx2atom[atoms[atom_i].item()]
                x, y, z = positions[batch_i, atom_i].tolist()
                
                # Format PDB ATOM line (PDB format specification)
                f.write(
                    "ATOM  {serial:5d} {atom_type:4s} UNK     1    {x:8.3f}{y:8.3f}{z:8.3f}"
                    "  1.00  0.00          {atom_type:>2s}\n".format(
                        serial=serial,
                        atom_type=atom_type,
                        x=x,
                        y=y,
                        z=z
                    )
                )
            
            # Close model section
            f.write("ENDMDL\n")
        
        # Final PDB end marker
        f.write("END\n")

def record_trajectories(trajectory_file, imol, chain, node_mask, ignore_node_type=False):
    # batch_indices, mol_indices = utils.get_batch_idx_for_animation(self.batch_size, batch_i)
    nframes, batch, n_atoms, n_dims = chain.shape
    # print(chain_batch.shape)
    
    # chain_batch shape: (nframes, batch, n_atoms, n_dims)
    # Reshape to: (nframes * batch, n_atoms, n_dims)
    if ignore_node_type:
        # nframes, batch, n_atoms, const.N_ATOM_TYPES
        one_hot = torch.ones(nframes*batch, n_atoms, const.N_ATOM_TYPES)
    else:
        one_hot = chain[:, :, :, 3+const.N_RESIDUE_TYPES:].reshape(-1, n_atoms, const.N_ATOM_TYPES)
    positions = chain[:, :, :, :3].reshape(-1, n_atoms, 3)
    node_mask = node_mask.squeeze().repeat(nframes, 1)
    all_names = [f'mol_{imol + bi:03d}_{j:03d}' for bi in range(batch) for j in range(nframes)]
    
    # Save all trajectories to a single PDB file
    save_pdb_file(trajectory_file, one_hot, positions, node_mask, all_names)

def get_sssr_rings(mol):
    sssr_rings = Chem.GetSymmSSSR(mol)  # Get SSSR rings
    return [list(ring) for ring in sssr_rings]

def prepare_single_dataset(pocket_path, device, mode='design', ligand_path=None, mol_size=None):
    """Prepare dataset for single pocket/ligand pair"""
    
    # Read pocket
    if pocket_path is not None:
        pocket_extension = pocket_path.split('.')[-1]
        if pocket_extension != 'pdb':
            print('Please upload the pocket file in .pdb format')
            return
        try:
            print('Reading pocket:', pocket_path)
            with open(pocket_path, 'r') as f:
                pdb_content = f.read()
        except Exception as e:
            print(f'Could not read the file with pocket: {e}')
            return
        
        # Parse pocket
        pocket_coords, pocket_one_hot, pocket_edge_index, pocket_edge_attr = parse_pocket_from_pdb(pdb_content)
        pocket_pos = np.array(pocket_coords, dtype=np.float32)
    
    if mode == 'design':
        # For design mode, we need to create ligand template with specified size
        if mol_size is None:
            print('mol_size is required for design mode')
            return
        
        mol_size = int(mol_size)
        print(f'Creating ligand template with {mol_size} atoms for design mode')
        
        # Create ligand template with specified size
        # Use random positions and default atom types (carbon)
        ligand_pos = np.random.randn(mol_size, 3).astype(np.float32) * 2.0  # Random positions around origin
        ligand_one_hot = np.zeros((mol_size, const.N_ATOM_TYPES), dtype=np.float32)
        ligand_one_hot[:, const.ATOM2IDX['C']] = 1.0  # Default to carbon atoms
        
        # Create ligand edge information (fully connected for design mode)
        ligand_edge_index = []
        ligand_edge_attr = []
        for i in range(mol_size):
            for j in range(mol_size):
                if i != j:  # exclude self-loops
                    ligand_edge_index.append([i, j])
                    # Calculate distance
                    distance = np.linalg.norm(ligand_pos[i] - ligand_pos[j])
                    # Default to single bond for all edges
                    bond_features = np.zeros(const.N_BOND_TYPES)
                    bond_features[const.BOND2IDX[Chem.rdchem.BondType.SINGLE]] = 1.0
                    ligand_edge_attr.append(np.concatenate([[distance], bond_features]))
        
        ligand_edge_index = np.array(ligand_edge_index).T if ligand_edge_index else np.zeros((2, 0), dtype=np.int64)
        ligand_edge_attr = np.array(ligand_edge_attr) if ligand_edge_attr else np.zeros((0, 1 + const.N_BOND_TYPES), dtype=np.float32)
        
        # Merge graphs for design mode
        merged_data = merge_pocket_ligand_graphs_design(
            pocket_pos=pocket_pos,
            pocket_one_hot=pocket_one_hot,
            pocket_edge_index=pocket_edge_index,
            pocket_edge_attr=pocket_edge_attr,
            ligand_pos=ligand_pos,
            ligand_one_hot=ligand_one_hot,
            ligand_edge_index=ligand_edge_index,
            ligand_edge_attr=ligand_edge_attr,
            device=device,
            coords_only=True  # Default to True: fix ligand atoms to carbon only
        )
        
    else:  # docking mode
        # Read ligand
        if ligand_path is None:
            print('Ligand path is required for docking mode')
            return
        
        try:
            print('Reading ligand:', ligand_path)
            mol = read_molecule(ligand_path)
            if mol is None:
                print(f'Could not read ligand file: {ligand_path}')
                return
        except Exception as e:
            print(f'Could not read the ligand file: {e}')
            return
        
        # Parse ligand
        ligand_pos, ligand_one_hot, ligand_edge_index, ligand_edge_attr = parse_molecule_from_rdkit(mol)
        
        # Merge graphs for docking mode
        merged_data = merge_pocket_ligand_graphs_docking(
            pocket_pos=pocket_pos,
            pocket_one_hot=pocket_one_hot,
            pocket_edge_index=pocket_edge_index,
            pocket_edge_attr=pocket_edge_attr,
            ligand_pos=ligand_pos,
            ligand_one_hot=ligand_one_hot,
            ligand_edge_index=ligand_edge_index,
            ligand_edge_attr=ligand_edge_attr,
            device=device
        )
    
    # Add name
    merged_data['name'] = '0'
    
    dataset = [merged_data]
    
    # Create a simple dataset class for single pocket data
    class SimpleDataset:
        def __init__(self, data, device):
            self.data = data
            self.device = device
        
        def __len__(self):
            return len(self.data)
        
        def __getitem__(self, idx):
            return self.data[idx]
    
    return SimpleDataset(dataset, device)

def design_ligands(dataset, model, output_file, n_samples, mol_size, random_seed, trajectory, device, mode='design', ligand_path=None):

    if random_seed is not None:
        set_deterministic(random_seed)

    if mode == 'design':
        print(f'Will generate compounds with {mol_size} atoms')
        mol_size = int(mol_size)
        
        def sample_fn(_data):
            return torch.ones(_data['positions'].shape[0], device=device, dtype=const.TORCH_INT) * mol_size
    else:  # docking mode
        print(f'Will update ligand positions for docking')
        if ligand_path is None:
            raise ValueError("Ligand path is required for docking mode")
        
        original_ligand = read_molecule(ligand_path)
        if original_ligand is None:
            raise ValueError(f"Could not read ligand file: {ligand_path}")
        
        def sample_fn(_data):
            # For docking, we use the number of atoms in the original ligand
            return torch.ones(_data['positions'].shape[0], device=device, dtype=const.TORCH_INT) * original_ligand.GetNumAtoms()

    medusa_flow_model = MedusaFlowModel.load_from_checkpoint(model, map_location=device).eval().to(device)

    dataloader = get_dataloader(
        dataset, batch_size=1, collate_fn=collate
    )

    # Sampling
    print('Sampling...')
    bar = tqdm(total=n_samples*len(dataset), desc='Sampling', unit='molecule')

    for data in dataloader:
        start_time = time.time()
        name = data['name'][0]
        imol = 0

        while imol < n_samples:
            bar.set_postfix({
                'Generated': imol
            })

            try:
                pred, chain = medusa_flow_model.sample_chain(data, sample_fn=sample_fn, keep_frames=50)
            except FoundNaNException:
                continue
            
            node_mask = data['node_mask']
            node_mask[torch.where(data['protein_mask'])] = 0

            if mode == 'design':
                # h = F.one_hot(torch.argmax(h, dim=2), const.N_ATOM_TYPES).float() * ligand_node_mask
                # mol = build_molecules(h, x, ligand_node_mask)[0]
                for i in range(len(pred)):
                    pocket_length = int(data['protein_mask'][i].sum())
                    ligand_length = int(node_mask[i].sum())
                    print('pocket_length, ligand_length:', pocket_length, ligand_length)
                    xi = pred[i, pocket_length:pocket_length+ligand_length, :N_DIMS]
                    hi = pred[i, pocket_length:pocket_length+ligand_length, N_DIMS+const.N_RESIDUE_TYPES:]
                    mol = build_molecules_design(hi, xi)
            else:  # docking mode
                for i in range(len(pred)):
                    pocket_length = int(data['protein_mask'][i].sum())
                    ligand_length = int(node_mask[i].sum())
                    xi = pred[i, pocket_length:pocket_length+ligand_length, :N_DIMS]
                    hi = pred[i, pocket_length:pocket_length+ligand_length, N_DIMS+const.N_RESIDUE_TYPES:]
                    mol = build_molecules_docking(hi, xi, original_ligand)

            if trajectory is not None:
                record_trajectories(trajectory, imol, chain, node_mask, ignore_node_type=mode=='docking')

            # Save molecule directly to SDF file
            if mol is not None:
                if imol == 0:
                    # First molecule - create new file
                    Chem.MolToMolFile(mol, output_file)
                else:
                    # Append to existing file
                    with Chem.SDWriter(output_file, append=True) as writer:
                        writer.write(mol)

            imol += 1
            bar.update(1)

        tqdm.write(f'Finished sampling for {name}')
        tqdm.write(f'Generated molecules: {imol}')
        tqdm.write(f'Output file: {output_file}')
        tqdm.write(f'Duration: {time.time() - start_time}')


def create_conformer(coords):
    """Create RDKit conformer from coordinates"""
    conformer = Chem.Conformer()
    for i, (x, y, z) in enumerate(coords):
        conformer.SetAtomPosition(i, Chem.rdGeometry.Point3D(x, y, z))
    return conformer

def build_molecules_design(hi, xi, margins=const.MARGINS_EDM):
    """Build molecules in design mode from predicted atom types and positions"""
    atom_types = torch.argmax(hi, dim=1).detach().cpu()
    positions = xi.detach().cpu()
    
    # Build molecule directly
    mol = Chem.RWMol()
    idx2atom = const.IDX2ATOM
    
    # Add atoms
    for atom_type in atom_types:
        atom_name = idx2atom[atom_type.item()]
        mol.AddAtom(Chem.Atom('C' if atom_name == 'X' else atom_name))
    
    # Calculate distances and add bonds
    dists = torch.cdist(positions.unsqueeze(0), positions.unsqueeze(0), p=2).squeeze(0)
    for i in range(len(positions)):
        for j in range(i):
            pair = sorted([atom_types[i], atom_types[j]])
            order = get_bond_order(idx2atom[pair[0].item()], idx2atom[pair[1].item()], dists[i, j], margins=margins)
            if order > 0:
                mol.AddBond(i, j, const.BOND_DICT[order])
    
    mol.AddConformer(create_conformer(positions.numpy().astype(np.float64)))
    return mol

def get_bond_order(atom1, atom2, distance, check_exists=True, margins=const.MARGINS_EDM):
    """Determine bond order based on atom types and distance"""
    # Remove the incorrect distance scaling
    distance = 100 * distance  # This was causing the problem
    
    if check_exists:
        if atom1 not in const.BONDS_1:
            return 0
        if atom2 not in const.BONDS_1[atom1]:
            return 0

    # Check for single bonds
    if distance < const.BONDS_1[atom1][atom2] + margins[0]:
        # Check for double bonds
        if atom1 in const.BONDS_2 and atom2 in const.BONDS_2[atom1]:
            thr_bond2 = const.BONDS_2[atom1][atom2] + margins[1]
            if distance < thr_bond2:
                # Check for triple bonds
                if atom1 in const.BONDS_3 and atom2 in const.BONDS_3[atom1]:
                    thr_bond3 = const.BONDS_3[atom1][atom2] + margins[2]
                    if distance < thr_bond3:
                        return 3  # Triple
                return 2  # Double
        return 1  # Single
    return 0  # No bond

def build_molecules_docking(hi, xi, original_ligand):
    """Build molecules in docking mode by updating positions of existing ligand atoms"""
    # Convert one-hot encoded features to atom types (though we don't use them in docking)
    positions = xi.detach().cpu()
    
    # Create a copy of the original ligand
    mol = Chem.RWMol(original_ligand)
    
    # Update atom positions directly
    conf = mol.GetConformer()
    for atom_idx in range(len(positions)):
        pos = positions[atom_idx]
        conf.SetAtomPosition(atom_idx, (pos[0].item(), pos[1].item(), pos[2].item()))
    
    return mol

if __name__ == '__main__':
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f'Using device: {device}')

    # Validate output file extension
    if not args.output.endswith('.sdf'):
        raise ValueError('Output file must end with .sdf')

    # Validate mode-specific requirements
    if args.mode == 'docking' and args.ligand is None:
        raise ValueError('ligand argument is required for docking mode')
    
    # Set default model based on mode if not provided
    if args.model is None:
        if args.mode == 'design':
            # args.model = './models/moad_design_bs64_date28-08_time19-57-41.041115/last.ckpt'
            args.model = './models/moad_design_bs64_date06-09_time23-59-59.561088/last.ckpt'
        else:  # docking mode
            args.model = './models/moad_docking_bs64_date04-09_time11-32-46.213997/last.ckpt'
            # args.model = './models/moad_docking_bs64_date28-08_time19-57-25.340004/last.ckpt'
    
    print(f'Using model: {args.model}')
    
    # Prepare dataset from pocket
    dataset = prepare_single_dataset(args.pocket, device, mode=args.mode, ligand_path=args.ligand, mol_size=args.size)

    design_ligands(
        dataset=dataset,
        model=args.model,
        output_file=args.output,
        n_samples=args.n_samples,
        mol_size=args.size,
        random_seed=args.random_seed,
        trajectory=args.trajectory,
        device=device,
        mode=args.mode,
        ligand_path=args.ligand
    )
