import argparse
import os
import numpy as np

import torch
from rdkit import Chem


from src import const
from src.datasets import (
    collate, get_dataloader, parse_pocket_from_pdb, parse_molecule_from_rdkit, 
    merge_pocket_ligand_graphs_design3, merge_pocket_ligand_graphs_docking, merge_pocket_ligand_graphs_design2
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
    help='Path to ligand file (required for docking mode, optional for design3/design2)'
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
    '--mode', action='store', type=str, required=False, default='docking',
    choices=['design3', 'docking', 'design2'],
    help='Mode: design3 (generate new molecules) or docking (update existing ligand positions) or design2 (generate new molecules)'
)
parser.add_argument(
    '--steps', action='store', type=int, required=False, default=None,
    help='Override sampling steps (frames); if None, use model default'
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

def get_mode_class(mode):
    """Get the appropriate mode class based on mode string"""
    mode_classes = {
        'design3': Design3Mode,
        'docking': DockingMode,
        'design2': Design2Mode
    }
    return mode_classes.get(mode)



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
        atom_idx = int(atom_type.item())
        atom_name = idx2atom.get(atom_idx, 'X')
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

def build_molecules_design2(hi, edge_index, edge_mask, pred_edge, pocket_length, ligand_length):
    atom_types = torch.argmax(hi, dim=1).detach().cpu()

    edge_mask_flat = edge_mask.squeeze(-1).bool() if edge_mask is not None and edge_mask.dim() == 2 \
        else (edge_mask.bool() if edge_mask is not None else torch.ones(edge_index.shape[0], dtype=torch.bool, device=edge_index.device))

    valid_edge_index = edge_index[edge_mask_flat]
    
    # Convert dense pred_edge (n, n, edge_nf) to sparse format (n_edges, edge_nf)
    if pred_edge.dim() == 3:  # dense format (n, n, edge_nf)
        n_edges = edge_index.shape[0]
        pred_edge_sparse = torch.zeros(n_edges, pred_edge.shape[-1], device=pred_edge.device)
        for e in range(n_edges):
            u, v = edge_index[e, 0], edge_index[e, 1]
            pred_edge_sparse[e] = pred_edge[u, v]
        valid_pred_edge = pred_edge_sparse[edge_mask_flat]
    else:  # already sparse format
        valid_pred_edge = pred_edge[edge_mask_flat]

    lig_mask = (valid_edge_index[:, 0] >= pocket_length) & (valid_edge_index[:, 1] >= pocket_length)
    lig_edges = (valid_edge_index[lig_mask] - pocket_length).detach().cpu().numpy()
    lig_logits = valid_pred_edge[lig_mask].detach().cpu()

    bond_logits_by_pair = {}
    for e_idx, (u, v) in enumerate(lig_edges):
        a, b = (int(u), int(v)) if int(u) < int(v) else (int(v), int(u))
        bond_logits_by_pair[(a, b)] = lig_logits[e_idx]

    mol = Chem.RWMol()
    idx2atom = const.IDX2ATOM
    for atom_type in atom_types:
        atom_idx = int(atom_type.item())
        atom_name = idx2atom.get(atom_idx, 'X')
        mol.AddAtom(Chem.Atom('C' if atom_name == 'X' else atom_name))

    for j in range(ligand_length):
        for k in range(j + 1, ligand_length):
            logits = bond_logits_by_pair.get((j, k))
            if logits is None:
                continue
            pred_idx = int(torch.argmax(logits).item())
            if pred_idx >= const.N_BOND_TYPES:
                continue
            bond_type = const.IDX2BOND[pred_idx]
            if bond_type != 'UNKNOWN' and bond_type != 0:
                try:
                    mol.AddBond(j, k, bond_type)
                except:
                    pass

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


def read_pocket(pocket_path):
    """Common pocket reading functionality"""
    if pocket_path is not None:
        pocket_extension = pocket_path.split('.')[-1]
        if pocket_extension != 'pdb':
            print('Please upload the pocket file in .pdb format')
            return None
        try:
            print('Reading pocket:', pocket_path)
            with open(pocket_path, 'r') as f:
                pdb_content = f.read()
        except Exception as e:
            print(f'Could not read the file with pocket: {e}')
            return None
        
        pocket_coords, pocket_one_hot, pocket_edge_index, pocket_edge_attr = parse_pocket_from_pdb(pdb_content)
        pocket_pos = np.array(pocket_coords, dtype=np.float32)
        return pocket_pos, pocket_one_hot, pocket_edge_index, pocket_edge_attr
    return None

def read_ligand(ligand_path):
    """Common ligand reading functionality"""
    try:
        print('Reading ligand:', ligand_path)
        mol = read_molecule(ligand_path)
        if mol is None:
            print(f'Could not read ligand file: {ligand_path}')
            return None
    except Exception as e:
        print(f'Could not read the ligand file: {e}')
        return None
    
    ligand_pos, ligand_one_hot, ligand_edge_index, ligand_edge_attr = parse_molecule_from_rdkit(mol)
    return ligand_pos, ligand_one_hot, ligand_edge_index, ligand_edge_attr, mol

def create_simple_dataset(merged_data, device):
    """Create a simple dataset from merged data"""
    class SimpleDataset:
        def __init__(self, data, device):
            self.data = data
            self.device = device
        
        def __len__(self):
            return len(self.data)
        
        def __getitem__(self, idx):
            return self.data[idx]
    
    merged_data['name'] = '0'
    dataset = [merged_data]
    return SimpleDataset(dataset, device)


class Design3Mode:
    """Design3 mode: generate new molecules with specified size"""
    
    def __init__(self, device, args):
        self.device = device
        self.args = args
        
        # Initialize random seed
        if self.args.random_seed is not None:
            set_deterministic(self.args.random_seed)

        print(f'Will generate compounds with {self.args.size} atoms')
        
        # Setup for design3 mode
        self.args.size = int(self.args.size)
        
        # Load model (expensive operation, do once)
        self.medusa_flow_model = MedusaFlowModel.load_from_checkpoint(self.args.model, map_location=self.device).eval().to(self.device)

        # Prepare dataset (expensive operation, do once)
        self.dataset = self.prepare_dataset(self.args.pocket, self.args.size)
        if self.dataset is None:
            raise ValueError("Failed to prepare dataset")

        # Create dataloader (can be reused)
        self.dataloader = get_dataloader(self.dataset, batch_size=1, collate_fn=collate)
    
    def run(self):
        """Run design3 mode: generate new molecules with specified size"""
        # Sampling
        print('Sampling...')
        bar = tqdm(total=self.args.n_samples*len(self.dataset), desc='Sampling', unit='molecule')

        for data in self.dataloader:
            start_time = time.time()
            name = data['name'][0]
            imol = 0

            while imol < self.args.n_samples:
                bar.set_postfix({'Generated': imol})

                try:
                    pred, chain = self.medusa_flow_model.sample_chain(data, keep_frames=50, steps=self.args.steps)
                except FoundNaNException:
                    continue

                node_mask = data['node_mask']
                node_sample_mask = data['node_sample_mask']

                for i in range(len(pred)):
                    node_length = int(node_mask[i].sum())
                    ligand_length = int(node_sample_mask[i].sum())
                    pocket_length = node_length - ligand_length
                    print('pocket_length, ligand_length:', pocket_length, ligand_length)
                    xi = pred[i, pocket_length:node_length, :N_DIMS]
                    hi = pred[i, pocket_length:node_length, N_DIMS+const.N_RESIDUE_TYPES:]
                    
                    # Build molecule using design3 method
                    mol = build_molecules_design(hi, xi)

                if self.args.trajectory is not None:
                    record_trajectories(self.args.trajectory, imol, chain, node_sample_mask, ignore_node_type=False)

                # Save molecule directly to SDF file
                if mol is not None:
                    if imol == 0:
                        Chem.MolToMolFile(mol, self.args.output)
                    else:
                        with Chem.SDWriter(self.args.output, append=True) as writer:
                            writer.write(mol)

                imol += 1
                bar.update(1)

            tqdm.write(f'Finished sampling for {name}')
            tqdm.write(f'Generated molecules: {imol}')
            tqdm.write(f'Output file: {self.args.output}')
            tqdm.write(f'Duration: {time.time() - start_time}')
    
    def prepare_dataset(self, pocket_path, mol_size):
        pocket_data = read_pocket(pocket_path)
        if pocket_data is None:
            return None
        
        pocket_pos, pocket_one_hot, pocket_edge_index, pocket_edge_attr = pocket_data
        
        self.args.size = int(self.args.size)
        print(f'Creating ligand template with {self.args.size} atoms for design3 mode')
        
        # Create ligand template with specified size
        ligand_pos = np.random.randn(self.args.size, 3).astype(np.float32) * 2.0
        ligand_one_hot = np.zeros((self.args.size, const.N_ATOM_TYPES), dtype=np.float32)
        ligand_one_hot[:, const.ATOM2IDX['C']] = 1.0
        
        # Create ligand edge information
        ligand_edge_index = []
        ligand_edge_attr = []
        for i in range(self.args.size):
            for j in range(self.args.size):
                if i != j:
                    ligand_edge_index.append([i, j])
                    bond_features = np.zeros(const.N_BOND_TYPES)
                    bond_features[const.BOND2IDX[Chem.rdchem.BondType.SINGLE]] = 1.0
                    ligand_edge_attr.append(bond_features)
        
        ligand_edge_index = np.array(ligand_edge_index).T if ligand_edge_index else np.zeros((2, 0), dtype=np.int64)
        ligand_edge_attr = np.array(ligand_edge_attr) if ligand_edge_attr else np.zeros((0, 1 + const.N_BOND_TYPES), dtype=np.float32)
        
        merged_data = merge_pocket_ligand_graphs_design3(
            pocket_pos=pocket_pos,
            pocket_one_hot=pocket_one_hot,
            pocket_edge_index=pocket_edge_index,
            pocket_edge_attr=pocket_edge_attr,
            ligand_pos=ligand_pos,
            ligand_one_hot=ligand_one_hot,
            ligand_edge_index=ligand_edge_index,
            ligand_edge_attr=ligand_edge_attr,
            device=self.device
        )
        
        return create_simple_dataset(merged_data, self.device)


class DockingMode:
    """Docking mode: update existing ligand positions"""
    
    def __init__(self, device, args):
        self.device = device
        self.args = args
        
        # Initialize random seed
        if self.args.random_seed is not None:
            set_deterministic(self.args.random_seed)

        print('Will update ligand positions for docking')
        
        # Setup for docking mode - read original ligand (expensive operation, do once)
        if self.args.ligand is None:
            raise ValueError("Ligand path is required for docking mode")
        self.original_ligand = read_molecule(self.args.ligand)
        if self.original_ligand is None:
            raise ValueError(f"Could not read ligand file: {self.args.ligand}")
        
        # Load model (expensive operation, do once)
        self.medusa_flow_model = MedusaFlowModel.load_from_checkpoint(self.args.model, map_location=self.device).eval().to(self.device)

        # Prepare dataset (expensive operation, do once)
        self.dataset = self.prepare_dataset(self.args.pocket, self.args.ligand)
        if self.dataset is None:
            raise ValueError("Failed to prepare dataset")

        # Create dataloader (can be reused)
        self.dataloader = get_dataloader(self.dataset, batch_size=1, collate_fn=collate)
    
    def run(self):
        """Run docking mode: update existing ligand positions"""
        # Sampling
        print('Sampling...')
        bar = tqdm(total=self.args.n_samples*len(self.dataset), desc='Sampling', unit='molecule')

        for data in self.dataloader:
            start_time = time.time()
            name = data['name'][0]
            imol = 0

            while imol < self.args.n_samples:
                bar.set_postfix({'Generated': imol})

                try:
                    pred, chain = self.medusa_flow_model.sample_chain(data, keep_frames=50, steps=self.args.steps)
                except FoundNaNException:
                    continue

                node_mask = data['node_mask']
                node_sample_mask = data['node_sample_mask']

                for i in range(len(pred)):
                    node_length = int(node_mask[i].sum())
                    ligand_length = int(node_sample_mask[i].sum())
                    pocket_length = node_length - ligand_length
                    print('pocket_length, ligand_length:', pocket_length, ligand_length)
                    xi = pred[i, pocket_length:node_length, :N_DIMS]
                    hi = pred[i, pocket_length:node_length, N_DIMS+const.N_RESIDUE_TYPES:]
                    
                    # Build molecule using docking method
                    mol = build_molecules_docking(hi, xi, self.original_ligand)

                if self.args.trajectory is not None:
                    record_trajectories(self.args.trajectory, imol, chain, node_sample_mask, ignore_node_type=True)

                # Save molecule directly to SDF file
                if mol is not None:
                    if imol == 0:
                        Chem.MolToMolFile(mol, self.args.output)
                    else:
                        with Chem.SDWriter(self.args.output, append=True) as writer:
                            writer.write(mol)

                imol += 1
                bar.update(1)

            tqdm.write(f'Finished sampling for {name}')
            tqdm.write(f'Generated molecules: {imol}')
            tqdm.write(f'Output file: {self.args.output}')
            tqdm.write(f'Duration: {time.time() - start_time}')
    
    def prepare_dataset(self, pocket_path, ligand_path=None, mol_size=None):
        pocket_data = read_pocket(pocket_path)
        if pocket_data is None:
            return None
        
        pocket_pos, pocket_one_hot, pocket_edge_index, pocket_edge_attr = pocket_data
        
        ligand_data = read_ligand(self.args.ligand)
        if ligand_data is None:
            return None
        
        ligand_pos, ligand_one_hot, ligand_edge_index, ligand_edge_attr, original_ligand = ligand_data
        
        merged_data = merge_pocket_ligand_graphs_docking(
            pocket_pos=pocket_pos,
            pocket_one_hot=pocket_one_hot,
            pocket_edge_index=pocket_edge_index,
            pocket_edge_attr=pocket_edge_attr,
            ligand_pos=ligand_pos,
            ligand_one_hot=ligand_one_hot,
            ligand_edge_index=ligand_edge_index,
            ligand_edge_attr=ligand_edge_attr,
            device=self.device
        )
        
        return create_simple_dataset(merged_data, self.device)


class Design2Mode:
    """Design2 mode: generate new molecules based on existing ligand"""
    
    def __init__(self, device, args):
        self.device = device
        self.args = args
        
        # Initialize random seed
        if self.args.random_seed is not None:
            set_deterministic(self.args.random_seed)

        print(f'Will generate compounds with {self.args.size} atoms')
        
        # Setup for design2 mode
        self.args.size = int(self.args.size)
        
        # Load model (expensive operation, do once)
        self.medusa_flow_model = MedusaFlowModel.load_from_checkpoint(self.args.model, map_location=self.device).eval().to(self.device)

        # Prepare dataset (expensive operation, do once)
        self.dataset = self.prepare_dataset(self.args.pocket, self.args.size)
        if self.dataset is None:
            raise ValueError("Failed to prepare dataset")

        # Create dataloader (can be reused)
        self.dataloader = get_dataloader(self.dataset, batch_size=1, collate_fn=collate)
    
    def run(self):
        # Sampling
        print('Sampling...')
        bar = tqdm(total=self.args.n_samples*len(self.dataset), desc='Sampling', unit='molecule')

        for data in self.dataloader:
            start_time = time.time()
            name = data['name'][0]
            imol = 0

            while imol < self.args.n_samples:
                bar.set_postfix({'Generated': imol})

                try:
                    pred, chain, pred_edge, chain_edge = self.medusa_flow_model.sample_chain(
                        data, keep_frames=50, steps=self.args.steps
                    )
                except FoundNaNException:
                    continue

                node_mask = data['node_mask']
                node_sample_mask = data['node_sample_mask']

                for i in range(len(pred)):
                    node_length = int(node_mask[i].sum())
                    ligand_length = int(node_sample_mask[i].sum())
                    pocket_length = node_length - ligand_length
                    print('pocket_length, ligand_length:', pocket_length, ligand_length)
                    # Use only ligand atom channels in the last dimension
                    hi = pred[i, pocket_length:node_length, -const.N_ATOM_TYPES:]
                    
                    # Build molecule using design2 method with edge information
                    mol = build_molecules_design2(
                        hi,
                        data['edge_index'][i],
                        data['edge_mask'][i] if 'edge_mask' in data else None,
                        pred_edge[i],
                        pocket_length,
                        ligand_length
                    )

                # Design2Mode doesn't record trajectories

                # Save molecule directly to SDF file
                if mol is not None:
                    if imol == 0:
                        Chem.MolToMolFile(mol, self.args.output)
                    else:
                        with Chem.SDWriter(self.args.output, append=True) as writer:
                            writer.write(mol)

                imol += 1
                bar.update(1)

            tqdm.write(f'Finished sampling for {name}')
            tqdm.write(f'Generated molecules: {imol}')
            tqdm.write(f'Output file: {self.args.output}')
            tqdm.write(f'Duration: {time.time() - start_time}')
    
    def prepare_dataset(self, pocket_path, mol_size):
        pocket_data = read_pocket(pocket_path)
        if pocket_data is None:
            return None
        
        pocket_pos, pocket_one_hot, pocket_edge_index, pocket_edge_attr = pocket_data
        
        # Design2 mode: create empty ligand data for generation (NumPy arrays expected by merge function)
        # We'll generate the ligand from scratch based on the pocket
        ligand_pos = np.zeros((mol_size, 3), dtype=np.float32)
        ligand_one_hot = np.zeros((mol_size, const.N_ATOM_TYPES), dtype=np.float32)
        ligand_edge_index = np.zeros((2, 0), dtype=np.int64)
        ligand_edge_attr = np.zeros((0, const.N_BOND_TYPES), dtype=np.float32)
        
        merged_data = merge_pocket_ligand_graphs_design2(
            pocket_pos=pocket_pos,
            pocket_one_hot=pocket_one_hot,
            pocket_edge_index=pocket_edge_index,
            pocket_edge_attr=pocket_edge_attr,
            ligand_pos=ligand_pos,
            ligand_one_hot=ligand_one_hot,
            ligand_edge_index=ligand_edge_index,
            ligand_edge_attr=ligand_edge_attr,
            device=self.device
        )
        
        return create_simple_dataset(merged_data, self.device)

if __name__ == '__main__':
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f'Using device: {device}')

    # Validate output file extension
    if not args.output.endswith('.sdf'):
        raise ValueError('Output file must end with .sdf')

    # Mode-specific validation
    if args.mode == 'docking' and args.ligand is None:
        raise ValueError("Ligand file is required for docking mode")
    elif args.mode in ['design3', 'design2'] and args.ligand is not None:
        print(f"Warning: Ligand file '{args.ligand}' provided but not needed for {args.mode} mode")

    # Get mode class and create instance
    ModeClass = get_mode_class(args.mode)
    if ModeClass is None:
        raise ValueError(f'Unknown mode: {args.mode}')
    
    # Set default model based on mode if not provided
    if args.model is None:
        if args.mode == 'design3':
            args.model = './models/moad_design3_bs64_date09-09_time13-48-13.584850/last.ckpt'
        elif args.mode == 'docking':
            args.model = './models/moad_docking_bs64_date09-09_time13-34-32.862806/last.ckpt'
        elif args.mode == 'design2':
            args.model = './models/moad_design2_bs64_date10-09_time13-05-15.157871/last.ckpt'
    
    print(f'Using model: {args.model}')
    
    # Create mode instance with args
    mode_instance = ModeClass(device, args)
    
    # Run the mode
    mode_instance.run()
