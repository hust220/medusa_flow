import os
import numpy as np
import torch
from rdkit import Chem
from .. import const
from ..datasets import parse_pocket_from_pdb, parse_molecule_from_rdkit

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

def create_conformer(coords):
    """Create RDKit conformer from coordinates"""
    conformer = Chem.Conformer()
    for i, (x, y, z) in enumerate(coords):
        conformer.SetAtomPosition(i, Chem.rdGeometry.Point3D(x, y, z))
    return conformer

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
