import numpy as np
from io import StringIO
from .. import const
from ..pdb_utils import Structure
from .utils import atom_one_hot, aa_one_hot, bond_one_hot

def parse_molecule_from_rdkit(mol):
    """Parse molecule from RDKit Mol object - returns positions, one_hot, edge_index, edge_attr"""
    # Parse atom information
    one_hot = []
    for atom in mol.GetAtoms():
        one_hot.append(atom_one_hot(atom.GetSymbol()))
    positions = mol.GetConformer().GetPositions()
    
    # Parse bond information
    src_list, dst_list, attr_list = [], [], []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        btype = bond.GetBondType()
        bond_one_hot_vec = bond_one_hot(btype)
        src_list.extend([i, j])
        dst_list.extend([j, i])
        attr_list.extend([bond_one_hot_vec, bond_one_hot_vec])
    
    if len(src_list) == 0:
        edge_index = np.zeros((2, 0), dtype=np.int64)
        edge_attr = np.zeros((0, const.N_BOND_TYPES), dtype=np.float32)
    else:
        edge_index = np.vstack([np.array(src_list), np.array(dst_list)]).astype(np.int64)
        edge_attr = np.array(attr_list, dtype=np.float32)
    
    return positions, np.array(one_hot), edge_index, edge_attr

def parse_pocket_from_pdb(pdb_content, distance_cutoff=6.0):
    """Parse pocket from PDB content using CA atoms and create edges - returns coords, one_hot, edge_index, edge_attr"""
    structure = Structure()
    structure.read(StringIO(pdb_content))
    
    pocket_coords = []
    pocket_types = []
    residue_info = []  # Store (residue_id, chain_id) for backbone detection

    for residue in structure[0].get_residues():
        residue_name = residue.res_name
        residue_id = residue.res_id
        chain_id = residue.chain_id
        
        for atom in residue.get_atoms():
            atom_name = atom.atom_name
            atom_coord = atom.get_coord()
            if atom_name == 'CA':
                pocket_coords.append(atom_coord.tolist())
                pocket_types.append(residue_name)
                residue_info.append((residue_id, chain_id))

    pocket_one_hot = []
    for _type in pocket_types:
        pocket_one_hot.append(aa_one_hot(_type))
    pocket_one_hot = np.array(pocket_one_hot)
    
    # Create edges within pocket based on distance and backbone
    pocket_size = len(pocket_coords)
    pocket_coords_array = np.array(pocket_coords)
    
    edge_index, edge_attr = [], []
    
    # Calculate all pairwise distances
    for i in range(pocket_size):
        for j in range(i + 1, pocket_size):
            coord_i = pocket_coords_array[i]
            coord_j = pocket_coords_array[j]
            distance = np.linalg.norm(coord_i - coord_j)
            
            # Check if it's a backbone connection (consecutive residues in same chain)
            res_id_i, chain_i = residue_info[i]
            res_id_j, chain_j = residue_info[j]
            is_backbone = (chain_i == chain_j and abs(res_id_i - res_id_j) == 1)
            
            # Add edge if within distance cutoff or backbone connection
            if distance <= distance_cutoff or is_backbone:
                edge_attr_val = [distance, int(is_backbone)]
                
                edge_index.append([i, j])
                edge_attr.append(edge_attr_val)
                edge_index.append([j, i])
                edge_attr.append(edge_attr_val)
    
    edge_index = np.array(edge_index).T if edge_index else np.zeros((2, 0), dtype=np.int64)
    edge_attr = np.array(edge_attr) if edge_attr else np.zeros((0, 2), dtype=np.float32)
    
    return pocket_coords, pocket_one_hot, edge_index, edge_attr
