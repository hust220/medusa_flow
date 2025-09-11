import os
import numpy as np
import pickle
import torch
import time
from io import StringIO

from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from rdkit import Chem
from . import const
from src.db_utils import db_connection
from src.pdb_utils import Structure

DATA_LIST_ATTRS = ['name']
DATA_ATTRS_TO_PAD = ['positions', 'one_hot', 'node_mask', 'node_sample_mask', 'node_attr', 'edge_index', 'edge_attr', 'edge_feat', 'edge_sample_mask', 'edge_mask']
DATA_ATTRS_TO_ADD_LAST_DIM = ['node_mask', 'node_sample_mask', 'edge_sample_mask', 'edge_mask']

def atom_one_hot(atom):
    n = const.N_ATOM_TYPES
    one_hot = np.zeros(n)
    # Map unknown atom types to 'X'
    atom_type = atom if atom in const.ATOM2IDX else 'X'
    one_hot[const.ATOM2IDX[atom_type]] = 1
    return one_hot

def aa_one_hot(residue):
    n = const.N_RESIDUE_TYPES
    one_hot = np.zeros(n)
    # Map unknown residue types to 'UNK'
    residue_type = residue if residue in const.RESIDUE2IDX else 'UNK'
    one_hot[const.RESIDUE2IDX[residue_type]] = 1
    return one_hot

def bond_one_hot(bond):
    n = const.N_BOND_TYPES
    one_hot = np.zeros(n)
    # Map unknown bond types to 'None'
    bond_type = bond if bond in const.BOND2IDX else 'UNKNOWN'
    one_hot[const.BOND2IDX[bond_type]] = 1
    return one_hot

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

def merge_pocket_ligand_graphs_design3(pocket_pos, pocket_one_hot, pocket_edge_index, pocket_edge_attr,
                                      ligand_pos, ligand_one_hot, ligand_edge_index, ligand_edge_attr, device, coords_only=False):
    """Merge pocket and ligand graphs for design mode
    
    Args:
        coords_only: If True, fix ligand one_hot to carbon atoms only.
    """
    n_p = pocket_pos.shape[0]
    n_l = ligand_pos.shape[0]

    positions = np.concatenate([pocket_pos, ligand_pos], axis=0)

    # Handle ligand one_hot based on coords_only mode
    if coords_only:
        # Fix ligand one_hot to carbon atoms only
        ligand_one_hot_carbon = np.zeros((n_l, ligand_one_hot.shape[1]), dtype=np.float32)
        ligand_one_hot_carbon[:, const.ATOM2IDX['C']] = 1.0  # Set all atoms to carbon
        ligand_one_hot = ligand_one_hot_carbon

    pocket_one_hot_padded = np.concatenate([pocket_one_hot, np.zeros((n_p, ligand_one_hot.shape[1]))], axis=1)
    ligand_one_hot_padded = np.concatenate([np.zeros((n_l, pocket_one_hot.shape[1])), ligand_one_hot], axis=1)
    one_hot = np.concatenate([pocket_one_hot_padded, ligand_one_hot_padded], axis=0)

    node_sample_mask = np.zeros(n_p + n_l)
    node_sample_mask[n_p:] = 1.0
    
    node_mask = np.ones(n_p + n_l)  # all nodes are valid
    node_attr = np.ones((n_p + n_l, 1))

    # build sparse edge_index, edge_attr, edge_feat
    edge_index_list = []
    edge_feat_list = []
    edge_attr_list = []
    edge_sample_mask_list = []
    
    # pocket internal edges (excluded from edge_sample_mask)
    for i in range(pocket_edge_index.shape[1]):
        i1 = pocket_edge_index[0, i].item()
        i2 = pocket_edge_index[1, i].item()
        edge_index_list.append([i1, i2])
        # edge_attr: [distance, is_backbone, is_pocket_mol, is_mol_mol] (original format)
        edge_attr = np.concatenate([pocket_edge_attr[i], np.zeros(2)])
        edge_attr_list.append(edge_attr)
        # edge_feat: [distance_<8A, distance_>=8A, is_single, is_double, is_triple, is_aromatic, is_unknown, is_no_bond]
        distance = pocket_edge_attr[i][0]  # distance from pocket_edge_attr
        distance_one_hot = np.array([1.0, 0.0]) if distance < 8.0 else np.array([0.0, 1.0])  # <8A or >=8A
        bond_features = np.zeros(const.N_BOND_TYPES)  # no bond type for protein internal edges
        is_no_bond = np.array([0.0])  # protein internal edges are not "no bond"
        edge_feat = np.concatenate([distance_one_hot, bond_features, is_no_bond])
        edge_feat_list.append(edge_feat)
        edge_sample_mask_list.append(0)  # protein internal edges are not sampled

    # ligand internal edges (included in edge_sample_mask)
    l_offset = n_p
    for i in range(ligand_edge_index.shape[1]):
        i1 = ligand_edge_index[0, i].item() + l_offset
        i2 = ligand_edge_index[1, i].item() + l_offset
        edge_index_list.append([i1, i2])
        # edge_attr: [distance, is_backbone, is_pocket_mol, is_mol_mol] (original format)
        edge_attr_list.append([0, 0, 0, 1])  # is_mol_mol=1
        # edge_feat: [distance_<8A, distance_>=8A, is_single, is_double, is_triple, is_aromatic, is_unknown, is_no_bond]
        # Calculate distance from actual coordinates since ligand_edge_attr only contains bond features
        i1_orig = ligand_edge_index[0, i].item()
        i2_orig = ligand_edge_index[1, i].item()
        distance = np.linalg.norm(ligand_pos[i1_orig] - ligand_pos[i2_orig])
        distance_one_hot = np.array([1.0, 0.0]) if distance < 8.0 else np.array([0.0, 1.0])  # <8A or >=8A
        bond_features = ligand_edge_attr[i][:]  # bond type features (ligand_edge_attr only contains bond features)
        # Check if this is a "no bond" case (all bond features are 0)
        is_no_bond = np.array([1.0]) if np.sum(bond_features) == 0.0 else np.array([0.0])
        edge_feat = np.concatenate([distance_one_hot, bond_features, is_no_bond])
        edge_feat_list.append(edge_feat)
        edge_sample_mask_list.append(1)  # ligand internal edges are sampled

    # cross edges between protein and ligand (included in edge_sample_mask)
    for i in range(n_p):
        for j in range(n_l):
            edge_index_list.append([i, n_p + j])
            edge_index_list.append([n_p + j, i])
            # edge_attr: [distance, is_backbone, is_pocket_mol, is_mol_mol] (original format)
            edge_attr_list.extend([[0, 0, 1, 0], [0, 0, 1, 0]])  # is_pocket_mol=1
            # edge_feat: [distance_<8A, distance_>=8A, is_single, is_double, is_triple, is_aromatic, is_unknown, is_no_bond]
            coord_i = pocket_pos[i]
            coord_j = ligand_pos[j]
            distance = np.linalg.norm(coord_i - coord_j)
            distance_one_hot = np.array([1.0, 0.0]) if distance < 8.0 else np.array([0.0, 1.0])  # <8A or >=8A
            bond_features = np.zeros(const.N_BOND_TYPES)  # no bond type for cross edges
            is_no_bond = np.array([0.0])  # cross edges are not "no bond"
            edge_feat = np.concatenate([distance_one_hot, bond_features, is_no_bond])
            edge_feat_list.extend([edge_feat, edge_feat])  # bidirectional edges
            edge_sample_mask_list.extend([1, 1])  # cross edges are sampled

    edge_index = np.array(edge_index_list)  # (E, 2)
    edge_feat = np.array(edge_feat_list)  # (E, 2 + N_BOND_TYPES + 1) - new format: [distance_<8A, distance_>=8A, bond_types, is_no_bond]
    edge_attr = np.array(edge_attr_list)  # (E, 4) - original format
    edge_mask = np.ones(len(edge_index_list))  # all edges are valid
    edge_sample_mask = np.array(edge_sample_mask_list)  # (E,)

    return {
        'positions': torch.tensor(positions, dtype=const.TORCH_FLOAT, device=device),        # (N, 3)
        'one_hot': torch.tensor(one_hot, dtype=const.TORCH_FLOAT, device=device),            # (N, D)
        'edge_index': torch.tensor(edge_index, dtype=const.TORCH_INT, device=device),      # (E, 2)
        'edge_feat': torch.tensor(edge_feat, dtype=const.TORCH_FLOAT, device=device),        # (E, 2 + N_BOND_TYPES + 1) - new format: [distance_<8A, distance_>=8A, bond_types, is_no_bond]
        'node_attr': torch.tensor(node_attr, dtype=const.TORCH_FLOAT, device=device),        # (N, 1)
        'edge_attr': torch.tensor(edge_attr, dtype=const.TORCH_FLOAT, device=device),        # (E, 4) - original format
        'node_mask': torch.tensor(node_mask, dtype=const.TORCH_FLOAT, device=device),        # (N,)
        'edge_mask': torch.tensor(edge_mask, dtype=const.TORCH_FLOAT, device=device),        # (E,)
        'node_sample_mask': torch.tensor(node_sample_mask, dtype=const.TORCH_FLOAT, device=device),  # (N,)
        'edge_sample_mask': torch.tensor(edge_sample_mask, dtype=const.TORCH_FLOAT, device=device),  # (E,)
    }

def merge_pocket_ligand_graphs_design2(pocket_pos, pocket_one_hot, pocket_edge_index, pocket_edge_attr,
                                       ligand_pos, ligand_one_hot, ligand_edge_index, ligand_edge_attr, device):
    n_p = pocket_pos.shape[0]
    n_l = ligand_pos.shape[0]

    pocket_one_hot_padded = np.concatenate([pocket_one_hot, np.zeros((n_p, ligand_one_hot.shape[1]))], axis=1)
    ligand_one_hot_padded = np.concatenate([np.zeros((n_l, pocket_one_hot.shape[1])), ligand_one_hot], axis=1)
    one_hot = np.concatenate([pocket_one_hot_padded, ligand_one_hot_padded], axis=0)

    node_sample_mask = np.zeros(n_p + n_l)
    node_sample_mask[n_p:] = 1.0
    
    node_mask = np.ones(n_p + n_l)  # all nodes are valid
    node_attr = np.ones((n_p + n_l, 1))

    # build sparse edge_index, edge_attr, edge_feat
    edge_index_list = []
    edge_feat_list = []
    edge_attr_list = []
    edge_sample_mask_list = []
    
    # pocket internal edges (excluded from edge_sample_mask)
    for i in range(pocket_edge_index.shape[1]):
        i1 = pocket_edge_index[0, i].item()
        i2 = pocket_edge_index[1, i].item()
        edge_index_list.append([i1, i2])
        # edge_attr: [is_backbone, is_pocket_mol, is_mol_mol] (no distance for 2D)
        edge_attr = [float(pocket_edge_attr[i][1]), 0.0, 0.0]  # [is_backbone, is_pocket_mol, is_mol_mol]
        edge_attr_list.append(edge_attr)
        # edge_feat: [is_single, is_double, is_triple, is_aromatic, is_unknown, is_no_bond] (no distance features)
        bond_features = np.zeros(const.N_BOND_TYPES)  # no bond type for protein internal edges
        is_no_bond = np.array([0.0])  # protein internal edges are not "no bond"
        edge_feat = np.concatenate([bond_features, is_no_bond])
        edge_feat_list.append(edge_feat)
        edge_sample_mask_list.append(0)  # protein internal edges are not sampled

    # ligand internal edges - fully connected (included in edge_sample_mask)
    l_offset = n_p
    for i in range(n_l):
        for j in range(i + 1, n_l):
            i1 = i + l_offset
            i2 = j + l_offset
            edge_index_list.append([i1, i2])
            edge_index_list.append([i2, i1])  # bidirectional

            # edge_attr: [is_backbone, is_pocket_mol, is_mol_mol] (no distance for 2D)
            edge_attr_list.append([0.0, 0.0, 1.0])  # is_mol_mol=1
            edge_attr_list.append([0.0, 0.0, 1.0])  # is_mol_mol=1
            
            # Check if this pair has a bond in the original ligand
            has_bond = False
            bond_features = np.zeros(const.N_BOND_TYPES)
            for k in range(ligand_edge_index.shape[1]):
                if ((ligand_edge_index[0, k].item() == i and ligand_edge_index[1, k].item() == j) or
                    (ligand_edge_index[0, k].item() == j and ligand_edge_index[1, k].item() == i)):
                    bond_features = ligand_edge_attr[k][:]
                    has_bond = True
                    break
            
            # edge_feat: [is_single, is_double, is_triple, is_aromatic, is_unknown, is_no_bond]
            is_no_bond = np.array([0.0]) if has_bond else np.array([1.0])
            edge_feat = np.concatenate([bond_features, is_no_bond])
            edge_feat_list.append(edge_feat)
            edge_feat_list.append(edge_feat)  # same for both directions
            edge_sample_mask_list.append(1)  # ligand internal edges are sampled
            edge_sample_mask_list.append(1)  # ligand internal edges are sampled

    # cross edges between protein and ligand (included in edge_sample_mask)
    for i in range(n_p):
        for j in range(n_l):
            edge_index_list.append([i, n_p + j])
            edge_index_list.append([n_p + j, i])
            # edge_attr: [is_backbone, is_pocket_mol, is_mol_mol] (no distance for 2D)
            edge_attr_list.extend([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]])  # is_pocket_mol=1
            # edge_feat: [is_single, is_double, is_triple, is_aromatic, is_unknown, is_no_bond] (no distance features)
            bond_features = np.zeros(const.N_BOND_TYPES)  # no bond type for cross edges
            is_no_bond = np.array([0.0])  # cross edges are not "no bond"
            edge_feat = np.concatenate([bond_features, is_no_bond])
            edge_feat_list.extend([edge_feat, edge_feat])  # bidirectional edges
            edge_sample_mask_list.extend([1, 1])  # cross edges are sampled

    edge_index = np.array(edge_index_list)  # (E, 2)
    edge_feat = np.array(edge_feat_list)  # (E, N_BOND_TYPES + 1) - 2D format: [bond_types, is_no_bond]
    edge_attr = np.array(edge_attr_list)  # (E, 3) - 2D format: [is_backbone, is_pocket_mol, is_mol_mol]
    edge_mask = np.ones(len(edge_index_list))  # all edges are valid
    edge_sample_mask = np.array(edge_sample_mask_list)  # (E,)

    return {
        'one_hot': torch.tensor(one_hot, dtype=const.TORCH_FLOAT, device=device),            # (N, D)
        'node_attr': torch.tensor(node_attr, dtype=const.TORCH_FLOAT, device=device),        # (N, 1)
        'edge_index': torch.tensor(edge_index, dtype=const.TORCH_INT, device=device),      # (E, 2)
        'edge_feat': torch.tensor(edge_feat, dtype=const.TORCH_FLOAT, device=device),        # (E, N_BOND_TYPES + 1)
        'edge_attr': torch.tensor(edge_attr, dtype=const.TORCH_FLOAT, device=device),        # (E, 3)
        'node_mask': torch.tensor(node_mask, dtype=const.TORCH_FLOAT, device=device),        # (N,)
        'node_sample_mask': torch.tensor(node_sample_mask, dtype=const.TORCH_FLOAT, device=device),  # (N,)
        'edge_mask': torch.tensor(edge_mask, dtype=const.TORCH_FLOAT, device=device),        # (E,)
        'edge_sample_mask': torch.tensor(edge_sample_mask, dtype=const.TORCH_FLOAT, device=device),  # (E,)
    }

def merge_pocket_ligand_graphs_docking(pocket_pos, pocket_one_hot, pocket_edge_index, pocket_edge_attr,
                                     ligand_pos, ligand_one_hot, ligand_edge_index, ligand_edge_attr, device):
    """Merge pocket and ligand graphs for docking mode"""
    n_p = pocket_pos.shape[0]
    n_l = ligand_pos.shape[0]

    positions = np.concatenate([pocket_pos, ligand_pos], axis=0)

    one_hot = np.ones((n_p + n_l, 1))

    node_sample_mask = np.zeros(n_p + n_l)  # ligand_mask is node_sample_mask
    node_mask = np.ones(n_p + n_l)  # all nodes are valid
    node_sample_mask[n_p:] = 1.0  # only ligand nodes are sampled

    node_attr_protein = np.concatenate([pocket_one_hot, np.zeros((n_p, ligand_one_hot.shape[1]))], axis=1)
    node_attr_ligand = np.concatenate([np.zeros((n_l, pocket_one_hot.shape[1])), ligand_one_hot], axis=1)
    node_attr = np.concatenate([node_attr_protein, node_attr_ligand], axis=0)

    edge_index_list = []
    edge_attr_list = []
    edge_sample_mask_list = []
    
    # pocket internal edges (excluded from edge_sample_mask)
    for i in range(pocket_edge_index.shape[1]):
        i1 = pocket_edge_index[0, i].item()
        i2 = pocket_edge_index[1, i].item()
        edge_index_list.append([i1, i2])
        # edge_attr: [distance, is_backbone, is_pocket_mol, bond_features(5), is_no_bond]
        edge_attr = np.concatenate([pocket_edge_attr[i], np.zeros(6), [0]])  # is_no_bond=0 for protein internal edges
        edge_attr_list.append(edge_attr)
        edge_sample_mask_list.append(0)  # protein internal edges are not sampled

    # ligand internal edges (fully connected, included in edge_sample_mask)
    l_offset = n_p
    for i in range(n_l):
        for j in range(n_l):
            if i != j:  # no self-loops
                edge_index_list.append([i + l_offset, j + l_offset])
                # Check if this pair has a bond in the original ligand_edge_index
                has_bond = False
                bond_features = np.zeros(const.N_BOND_TYPES)
                for e in range(ligand_edge_index.shape[1]):
                    if (ligand_edge_index[0, e].item() == i and ligand_edge_index[1, e].item() == j) or \
                       (ligand_edge_index[0, e].item() == j and ligand_edge_index[1, e].item() == i):
                        has_bond = True
                        bond_features = ligand_edge_attr[e]
                        break
                
                # edge_attr: [distance, is_backbone, is_pocket_mol, bond_features(5), is_no_bond]
                is_no_bond = 0.0 if has_bond else 1.0
                edge_attr = np.concatenate([np.zeros(3), bond_features, [is_no_bond]])
                edge_attr_list.append(edge_attr)
                edge_sample_mask_list.append(1)  # ligand internal edges are sampled

    # cross edges between protein and ligand (included in edge_sample_mask)
    for i in range(n_p):
        for j in range(n_l):
            edge_index_list.append([i, n_p + j])
            edge_index_list.append([n_p + j, i])
            # edge_attr: [distance, is_backbone, is_pocket_mol, bond_features(5), is_no_bond]
            edge_attr_list.append([0, 0, 1, 0, 0, 0, 0, 0, 0])  # is_no_bond=0 for cross edges
            edge_attr_list.append([0, 0, 1, 0, 0, 0, 0, 0, 0])  # is_no_bond=0 for cross edges
            edge_sample_mask_list.extend([1, 1])  # cross edges are sampled

    edge_index = np.array(edge_index_list)  # (E, 2)
    edge_attr = np.array(edge_attr_list)  # (E, 9) - [distance, is_backbone, is_pocket_mol, bond_features(5), is_no_bond]
    edge_feat = np.ones((len(edge_index_list), 1))  # (E, 1) - simple edge features set to 1
    edge_mask = np.ones(len(edge_index_list))  # all edges are valid
    edge_sample_mask = np.array(edge_sample_mask_list)  # (E,)

    return {
        'positions': torch.tensor(positions, dtype=const.TORCH_FLOAT, device=device),        # (N, 3)
        'one_hot': torch.tensor(one_hot, dtype=const.TORCH_FLOAT, device=device),            # (N, 1)
        'edge_index': torch.tensor(edge_index, dtype=const.TORCH_INT, device=device),      # (E, 2)
        'edge_feat': torch.tensor(edge_feat, dtype=const.TORCH_FLOAT, device=device),        # (E, 2 + N_BOND_TYPES + 1)
        'node_attr': torch.tensor(node_attr, dtype=const.TORCH_FLOAT, device=device),        # (N, D)
        'edge_attr': torch.tensor(edge_attr, dtype=const.TORCH_FLOAT, device=device),        # (E, 9)
        'node_mask': torch.tensor(node_mask, dtype=const.TORCH_FLOAT, device=device),        # (N,)
        'edge_mask': torch.tensor(edge_mask, dtype=const.TORCH_FLOAT, device=device),        # (E,)
        'node_sample_mask': torch.tensor(node_sample_mask, dtype=const.TORCH_FLOAT, device=device),  # (N,)
        'edge_sample_mask': torch.tensor(edge_sample_mask, dtype=const.TORCH_FLOAT, device=device),  # (E,)
    }

class BaseDataset(Dataset):
    def __init__(self, device=None, split='train', table_name='moad_dataset'):
        self.device = device
        self.split = split
        self.table_name = table_name
        self.cache = {}  # Instance-level cache

        try:
            with db_connection() as conn:
                start_time = time.time()
                print(f'Loading dataset IDs from {table_name} table...')
                cursor = conn.cursor()                    
                cursor.execute(f"""
                    SELECT id, name
                    FROM {table_name}
                    WHERE split = %s 
                      AND pocket_size > %s AND ligand_size > %s
                      AND pocket_nedges > %s AND ligand_nedges > %s
                    ORDER BY id
                """, (split, 3, 7, 2, 2))
                results = cursor.fetchall()
                self.ids = [row[0] for row in results]
                self.names = [row[1] for row in results]
                cursor.close()
                print(f'Loaded dataset IDs from {table_name}, Time: ', time.time() - start_time, 's')
            
            self.valid_indices = np.arange(len(self.ids))
            print(f"Found {len(self.valid_indices)} valid entries for split '{split}'")
        except Exception as e:
            print(f"Error loading dataset from database: {str(e)}")
            raise e

    def __len__(self):
        return len(self.valid_indices)

    def _load_graph_data(self, item_id):
        """Load pocket and ligand graph data from database"""
        if item_id not in self.cache:
            with db_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(f"""
                    SELECT name,
                        pocket_one_hot, pocket_edge_index, pocket_edge_attr, pocket_coords,
                        ligand_one_hot, ligand_edge_index, ligand_edge_attr, ligand_coords
                    FROM {self.table_name}
                    WHERE id = %s
                """, (item_id,))
                sample = cursor.fetchone()
                cursor.close()
                            
            self.cache[item_id] = {
                'name': sample[0],
                'pocket_one_hot': pickle.loads(sample[1]),
                'pocket_edge_index': pickle.loads(sample[2]),
                'pocket_edge_attr': pickle.loads(sample[3]),
                'pocket_coords': pickle.loads(sample[4]),
                'ligand_one_hot': pickle.loads(sample[5]),
                'ligand_edge_index': pickle.loads(sample[6]),
                'ligand_edge_attr': pickle.loads(sample[7]),
                'ligand_coords': pickle.loads(sample[8])
            }
        
        return self.cache[item_id]

def numbers_of_nodes(mask):
    # mask: (B, N, 1)
    return torch.sum(mask.squeeze(2), dim=1)

def compute_cross_entropy_loss(true_features, pred_features, sample_mask):
    pred_softmax = torch.softmax(pred_features, dim=-1)
    ce_loss = -torch.sum(true_features * torch.log(pred_softmax + 1e-8), dim=-1)
    masked_loss = ce_loss * sample_mask.squeeze(-1)
    normalization = numbers_of_nodes(sample_mask)
    loss = masked_loss.sum() / (normalization.sum() + 1e-8)
    return loss

def compute_l2_loss(true_features, pred_features, sample_mask):
    error = (true_features - pred_features) ** 2
    masked_error = error * sample_mask
    feature_dim = true_features.shape[-1]
    normalization = feature_dim * numbers_of_nodes(sample_mask)
    loss = masked_error.sum() / (normalization.sum() + 1e-8)
    return loss

class Design3Dataset(BaseDataset):
    node_nf = const.N_ATOM_TYPES + const.N_RESIDUE_TYPES
    edge_nf = 2 + const.N_BOND_TYPES + 1  # distance_<8A + distance_>=8A + bond types + is_no_bond
    node_attr_nf = 1
    edge_attr_nf = 4  # [distance, is_backbone, is_pocket_mol, is_mol_mol]

    def __init__(self, device=None, split='train', table_name='moad_dataset'):
        super().__init__(device, split, table_name)

    @staticmethod
    def compute_loss(**kwargs):
        return compute_l2_loss(kwargs['v_t'], kwargs['v_t_pred'], kwargs['node_sample_mask'])

    @staticmethod
    def compute_edge_loss(edge_feat_true, edge_feat_pred, edge_sample_mask):
        bs, n_edges, edge_dim = edge_feat_true.shape
        distance_dim = 2  # distance one-hot
        bond_dim = edge_dim - distance_dim  # bond types + is_no_bond
        
        edge_feat_distance = edge_feat_true[:, :, :distance_dim]  # (B, E, 2)
        edge_feat_bond = edge_feat_true[:, :, distance_dim:]  # (B, E, bond_dim)
        edge_feat_pred_distance = edge_feat_pred[:, :, :distance_dim]  # (B, E, 2)
        edge_feat_pred_bond = edge_feat_pred[:, :, distance_dim:]  # (B, E, bond_dim)
        
        loss_distance = compute_cross_entropy_loss(edge_feat_distance, edge_feat_pred_distance, edge_sample_mask)
        
        # Create ligand mask: only edges with bonds and in sample mask
        bond_mask = torch.sum(edge_feat_bond, dim=-1) > 0  # (B, E)
        ligand_mask = bond_mask.unsqueeze(-1).float() * edge_sample_mask  # (B, E, 1)
        loss_bond = compute_cross_entropy_loss(edge_feat_bond, edge_feat_pred_bond, ligand_mask)
        
        return loss_distance + loss_bond
    
    def __getitem__(self, idx):
        actual_idx = self.valid_indices[idx]
        item_id = self.ids[actual_idx]
        name = self.names[actual_idx]
        
        data = self._load_graph_data(item_id)
        
        # Use the new merge function
        merged_data = merge_pocket_ligand_graphs_design3(
            pocket_pos=data['pocket_coords'],
            pocket_one_hot=data['pocket_one_hot'],
            pocket_edge_index=data['pocket_edge_index'],
            pocket_edge_attr=data['pocket_edge_attr'],
            ligand_pos=data['ligand_coords'],
            ligand_one_hot=data['ligand_one_hot'],
            ligand_edge_index=data['ligand_edge_index'],
            ligand_edge_attr=data['ligand_edge_attr'],
            device=self.device
        )
        
        merged_data['name'] = name
        return merged_data

class Design2Dataset(BaseDataset):
    node_nf = const.N_ATOM_TYPES + const.N_RESIDUE_TYPES
    edge_nf = const.N_BOND_TYPES + 1  # bond types + is_no_bond (no distance features for 2D)
    node_attr_nf = 1
    edge_attr_nf = 3  # [is_backbone, is_pocket_mol, is_mol_mol] (no distance for 2D)

    def __init__(self, device=None, split='train', table_name='moad_dataset'):
        super().__init__(device, split, table_name)
    
    def __getitem__(self, idx):
        actual_idx = self.valid_indices[idx]
        item_id = self.ids[actual_idx]
        name = self.names[actual_idx]

        data = self._load_graph_data(item_id)
        
        # Use the new merge function for 2D (no distance features)
        merged_data = merge_pocket_ligand_graphs_design2(
            pocket_pos=data['pocket_coords'],
            pocket_one_hot=data['pocket_one_hot'],
            pocket_edge_index=data['pocket_edge_index'],
            pocket_edge_attr=data['pocket_edge_attr'],
            ligand_pos=data['ligand_coords'],
            ligand_one_hot=data['ligand_one_hot'],
            ligand_edge_index=data['ligand_edge_index'],
            ligand_edge_attr=data['ligand_edge_attr'],
            device=self.device
        )
        
        merged_data['name'] = name
        return merged_data

class DockingDataset(BaseDataset):
    node_nf = 1
    edge_nf = 1  # simple edge features set to 1
    node_attr_nf = const.N_ATOM_TYPES + const.N_RESIDUE_TYPES
    edge_attr_nf = 4 + const.N_BOND_TYPES  # [distance, is_backbone, is_pocket_mol, bond_features(5), is_no_bond]
    
    def __init__(self, device=None, split='train', table_name='moad_dataset'):
        super().__init__(device, split, table_name)

    @staticmethod
    def compute_loss(**kwargs):
        return compute_l2_loss(kwargs['v_t'], kwargs['v_t_pred'], kwargs['node_sample_mask'])

    def __getitem__(self, idx):
        actual_idx = self.valid_indices[idx]
        item_id = self.ids[actual_idx]
        name = self.names[actual_idx]
        
        data = self._load_graph_data(item_id)
        
        # Use the new merge function
        merged_data = merge_pocket_ligand_graphs_docking(
            pocket_pos=data['pocket_coords'],
            pocket_one_hot=data['pocket_one_hot'],
            pocket_edge_index=data['pocket_edge_index'],
            pocket_edge_attr=data['pocket_edge_attr'],
            ligand_pos=data['ligand_coords'],
            ligand_one_hot=data['ligand_one_hot'],
            ligand_edge_index=data['ligand_edge_index'],
            ligand_edge_attr=data['ligand_edge_attr'],
            device=self.device
        )
        
        merged_data['name'] = name
        return merged_data

def collate(batch):
    out = {}

    for i, data in enumerate(batch):
        for key, value in data.items():
            if key in DATA_LIST_ATTRS:
                out.setdefault(key, []).append(value)
                continue
            if key in DATA_ATTRS_TO_PAD:
                out.setdefault(key, []).append(value)
                continue
            raise Exception(f'Unknown batch key: {key}')

    for key, value in out.items():
        if key in DATA_ATTRS_TO_PAD:
            out[key] = torch.nn.utils.rnn.pad_sequence(value, batch_first=True, padding_value=0)
            continue

    for key in DATA_ATTRS_TO_ADD_LAST_DIM:
        if key in out.keys():
            out[key] = out[key][:, :, None]

    return out

def get_dataloader(dataset, batch_size, collate_fn=collate, shuffle=False):
    return DataLoader(dataset, batch_size, collate_fn=collate_fn, shuffle=shuffle)

def test_dataset(table_name='moad_dataset'):
    """Test function to verify dataset functionality"""
    try:
        print(f"Testing datasets with table: {table_name}...")
        
        # Test Design3Dataset
        print("\n--- Testing Design3Dataset ---")
        design_dataset = Design3Dataset(split='train', table_name=table_name)
        print(f"Design3Dataset size: {len(design_dataset)}")
        
        if len(design_dataset) > 0:
            sample = design_dataset[0]
            print("Sample keys:", list(sample.keys()))
            print("Sample shapes:")
            for key, value in sample.items():
                if isinstance(value, torch.Tensor):
                    print(f"  {key}: {value.shape}")
                else:
                    print(f"  {key}: {type(value)} - {value}")
        
        # Test DockingDataset
        print("\n--- Testing DockingDataset ---")
        docking_dataset = DockingDataset(split='train', table_name=table_name)
        print(f"DockingDataset size: {len(docking_dataset)}")
        
        if len(docking_dataset) > 0:
            sample = docking_dataset[0]
            print("Sample keys:", list(sample.keys()))
            print("Sample shapes:")
            for key, value in sample.items():
                if isinstance(value, torch.Tensor):
                    print(f"  {key}: {value.shape}")
                else:
                    print(f"  {key}: {type(value)} - {value}")
            
            # Test dataloader
            dataloader = get_dataloader(docking_dataset, batch_size=2, shuffle=False)
            batch = next(iter(dataloader))
            print("\nBatch keys:", list(batch.keys()))
            print("Batch shapes:")
            for key, value in batch.items():
                if isinstance(value, torch.Tensor):
                    print(f"  {key}: {value.shape}")
                else:
                    print(f"  {key}: {type(value)} - length {len(value)}")

        print("\nDataset test completed successfully!")
        
    except Exception as e:
        print(f"Error in dataset test: {str(e)}")
        raise e

if __name__ == "__main__":
    test_dataset()

