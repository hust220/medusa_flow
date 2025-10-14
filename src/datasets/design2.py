import numpy as np
import torch
from .. import const
from .base import BaseDataset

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
        i1 = pocket_edge_index[0, i]
        i2 = pocket_edge_index[1, i]
        edge_index_list.append([i1, i2])
        # edge_attr: [is_protein, is_protein_ligand, is_ligand]
        edge_attr_list.append([1.0, 0.0, 0.0])
        # edge_feat: [is_single, is_double, is_triple, is_aromatic, is_unknown, is_no_bond] (no distance features)
        edge_feat_list.append(np.zeros(const.N_BOND_TYPES + 1))  # no bond type for protein internal edges
        edge_sample_mask_list.append(0)  # protein internal edges are not sampled

    # ligand internal edges - fully connected (included in edge_sample_mask)
    bond_lookup = {}
    for e in range(ligand_edge_index.shape[1]):
        a, b = int(ligand_edge_index[0, e]), int(ligand_edge_index[1, e])
        if a != b:
            key = (min(a, b), max(a, b))
            bond_lookup[key] = ligand_edge_attr[e][:]
    l_offset = n_p
    for i in range(n_l):
        for j in range(i + 1, n_l):
            i1 = i + l_offset
            i2 = j + l_offset
            edge_index_list.append([i1, i2])
            edge_index_list.append([i2, i1])  # bidirectional

            # edge_attr: [is_protein, is_protein_ligand, is_ligand]
            edge_attr_list.append([0.0, 0.0, 1.0])
            edge_attr_list.append([0.0, 0.0, 1.0])
            
            # Check if this pair has a bond in the original ligand
            bond_features = bond_lookup.get((i, j), np.zeros(const.N_BOND_TYPES))
            has_bond = np.sum(bond_features) > 0.0
            # edge_feat: [is_single, is_double, is_triple, is_aromatic, is_unknown, is_no_bond]
            is_no_bond = np.array([0.0]) if has_bond else np.array([1.0])
            edge_feat = np.concatenate([bond_features, is_no_bond])
            edge_feat_list.extend([edge_feat, edge_feat])
            edge_sample_mask_list.extend([1, 1])  # ligand internal edges are sampled

    # cross edges between protein and ligand (included in edge_sample_mask)
    for i in range(n_p):
        for j in range(n_l):
            edge_index_list.append([i, n_p + j])
            edge_index_list.append([n_p + j, i])
            # edge_attr: [is_protein, is_protein_ligand, is_ligand]
            edge_attr_list.extend([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
            # edge_feat: [is_single, is_double, is_triple, is_aromatic, is_unknown, is_no_bond] (no distance features)
            edge_feat = np.zeros(const.N_BOND_TYPES + 1)
            edge_feat_list.extend([edge_feat, edge_feat])  # bidirectional edges
            edge_sample_mask_list.extend([1, 1])  # cross edges are sampled

    edge_index = np.array(edge_index_list)  # (E, 2)
    edge_feat = np.array(edge_feat_list)  # (E, N_BOND_TYPES + 1) - 2D format: [bond_types, is_no_bond]
    edge_attr = np.array(edge_attr_list)  # (E, 3) - [is_protein, is_protein_ligand, is_ligand]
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
        
        # Use the merge function for 2D (no distance features)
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
