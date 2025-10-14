import numpy as np
import torch
from .. import const
from .base import BaseDataset
from .utils import compute_l2_loss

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
        i1 = pocket_edge_index[0, i]
        i2 = pocket_edge_index[1, i]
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
        
        # Use the merge function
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
