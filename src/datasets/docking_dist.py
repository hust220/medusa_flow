import numpy as np
import torch
from .. import const
from .base import BaseDataset
from .distance_discretization import discretize_distance_numpy

def merge_pocket_ligand_graphs_docking_dist(pocket_pos, pocket_one_hot, pocket_edge_index, pocket_edge_attr,
                                           ligand_pos, ligand_one_hot, ligand_edge_index, ligand_edge_attr, device, discretization='b12'):
    """Merge pocket and ligand graphs for docking mode with distance discretization"""
    n_p = pocket_pos.shape[0]
    n_l = ligand_pos.shape[0]

    positions = np.concatenate([pocket_pos, ligand_pos], axis=0)

    one_hot = np.ones((n_p + n_l, 1))

    node_mask = np.ones(n_p + n_l)
    # All nodes are fixed (both protein and ligand nodes are known)
    fixed_node_mask = node_mask

    node_attr_protein = np.concatenate([pocket_one_hot, np.zeros((n_p, ligand_one_hot.shape[1]))], axis=1)
    node_attr_ligand = np.concatenate([np.zeros((n_l, pocket_one_hot.shape[1])), ligand_one_hot], axis=1)
    node_attr = np.concatenate([node_attr_protein, node_attr_ligand], axis=0)

    edge_index_list = []
    edge_attr_list = []
    edge_feat_list = []
    fixed_edge_mask_list = []
    
    # pocket internal edges (fixed edges)
    for i in range(pocket_edge_index.shape[1]):
        i1 = pocket_edge_index[0, i]
        i2 = pocket_edge_index[1, i]
        edge_index_list.append([i1, i2])
        
        # Get distance from pocket_edge_attr
        distance = pocket_edge_attr[i][0]
        distance_class = discretize_distance_numpy(distance, discretization)
        
        # edge_feat: distance class
        edge_feat_list.append([distance_class])
        
        # edge_attr: original edge features moved here [is_backbone, is_pocket_mol, bond_features(5), is_no_bond]
        edge_attr = np.concatenate([pocket_edge_attr[i][1:], np.zeros(6), [0]])  # is_no_bond=0 for protein internal edges
        edge_attr_list.append(edge_attr)
        fixed_edge_mask_list.append(1)  # protein internal edges are fixed

    # ligand internal edges (not fixed, can be generated)
    l_offset = n_p
    for i in range(n_l):
        for j in range(n_l):
            if i != j:
                edge_index_list.append([i + l_offset, j + l_offset])
                
                # Calculate distance between ligand atoms
                pos_i = ligand_pos[i]
                pos_j = ligand_pos[j]
                distance = np.linalg.norm(pos_i - pos_j)
                distance_class = discretize_distance_numpy(distance, discretization)
                
                # edge_feat: distance class
                edge_feat_list.append([distance_class])
                
                # Check if this pair has a bond in the original ligand_edge_index
                has_bond = False
                bond_features = np.zeros(const.N_BOND_TYPES)
                for e in range(ligand_edge_index.shape[1]):
                    if (ligand_edge_index[0, e].item() == i and ligand_edge_index[1, e].item() == j) or \
                       (ligand_edge_index[0, e].item() == j and ligand_edge_index[1, e].item() == i):
                        has_bond = True
                        bond_features = ligand_edge_attr[e]
                        break
                
                # edge_attr: [is_backbone, is_pocket_mol, bond_features(5), is_no_bond]
                is_no_bond = 0.0 if has_bond else 1.0
                edge_attr = np.concatenate([[0, 0], bond_features, [is_no_bond]])  # is_backbone=0, is_pocket_mol=0
                edge_attr_list.append(edge_attr)
                fixed_edge_mask_list.append(0)  # ligand internal edges are not fixed

    # cross edges between protein and ligand (not fixed, can be generated)
    for i in range(n_p):
        for j in range(n_l):
            edge_index_list.append([i, n_p + j])
            edge_index_list.append([n_p + j, i])
            
            # Calculate distance between protein and ligand atoms
            pos_i = pocket_pos[i]
            pos_j = ligand_pos[j]
            distance = np.linalg.norm(pos_i - pos_j)
            distance_class = discretize_distance_numpy(distance, discretization)
            
            # edge_feat: distance class (same for both directions)
            edge_feat_list.extend([[distance_class], [distance_class]])
            
            # edge_attr: [is_backbone, is_pocket_mol, bond_features(5), is_no_bond]
            edge_attr = [0, 1, 0, 0, 0, 0, 0, 0]  # is_no_bond=0 for cross edges
            edge_attr_list.extend([edge_attr, edge_attr])
            fixed_edge_mask_list.extend([0, 0])  # cross edges are not fixed

    edge_index = np.array(edge_index_list)
    edge_feat = np.array(edge_feat_list)  # (E, 1) - distance class
    edge_attr = np.array(edge_attr_list)  # (E, 8) - original edge features
    edge_mask = np.ones(len(edge_index_list))
    fixed_edge_mask = np.array(fixed_edge_mask_list)

    return {
        'positions': torch.tensor(positions, dtype=const.TORCH_FLOAT, device=device),
        'h': torch.tensor(one_hot, dtype=const.TORCH_FLOAT, device=device),
        'edge_index': torch.tensor(edge_index, dtype=const.TORCH_INT, device=device),
        'edge_feat': torch.tensor(edge_feat, dtype=torch.long, device=device),  # distance class as integer
        'node_attr': torch.tensor(node_attr, dtype=const.TORCH_FLOAT, device=device),
        'edge_attr': torch.tensor(edge_attr, dtype=const.TORCH_FLOAT, device=device),
        'node_mask': torch.tensor(node_mask, dtype=const.TORCH_FLOAT, device=device),
        'edge_mask': torch.tensor(edge_mask, dtype=const.TORCH_FLOAT, device=device),
        'fixed_node_mask': torch.tensor(fixed_node_mask, dtype=const.TORCH_FLOAT, device=device),
        'fixed_edge_mask': torch.tensor(fixed_edge_mask, dtype=const.TORCH_FLOAT, device=device),
    }

class DockingDist(BaseDataset):
    node_nf = 1
    edge_nf = 1  # distance class
    node_attr_nf = const.N_ATOM_TYPES + const.N_RESIDUE_TYPES
    edge_attr_nf = 3 + const.N_BOND_TYPES  # [is_backbone, is_pocket_mol, bond_features(5), is_no_bond]
    
    def __init__(self, device=None, split='train', table_name='moad_dataset', discretization='b12'):
        super().__init__(device, split, table_name)
        self.discretization = discretization


    def __getitem__(self, idx):
        actual_idx = self.valid_indices[idx]
        item_id = self.ids[actual_idx]
        name = self.names[actual_idx]
        
        data = self._load_graph_data(item_id)
        
        merged_data = merge_pocket_ligand_graphs_docking_dist(
            pocket_pos=data['pocket_coords'],
            pocket_one_hot=data['pocket_one_hot'],
            pocket_edge_index=data['pocket_edge_index'],
            pocket_edge_attr=data['pocket_edge_attr'],
            ligand_pos=data['ligand_coords'],
            ligand_one_hot=data['ligand_one_hot'],
            ligand_edge_index=data['ligand_edge_index'],
            ligand_edge_attr=data['ligand_edge_attr'],
            device=self.device,
            discretization=self.discretization
        )
        
        merged_data['name'] = name
        return merged_data
