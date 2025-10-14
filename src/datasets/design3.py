import numpy as np
import torch
from .. import const
from .base import BaseDataset
from .utils import compute_l2_loss, compute_cross_entropy_loss, numbers_of_nodes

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
        i1 = pocket_edge_index[0, i]
        i2 = pocket_edge_index[1, i]
        edge_index_list.append([i1, i2])
        # edge_attr: [is_protein, is_protein_ligand, is_ligand]
        edge_attr_list.append([1.0, 0.0, 0.0])
        # edge_feat: [distance_<8A, distance_>=8A, is_single, is_double, is_triple, is_aromatic, is_unknown, is_no_bond]
        distance = pocket_edge_attr[i][0]  # distance from pocket_edge_attr
        distance_one_hot = np.array([1.0, 0.0]) if distance < 8.0 else np.array([0.0, 1.0])  # <8A or >=8A
        bond_features = np.zeros(const.N_BOND_TYPES)  # no bond type for protein internal edges
        is_no_bond = np.array([1.0])  # protein internal edges have no bonds
        edge_feat = np.concatenate([distance_one_hot, bond_features, is_no_bond])
        edge_feat_list.append(edge_feat)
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
            # edge_feat: [distance_<8A, distance_>=8A, is_single, is_double, is_triple, is_aromatic, is_unknown, is_no_bond]
            distance_one_hot = np.zeros(2)  # no distance features for ligand internal edges
            is_no_bond = np.array([0.0]) if has_bond else np.array([1.0])
            edge_feat = np.concatenate([distance_one_hot, bond_features, is_no_bond])
            edge_feat_list.extend([edge_feat, edge_feat])
            edge_sample_mask_list.extend([1, 1])  # ligand internal edges are sampled

    # cross edges between protein and ligand (included in edge_sample_mask)
    for i in range(n_p):
        for j in range(n_l):
            edge_index_list.append([i, n_p + j])
            edge_index_list.append([n_p + j, i])
            # edge_attr: [is_protein, is_protein_ligand, is_ligand]
            edge_attr_list.extend([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
            # edge_feat: [distance_<8A, distance_>=8A, is_single, is_double, is_triple, is_aromatic, is_unknown, is_no_bond]
            distance_one_hot = np.zeros(2)  # no distance features for cross edges
            bond_features = np.zeros(const.N_BOND_TYPES)  # no bond type for cross edges
            is_no_bond = np.array([1.0])  # cross edges have no bonds
            edge_feat = np.concatenate([distance_one_hot, bond_features, is_no_bond])
            edge_feat_list.extend([edge_feat, edge_feat])  # bidirectional edges
            edge_sample_mask_list.extend([1, 1])  # cross edges are sampled

    edge_index = np.array(edge_index_list)  # (E, 2)
    edge_feat = np.array(edge_feat_list)  # (E, 2 + N_BOND_TYPES + 1) - new format: [distance_<8A, distance_>=8A, bond_types, is_no_bond]
    edge_attr = np.array(edge_attr_list)  # (E, 3) - [is_protein, is_protein_ligand, is_ligand]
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

class Design3Dataset(BaseDataset):
    node_nf = const.N_ATOM_TYPES + const.N_RESIDUE_TYPES
    edge_nf = 2 + const.N_BOND_TYPES + 1  # distance_<8A + distance_>=8A + bond types + is_no_bond
    node_attr_nf = 1
    edge_attr_nf = 3  # [is_protein, is_protein_ligand, is_ligand]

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
        
        # Use the merge function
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
