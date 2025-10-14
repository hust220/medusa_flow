"""
Dataset configuration constants for MedusaFlow.

This module defines configuration parameters for different dataset types
used in the MedusaFlow molecular design and docking pipeline.
"""

from .. import const

# Dataset configuration dictionary
# Each entry contains hyperparameters specific to that dataset type
DATASET_CONFIGS = {
    'design3': {
        'dataset_class': 'Design3Dataset',
        'node_nf': const.N_ATOM_TYPES + const.N_RESIDUE_TYPES,
        'edge_nf': 2 + const.N_BOND_TYPES + 1,  # distance_<8A + distance_>=8A + bond types + is_no_bond
        'node_attr_nf': 1,
        'edge_attr_nf': 3,  # [is_protein, is_protein_ligand, is_ligand]
        'table_name': 'moad_dataset',
    },
    
    'design2': {
        'dataset_class': 'Design2Dataset', 
        'node_nf': const.N_ATOM_TYPES + const.N_RESIDUE_TYPES,
        'edge_nf': const.N_BOND_TYPES + 1,  # bond types + is_no_bond (no distance features for 2D)
        'node_attr_nf': 1,
        'edge_attr_nf': 3,  # [is_backbone, is_pocket_mol, is_mol_mol] (no distance for 2D)
        'table_name': 'moad_dataset',
    },
    
    'docking': {
        'dataset_class': 'DockingDataset',
        'node_nf': 1,
        'edge_nf': 1,  # simple edge features set to 1
        'node_attr_nf': const.N_ATOM_TYPES + const.N_RESIDUE_TYPES,
        'edge_attr_nf': 4 + const.N_BOND_TYPES,  # [distance, is_backbone, is_pocket_mol, bond_features(5), is_no_bond]
        'table_name': 'moad_dataset',
    },
    
    'docking_dist': {
        'dataset_class': 'DockingDist',
        'node_nf': 1,  # distance class
        'edge_nf': 1,  # distance class
        'node_attr_nf': const.N_ATOM_TYPES + const.N_RESIDUE_TYPES,
        'edge_attr_nf': 3 + const.N_BOND_TYPES,  # [is_backbone, is_pocket_mol, bond_features(5), is_no_bond]
        'table_name': 'moad_dataset',
        'generation_target': 'edge',  # Only generate edges (distances), not nodes
    },

    'design_interactions': {
        'dataset_class': 'DesignInteractions',
        'node_nf': const.N_RESIDUE_TYPES,  # equals N_UNRES_TYPES in this mode
        'edge_nf': 1,  # distance class
        'node_attr_nf': const.N_ATOM_TYPES,  # all-ones placeholder
        # edge_attr: [is_protein_internal, is_protein_ligand, is_ligand_internal, is_backbone_adjacent] + backbone_dist_one_hot
        # channel count depends on discretization bins, keep None as placeholder
        'edge_attr_nf': None,
        'table_name': None,
    }
}
