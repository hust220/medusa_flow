import numpy as np
import torch
import pickle
import time
from torch.utils.data import Dataset
from .. import const
from ..db_utils import db_connection
from ..pdb_utils import Structure
from ..unres import residue_to_unres_beads, N_UNRES_TYPES
from rdkit import Chem
from .distance_discretization import discretize_distance_numpy, get_num_distance_bins

def parse_ligand_from_mol(mol):
    """Parse ligand molecule from RDKit mol object"""
    if mol is None:
        return None, None, None, None
    
    # Get atom coordinates
    conf = mol.GetConformer()
    positions = []
    atom_types = []
    
    for atom in mol.GetAtoms():
        pos = conf.GetAtomPosition(atom.GetIdx())
        positions.append([pos.x, pos.y, pos.z])
        
        # Get atom type
        element = atom.GetSymbol()
        if element in const.ATOM2IDX:
            atom_types.append(const.ATOM2IDX[element])
        else:
            atom_types.append(const.ATOM2IDX['X'])  # Unknown atom type
    
    positions = np.array(positions, dtype=np.float32)
    
    # Create one-hot encoding for atom types
    one_hot = np.zeros((len(atom_types), const.N_ATOM_TYPES))
    for i, atom_type in enumerate(atom_types):
        one_hot[i, atom_type] = 1.0
    
    # Create edges (all pairs for now, simplified)
    n_atoms = len(positions)
    edge_index = []
    edge_attr = []
    
    for i in range(n_atoms):
        for j in range(i + 1, n_atoms):
            # Check if there's a bond
            bond = mol.GetBondBetweenAtoms(i, j)
            if bond is not None:
                bond_type = bond.GetBondType()
                if bond_type in const.BOND2IDX:
                    bond_idx = const.BOND2IDX[bond_type]
                else:
                    bond_idx = const.BOND2IDX['UNKNOWN']
            else:
                bond_idx = const.BOND2IDX['UNKNOWN']
            
            # Add bidirectional edges
            edge_index.extend([[i, j], [j, i]])
            edge_attr.extend([bond_idx, bond_idx])
    
    edge_index = np.array(edge_index).T if edge_index else np.empty((2, 0), dtype=int)
    edge_attr = np.array(edge_attr) if edge_attr else np.empty(0, dtype=int)
    
    return positions, one_hot, edge_index, edge_attr

def parse_protein_unres_from_structure(structure):
    """Parse protein UNRES representation and indexing from a Structure instance (model 0)."""
    if len(structure.models) == 0:
        return None
    model = structure.models[0]
    positions_list = []
    types_list = []
    backbone_mask_list = []
    sidechain_mask_list = []
    residue_index_per_node_list = []
    chain_index_per_node_list = []
    chain_seq_index_per_node_list = []

    residue_order = 0
    chain_order = 0
    for chain in model:
        for residue in chain:
            if residue.is_hetatm():
                continue
            bb_coord, sc_coord, bb_idx, sc_idx = residue_to_unres_beads(residue)
            if bb_coord is not None:
                positions_list.append(bb_coord)
                types_list.append(bb_idx)
                backbone_mask_list.append(True)
                sidechain_mask_list.append(False)
                residue_index_per_node_list.append(residue_order)
                chain_index_per_node_list.append(chain_order)
                chain_seq_index_per_node_list.append(residue_order)
            if sc_coord is not None and sc_idx is not None:
                positions_list.append(sc_coord)
                types_list.append(sc_idx)
                backbone_mask_list.append(False)
                sidechain_mask_list.append(True)
                residue_index_per_node_list.append(residue_order)
                chain_index_per_node_list.append(chain_order)
                chain_seq_index_per_node_list.append(residue_order)
            if bb_coord is not None:
                residue_order += 1
        chain_order += 1

    return {
        'positions': np.array(positions_list, dtype=np.float32),
        'types': np.array(types_list, dtype=np.int64),
        'backbone_mask': np.array(backbone_mask_list, dtype=bool),
        'sidechain_mask': np.array(sidechain_mask_list, dtype=bool),
        'residue_index': np.array(residue_index_per_node_list, dtype=np.int32),
        'chain_index': np.array(chain_index_per_node_list, dtype=np.int32),
        'chain_seq_index': np.array(chain_seq_index_per_node_list, dtype=np.int32),
    }

def merge_unres_ligand_graphs(protein, ligand, config):
    """Merge UNRES protein and ligand graphs for interaction prediction with full connectivity"""
    # Unpack grouped inputs
    unres_positions = protein['positions']
    unres_types = protein['types']
    unres_backbone_mask = protein.get('backbone_mask', None)
    node_residue_index = protein.get('residue_index', None)
    node_chain_index = protein.get('chain_index', None)
    node_chain_seq_index = protein.get('chain_seq_index', None)

    ligand_pos = ligand['positions']
    ligand_one_hot = ligand['one_hot']
    ligand_edge_index = ligand.get('edge_index', None)
    ligand_edge_attr = ligand.get('edge_attr', None)

    device = config['device']
    discretization = config.get('discretization', 'b12')

    n_unres = unres_positions.shape[0]
    n_ligand = ligand_pos.shape[0]
    
    # Combine positions
    positions = np.concatenate([unres_positions, ligand_pos], axis=0)
    n_total = positions.shape[0]
    
    # h: UNRES one-hot by type for protein nodes; zeros for ligand nodes
    h = np.zeros((n_total, N_UNRES_TYPES), dtype=np.float32)
    for i in range(n_unres):
        unres_type_idx = int(unres_types[i]) if isinstance(unres_types[i], (int, np.integer)) else int(unres_types[i].item())
        if 0 <= unres_type_idx < N_UNRES_TYPES:
            h[i, unres_type_idx] = 1.0
    
    # node_attr: all ones
    node_attr = np.ones((n_total, const.N_ATOM_TYPES), dtype=np.float32)
    
    # Fully connected edges (directed), no self-loops
    edge_index_list = []
    edge_feat_list = []
    edge_attr_list = []
    fixed_edge_mask_list = []
    
    # Bond features are not used in this variant; only protein/ligand relation flags are encoded
    num_bins = get_num_distance_bins(discretization)
    if unres_backbone_mask is None:
        unres_backbone_mask = np.zeros(n_unres, dtype=bool)
    else:
        # ensure numpy boolean array
        if isinstance(unres_backbone_mask, torch.Tensor):
            unres_backbone_mask = unres_backbone_mask.cpu().numpy().astype(bool)
        else:
            unres_backbone_mask = np.asarray(unres_backbone_mask).astype(bool)

    # Precompute backbone order indices and node->residue index mapping
    backbone_order_index = np.full(n_unres, -1, dtype=np.int32)
    order = 0
    for idx in range(n_unres):
        if unres_backbone_mask[idx]:
            backbone_order_index[idx] = order
            order += 1

    # Residue/chain indices per UNRES node
    if node_residue_index is None:
        # Fallback: backbone uses own order index; sidechain maps to nearest backbone residue by Euclidean distance
        node_residue_index = np.full(n_unres, -1, dtype=np.int32)
        bb_indices = np.where(unres_backbone_mask)[0]
        bb_order = backbone_order_index[bb_indices]
        bb_positions = unres_positions[bb_indices] if bb_indices.size > 0 else np.empty((0, 3), dtype=np.float32)
        for idx in range(n_unres):
            if unres_backbone_mask[idx]:
                node_residue_index[idx] = backbone_order_index[idx]
            else:
                if bb_indices.size == 0:
                    node_residue_index[idx] = -1
                else:
                    dists = np.linalg.norm(bb_positions - unres_positions[idx], axis=1)
                    nearest = int(np.argmin(dists))
                    node_residue_index[idx] = int(bb_order[nearest])
    else:
        if isinstance(node_residue_index, torch.Tensor):
            node_residue_index = node_residue_index.cpu().numpy().astype(np.int32)
        else:
            node_residue_index = np.asarray(node_residue_index).astype(np.int32)

    # Chain index per node (int) and chain-sequence index per node (int)
    if node_chain_index is None:
        node_chain_index = np.zeros(n_unres, dtype=np.int32)
    else:
        node_chain_index = np.asarray(node_chain_index).astype(np.int32)
    if node_chain_seq_index is None:
        node_chain_seq_index = node_residue_index
    else:
        node_chain_seq_index = np.asarray(node_chain_seq_index).astype(np.int32)
    
    for i in range(n_total):
        for j in range(n_total):
            if i == j:
                continue
            edge_index_list.append([i, j])
            
            # Distance feature (force b9 discretization)
            distance = np.linalg.norm(positions[i] - positions[j])
            distance_class = discretize_distance_numpy(distance, 'b9')
            edge_feat_list.append([distance_class])
            
            # Edge attributes: [is_protein_internal, is_protein_ligand, is_ligand_internal, is_backbone_adjacent, backbone_dist_one_hot(num_bins)]
            is_protein_internal = 1.0 if (i < n_unres and j < n_unres) else 0.0
            is_ligand_internal = 1.0 if (i >= n_unres and j >= n_unres) else 0.0
            is_protein_ligand = 1.0 if ((i < n_unres and j >= n_unres) or (i >= n_unres and j < n_unres)) else 0.0

            backbone_one_hot = np.zeros(num_bins, dtype=np.float32)
            is_backbone_adjacent = 0.0
            if is_protein_internal == 1.0:
                # Same chain and adjacent in per-chain sequence index
                ci = int(node_chain_index[i])
                cj = int(node_chain_index[j])
                oi = int(node_chain_seq_index[i])
                oj = int(node_chain_seq_index[j])
                if ci == cj and oi >= 0 and oj >= 0 and abs(oi - oj) == 1:
                    is_backbone_adjacent = 1.0
                # Backbone distance one-hot only when both are backbone nodes
                if unres_backbone_mask[i] and unres_backbone_mask[j]:
                    bb_distance_class = discretize_distance_numpy(distance, discretization)
                    if 0 <= bb_distance_class < num_bins:
                        backbone_one_hot[bb_distance_class] = 1.0

            edge_attr = np.concatenate((
                np.array([is_protein_internal, is_protein_ligand, is_ligand_internal, is_backbone_adjacent], dtype=np.float32),
                backbone_one_hot
            )).astype(np.float32)
            edge_attr_list.append(edge_attr)
            
            # fixed_edge_mask: 1 for intra-protein/intra-ligand, 0 for cross
            fixed_edge_mask_list.append(1.0 if (is_protein_internal == 1.0 or is_ligand_internal == 1.0) else 0.0)
    
    return {
        'positions': torch.tensor(positions, dtype=const.TORCH_FLOAT, device=device),
        'h': torch.tensor(h, dtype=const.TORCH_FLOAT, device=device),
        'edge_index': torch.tensor(
            np.array(edge_index_list, dtype=np.int32),
            dtype=const.TORCH_INT, device=device
        ),
        'edge_feat': torch.tensor(
            np.array(edge_feat_list, dtype=np.int64),
            dtype=torch.long, device=device
        ),
        'node_attr': torch.tensor(node_attr, dtype=const.TORCH_FLOAT, device=device),
        'edge_attr': torch.tensor(
            np.array(edge_attr_list, dtype=np.float32),
            dtype=const.TORCH_FLOAT, device=device
        ),
        'node_mask': torch.tensor(np.ones(n_total, dtype=np.float32), dtype=const.TORCH_FLOAT, device=device),
        'edge_mask': torch.tensor(np.ones(len(edge_index_list), dtype=np.float32), dtype=const.TORCH_FLOAT, device=device),
        'fixed_node_mask': torch.tensor(np.ones(n_total, dtype=np.float32), dtype=const.TORCH_FLOAT, device=device),
        'fixed_edge_mask': torch.tensor(np.array(fixed_edge_mask_list, dtype=np.float32), dtype=const.TORCH_FLOAT, device=device),
    }

class DesignInteractions(Dataset):
    """Dataset for protein-ligand interaction design using UNRES coarse-grained representation"""
    
    node_nf = N_UNRES_TYPES  # UNRES type one-hot size
    edge_nf = 1  # Distance class
    node_attr_nf = const.N_ATOM_TYPES  # Keep same interface; now all ones
    # edge_attr channels: 3 relation flags + is_backbone_adjacent + backbone distance one-hot
    # We keep this as a placeholder; actual channel count depends on discretization at runtime.
    edge_attr_nf = None
    
    def __init__(self, device=None, split='train', discretization='b12'):
        self.device = device
        self.split = split
        self.discretization = discretization
        self.cache = {}
        
        try:
            with db_connection() as conn:
                start_time = time.time()
                print(f'Loading dataset IDs from MOAD database for split "{split}"...')
                cursor = conn.cursor()
                
                # Query to get pocket-ligand pairs for the specified split
                cursor.execute("""
                    SELECT p.name as pocket_name, p.pdb as pocket_pdb, l.mol as ligand_mol
                    FROM moad_pockets p
                    JOIN moad_ligands l ON p.ligand_name = l.name
                    WHERE p.split = %s
                    ORDER BY p.name
                """, (split,))
                results = cursor.fetchall()
                cursor.close()
                
                self.samples = results
                print(f'Loaded {len(self.samples)} samples for split "{split}", Time: {time.time() - start_time:.2f}s')
                
        except Exception as e:
            print(f"Error loading dataset from database: {str(e)}")
            raise e
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        pocket_name, pocket_pdb, ligand_mol = self.samples[idx]
        
        # Parse ligand
        mol = Chem.MolFromMolBlock(ligand_mol, sanitize=False, removeHs=True)
        if mol is None or mol.GetNumAtoms() == 0:
            raise ValueError(f"Failed to parse ligand or empty ligand for sample {pocket_name}")
        
        mol = Chem.RemoveHs(mol)
        if mol.GetNumAtoms() == 0:
            raise ValueError(f"Ligand has zero atoms after removing hydrogens for sample {pocket_name}")
        
        ligand_pos, ligand_one_hot, ligand_edge_index, ligand_edge_attr = parse_ligand_from_mol(mol)
        
        # Parse protein pocket using UNRES (let exceptions propagate)
        structure = Structure()
        structure.read(pocket_pdb, skip_water=True)
        if len(structure.models) == 0:
            raise ValueError(f"No models found in pocket PDB for sample {pocket_name}")
        protein_unres = parse_protein_unres_from_structure(structure)
        if protein_unres is None:
            raise ValueError(f"Failed to build UNRES graph for sample {pocket_name}")
        
        # Merge UNRES protein and ligand graphs
        protein = {
            'positions': protein_unres['positions'],
            'types': protein_unres['types'],
            'backbone_mask': protein_unres['backbone_mask'],
            'residue_index': protein_unres['residue_index'],
            'chain_index': protein_unres['chain_index'],
            'chain_seq_index': protein_unres['chain_seq_index'],
        }
        ligand = {
            'positions': ligand_pos,
            'one_hot': ligand_one_hot,
            'edge_index': ligand_edge_index,
            'edge_attr': ligand_edge_attr,
        }
        config = {
            'device': self.device,
            'discretization': self.discretization,
        }

        merged_data = merge_unres_ligand_graphs(protein, ligand, config)
        
        merged_data['name'] = pocket_name
        return merged_data
