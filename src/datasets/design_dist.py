import numpy as np
import torch
from .. import const
from ..db_utils import db_connection
from ..pdb_utils import Structure
from ..unres import N_UNRES_TYPES
from .design_interactions import parse_ligand_from_mol, parse_protein_unres_from_structure
from rdkit import Chem
from .distance_discretization import discretize_distance_numpy, get_num_distance_bins


def merge_unres_ligand_graphs_design_dist(protein, ligand, config):
    """Same as design_interactions merge, plus protein–ligand distance one-hot in edge_attr."""
    unres_positions = protein['positions']
    unres_types = protein['types']
    unres_backbone_mask = protein.get('backbone_mask', None)
    node_residue_index = protein.get('residue_index', None)
    node_chain_index = protein.get('chain_index', None)
    node_chain_seq_index = protein.get('chain_seq_index', None)

    ligand_pos = ligand['positions']
    ligand_one_hot = ligand['one_hot']

    device = config['device']
    discretization = config.get('discretization', 'b12')

    n_unres = unres_positions.shape[0]
    n_ligand = ligand_pos.shape[0]

    positions = np.concatenate([unres_positions, ligand_pos], axis=0)
    n_total = positions.shape[0]

    h = np.zeros((n_total, N_UNRES_TYPES), dtype=np.float32)
    for i in range(n_unres):
        t = int(unres_types[i]) if isinstance(unres_types[i], (int, np.integer)) else int(unres_types[i].item())
        if 0 <= t < N_UNRES_TYPES:
            h[i, t] = 1.0

    node_attr = np.ones((n_total, const.N_ATOM_TYPES), dtype=np.float32)

    edge_index_list = []
    edge_feat_list = []
    edge_attr_list = []
    fixed_edge_mask_list = []

    # Use b12 bins for backbone one-hot, b9 bins for protein–ligand one-hot; edge_feat remains b12
    num_bins_b12 = get_num_distance_bins('b12')
    num_bins_b9 = get_num_distance_bins('b9')
    if unres_backbone_mask is None:
        unres_backbone_mask = np.zeros(n_unres, dtype=bool)
    else:
        if isinstance(unres_backbone_mask, torch.Tensor):
            unres_backbone_mask = unres_backbone_mask.cpu().numpy().astype(bool)
        else:
            unres_backbone_mask = np.asarray(unres_backbone_mask).astype(bool)

    backbone_order_index = np.full(n_unres, -1, dtype=np.int32)
    order = 0
    for idx in range(n_unres):
        if unres_backbone_mask[idx]:
            backbone_order_index[idx] = order
            order += 1

    if node_residue_index is None:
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

            distance = np.linalg.norm(positions[i] - positions[j])
            # edge_feat uses b12 discretization
            distance_class = discretize_distance_numpy(distance, 'b12')
            edge_feat_list.append([distance_class])

            is_protein_internal = 1.0 if (i < n_unres and j < n_unres) else 0.0
            is_ligand_internal = 1.0 if (i >= n_unres and j >= n_unres) else 0.0
            is_protein_ligand = 1.0 if ((i < n_unres and j >= n_unres) or (i >= n_unres and j < n_unres)) else 0.0

            backbone_one_hot = np.zeros(num_bins_b12, dtype=np.float32)
            is_backbone_adjacent = 0.0
            if is_protein_internal == 1.0:
                ci = int(node_chain_index[i])
                cj = int(node_chain_index[j])
                oi = int(node_chain_seq_index[i])
                oj = int(node_chain_seq_index[j])
                if ci == cj and oi >= 0 and oj >= 0 and abs(oi - oj) == 1:
                    is_backbone_adjacent = 1.0
                if unres_backbone_mask[i] and unres_backbone_mask[j]:
                    bb_class = discretize_distance_numpy(distance, 'b12')
                    if 0 <= bb_class < num_bins_b12:
                        backbone_one_hot[bb_class] = 1.0

            # protein–ligand distance one-hot (only for cross edges)
            pl_one_hot = np.zeros(num_bins_b9, dtype=np.float32)
            if is_protein_ligand == 1.0:
                pl_class = discretize_distance_numpy(distance, 'b9')
                if 0 <= pl_class < num_bins_b9:
                    pl_one_hot[pl_class] = 1.0

            edge_attr = np.concatenate((
                np.array([is_protein_internal, is_protein_ligand, is_ligand_internal, is_backbone_adjacent], dtype=np.float32),
                backbone_one_hot,
                pl_one_hot
            )).astype(np.float32)
            edge_attr_list.append(edge_attr)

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
        'fixed_edge_mask': torch.tensor(np.zeros(len(edge_index_list), dtype=np.float32), dtype=const.TORCH_FLOAT, device=device),
    }


class DesignDist(torch.utils.data.Dataset):
    node_nf = N_UNRES_TYPES
    edge_nf = 1
    node_attr_nf = const.N_ATOM_TYPES
    # edge_attr: 4 flags + backbone one-hot + protein-ligand one-hot (bins depend on config)
    edge_attr_nf = None

    def __init__(self, device=None, split='train', discretization='b12'):
        self.device = device
        self.split = split
        self.discretization = discretization
        with db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT p.name as pocket_name, p.pdb as pocket_pdb, l.mol as ligand_mol
                FROM moad_pockets p
                JOIN moad_ligands l ON p.ligand_name = l.name
                WHERE p.split = %s
                ORDER BY p.name
                """,
                (split,),
            )
            self.samples = cursor.fetchall()
            cursor.close()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        pocket_name, pocket_pdb, ligand_mol = self.samples[idx]

        mol = Chem.MolFromMolBlock(ligand_mol, sanitize=False, removeHs=True)
        if mol is None or mol.GetNumAtoms() == 0:
            raise ValueError(f"Failed to parse ligand or empty ligand for sample {pocket_name}")
        mol = Chem.RemoveHs(mol)
        if mol.GetNumAtoms() == 0:
            raise ValueError(f"Ligand has zero atoms after removing hydrogens for sample {pocket_name}")
        ligand_pos, ligand_one_hot, ligand_edge_index, ligand_edge_attr = parse_ligand_from_mol(mol)

        structure = Structure()
        structure.read(pocket_pdb, skip_water=True)
        if len(structure.models) == 0:
            raise ValueError(f"No models found in pocket PDB for sample {pocket_name}")
        protein_unres = parse_protein_unres_from_structure(structure)
        if protein_unres is None:
            raise ValueError(f"Failed to build UNRES graph for sample {pocket_name}")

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
        }
        config = {
            'device': self.device,
            'discretization': self.discretization,
        }

        merged = merge_unres_ligand_graphs_design_dist(protein, ligand, config)
        merged['name'] = pocket_name
        return merged
