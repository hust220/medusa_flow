import numpy as np
import torch
from rdkit import Chem
from .. import const
from .utils import create_conformer

def get_bond_order(atom1, atom2, distance, check_exists=True, margins=const.MARGINS_EDM):
    """Determine bond order based on atom types and distance"""
    # Remove the incorrect distance scaling
    distance = 100 * distance  # This was causing the problem
    
    if check_exists:
        if atom1 not in const.BONDS_1:
            return 0
        if atom2 not in const.BONDS_1[atom1]:
            return 0

    # Check for single bonds
    if distance < const.BONDS_1[atom1][atom2] + margins[0]:
        # Check for double bonds
        if atom1 in const.BONDS_2 and atom2 in const.BONDS_2[atom1]:
            thr_bond2 = const.BONDS_2[atom1][atom2] + margins[1]
            if distance < thr_bond2:
                # Check for triple bonds
                if atom1 in const.BONDS_3 and atom2 in const.BONDS_3[atom1]:
                    thr_bond3 = const.BONDS_3[atom1][atom2] + margins[2]
                    if distance < thr_bond3:
                        return 3  # Triple
                return 2  # Double
        return 1  # Single
    return 0  # No bond

def build_molecules_design(hi, xi, margins=const.MARGINS_EDM):
    """Build molecules in design mode from predicted atom types and positions"""
    atom_types = torch.argmax(hi, dim=1).detach().cpu()
    positions = xi.detach().cpu()
    
    # Build molecule directly
    mol = Chem.RWMol()
    idx2atom = const.IDX2ATOM
    
    # Add atoms
    for atom_type in atom_types:
        atom_idx = int(atom_type.item())
        atom_name = idx2atom.get(atom_idx, 'X')
        mol.AddAtom(Chem.Atom('C' if atom_name == 'X' else atom_name))
    
    # Calculate distances and add bonds
    dists = torch.cdist(positions.unsqueeze(0), positions.unsqueeze(0), p=2).squeeze(0)
    for i in range(len(positions)):
        for j in range(i):
            pair = sorted([atom_types[i], atom_types[j]])
            order = get_bond_order(idx2atom[pair[0].item()], idx2atom[pair[1].item()], dists[i, j], margins=margins)
            if order > 0:
                mol.AddBond(i, j, const.BOND_DICT[order])
    
    mol.AddConformer(create_conformer(positions.numpy().astype(np.float64)))
    return mol

def build_molecules_design2(hi, edge_index, edge_mask, pred_edge, pocket_length, ligand_length):
    atom_types = torch.argmax(hi, dim=1).detach().cpu()

    edge_mask_flat = edge_mask.squeeze(-1).bool() if edge_mask is not None and edge_mask.dim() == 2 \
        else (edge_mask.bool() if edge_mask is not None else torch.ones(edge_index.shape[0], dtype=torch.bool, device=edge_index.device))

    valid_edge_index = edge_index[edge_mask_flat]
    
    # Convert dense pred_edge (n, n, edge_nf) to sparse format (n_edges, edge_nf)
    if pred_edge.dim() == 3:  # dense format (n, n, edge_nf)
        n_edges = edge_index.shape[0]
        pred_edge_sparse = torch.zeros(n_edges, pred_edge.shape[-1], device=pred_edge.device)
        for e in range(n_edges):
            u, v = edge_index[e, 0], edge_index[e, 1]
            pred_edge_sparse[e] = pred_edge[u, v]
        valid_pred_edge = pred_edge_sparse[edge_mask_flat]
    else:  # already sparse format
        valid_pred_edge = pred_edge[edge_mask_flat]

    lig_mask = (valid_edge_index[:, 0] >= pocket_length) & (valid_edge_index[:, 1] >= pocket_length)
    lig_edges = (valid_edge_index[lig_mask] - pocket_length).detach().cpu().numpy()
    lig_logits = valid_pred_edge[lig_mask].detach().cpu()

    bond_logits_by_pair = {}
    for e_idx, (u, v) in enumerate(lig_edges):
        a, b = (int(u), int(v)) if int(u) < int(v) else (int(v), int(u))
        bond_logits_by_pair[(a, b)] = lig_logits[e_idx]

    mol = Chem.RWMol()
    idx2atom = const.IDX2ATOM
    for atom_type in atom_types:
        atom_idx = int(atom_type.item())
        atom_name = idx2atom.get(atom_idx, 'X')
        mol.AddAtom(Chem.Atom('C' if atom_name == 'X' else atom_name))

    for j in range(ligand_length):
        for k in range(j + 1, ligand_length):
            logits = bond_logits_by_pair.get((j, k))
            if logits is None:
                continue
            pred_idx = int(torch.argmax(logits).item())
            if pred_idx >= const.N_BOND_TYPES:
                continue
            bond_type = const.IDX2BOND[pred_idx]
            if bond_type != 'UNKNOWN' and bond_type != 0:
                try:
                    mol.AddBond(j, k, bond_type)
                except:
                    pass

    return mol

def build_molecules_docking(hi, xi, original_ligand):
    """Build molecules in docking mode by updating positions of existing ligand atoms"""
    # Convert one-hot encoded features to atom types (though we don't use them in docking)
    positions = xi.detach().cpu()
    
    # Create a copy of the original ligand
    mol = Chem.RWMol(original_ligand)
    
    # Update atom positions directly
    conf = mol.GetConformer()
    for atom_idx in range(len(positions)):
        pos = positions[atom_idx]
        conf.SetAtomPosition(atom_idx, (pos[0].item(), pos[1].item(), pos[2].item()))
    
    return mol
