import numpy as np
from .. import const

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

def numbers_of_nodes(mask):
    # mask: (B, N, 1)
    import torch
    return torch.sum(mask.squeeze(2), dim=1)

def compute_cross_entropy_loss(true_features, pred_features, sample_mask):
    import torch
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
