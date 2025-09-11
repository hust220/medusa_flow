import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from tqdm import tqdm

from src import utils
from src.egnn1 import Dynamics3D, Dynamics2D, FeatureEmbedding


# ==========================
# Minimal DeFoG-style helpers
# ==========================

def _p_xt_g_x1(X1, E1, t, limit_X, limit_E):
    # Compute p(X_t | X_1) and p(E_t | E_1) as linear interpolation
    # between the terminal one-hot labels and the limit distributions.
    # This matches DeFoG's discrete noise schedule used for training.
    #
    # Args:
    #   X1, E1: terminal discrete labels (B, N) and (B, N, N) - integer indices
    #   t: time tensor (B, 1) - interpolation weight from 0 to 1
    #   limit_X, limit_E: limit distributions (DX,) and (DE,) - probability vectors
    # Returns:
    #   Xt, Et: interpolated probabilities (B, N, DX) and (B, N, N, DE)
    device = X1.device
    t_time = t.squeeze(-1)[:, None, None]  # (B, 1, 1) for broadcasting
    X1_onehot = F.one_hot(X1, num_classes=limit_X.numel()).float()
    E1_onehot = F.one_hot(E1, num_classes=limit_E.numel()).float()
    # Linear interpolation: p_t = t * onehot + (1-t) * limit
    Xt = t_time * X1_onehot + (1 - t_time) * limit_X[None, None, :]
    Et = t_time[:, None] * E1_onehot + (1 - t_time[:, None]) * limit_E[None, None, None, :]
    return Xt.clamp(min=0.0, max=1.0), Et.clamp(min=0.0, max=1.0)


def _dt_p_xt_g_x1(X1, E1, limit_X, limit_E):
    # Compute time derivatives d/dt p(X_t|X_1) and d/dt p(E_t|E_1)
    # for the linear schedule above. Since p_t = t * onehot + (1-t) * limit,
    # the derivative is simply (onehot - limit).
    #
    # Args:
    #   X1, E1: terminal discrete labels (B, N) and (B, N, N) - integer indices
    #   limit_X, limit_E: limit distributions (DX,) and (DE,) - probability vectors
    # Returns:
    #   dX, dE: derivatives (B, N, DX) and (B, N, N, DE) - rate of change
    X1_onehot = F.one_hot(X1, num_classes=limit_X.numel()).float()
    E1_onehot = F.one_hot(E1, num_classes=limit_E.numel()).float()
    # Derivative of linear interpolation: d/dt [t*onehot + (1-t)*limit] = onehot - limit
    dX = X1_onehot - limit_X[None, None, :]
    dE = E1_onehot - limit_E[None, None, None, :]
    return dX, dE


def _sample_discrete_features(probX, probE, node_mask):
    # Multinomial sampling of node and edge classes from probability tensors.
    # Nodes: shape (B, N, DX); Edges: shape (B, N, N, DE)
    # Masked rows/entries are set to uniform to avoid invalid sampling.
    #
    # Args:
    #   probX: node probabilities (B, N, DX) - each row should sum to 1
    #   probE: edge probabilities (B, N, N, DE) - each entry should sum to 1
    #   node_mask: valid nodes (B, N) - boolean mask
    # Returns:
    #   X_t, E_t: sampled discrete labels (B, N) and (B, N, N) - integer indices
    bs, n, _ = probX.shape
    probX = probX.clone()
    probE = probE.clone()
    # Convert node_mask to boolean for logical operations
    # node_mask might have shape (bs, n, 1), so squeeze the last dimension
    node_mask_bool = node_mask.squeeze(-1).bool()  # (bs, n)
    probX[~node_mask_bool] = 1.0 / probX.shape[-1]  # Set masked nodes to uniform
    probX = probX.reshape(bs * n, -1)
    X_t = probX.multinomial(1, replacement=True).reshape(bs, n)  # Sample node classes
    inverse_edge_mask = ~(node_mask_bool.unsqueeze(1) * node_mask_bool.unsqueeze(2))
    diag_mask = torch.eye(n, device=node_mask.device).unsqueeze(0).expand(bs, -1, -1)
    probE[inverse_edge_mask] = 1.0 / probE.shape[-1]  # Set invalid edges to uniform
    probE[diag_mask.bool()] = 1.0 / probE.shape[-1]   # Set diagonal to uniform
    probE = probE.reshape(bs * n * n, -1)
    E_t = probE.multinomial(1, replacement=True).reshape(bs, n, n)  # Sample edge classes
    E_t = torch.triu(E_t, diagonal=1)  # Keep only upper triangular
    E_t = E_t + torch.transpose(E_t, 1, 2)  # Make symmetric
    return X_t, E_t

class _RateMatrixDesigner:
    # Build R_t by combining: R★ (optimal matching term), R^DB (stochasticity, eta),
    # and R^TG (target guidance, omega). This follows DeFoG's sampler.
    #
    # The rate matrix R_t describes transition rates between discrete states.
    # Each entry R_t[i,j] gives the rate of transitioning from state i to state j.
    def __init__(self, eta: float, omega: float, limit_X: torch.Tensor, limit_E: torch.Tensor):
        # eta: stochasticity parameter (0=deterministic, >0=more random)
        # omega: target guidance parameter (0=no guidance, >0=stronger toward target)
        # limit_X, limit_E: limit distributions for nodes and edges
        self.eta = eta
        self.omega = omega
        self.limit_X = limit_X
        self.limit_E = limit_E

    def compute(self, t, node_mask, G_t, G1_pred):
        # Inputs:
        #  - t: current time (B,1) - interpolation weight from 0 to 1
        #  - node_mask: valid nodes (B,N) - boolean mask
        #  - G_t: current one-hot nodes/edges (B,N,DX), (B,N,N,DE) - current state
        #  - G1_pred: terminal probabilities from model (B,N,DX), (B,N,N,DE) - target distribution
        # Output:
        #  - R_X, R_E: rate matrices (B,N,DX), (B,N,N,DE) - transition rates between states
        X_t, E_t = G_t
        X1_prob, E1_prob = G1_pred
        bs, n, dx = X_t.shape
        de = E_t.shape[-1]
        X_t_label = X_t.argmax(-1, keepdim=True)  # Current node classes (B,N,1)
        E_t_label = E_t.argmax(-1, keepdim=True)  # Current edge classes (B,N,N,1)
        # Sample terminal labels from model's terminal probabilities to form guidance
        X1_samp = X1_prob.reshape(bs * n, dx).multinomial(1).reshape(bs, n)
        E1_samp = E1_prob.reshape(bs * n * n, de).multinomial(1).reshape(bs, n, n)

        # Compute p_t and its time derivative at current labels, as required by R★
        # p_t: probability of being at current state given terminal state
        # dt_p_t: rate of change of this probability
        dX, dE = _dt_p_xt_g_x1(X1_samp, E1_samp, self.limit_X, self.limit_E)
        pX, pE = _p_xt_g_x1(X1_samp, E1_samp, t, self.limit_X, self.limit_E)

        pt_at_Xt = pX.gather(-1, X_t_label).squeeze(-1)  # p_t at current node state (B,N)
        pt_at_Et = pE.gather(-1, E_t_label).squeeze(-1)  # p_t at current edge state (B,N,N)
        Z_X = torch.count_nonzero(pX, dim=-1)  # Support size for nodes (B,N) - how many non-zero probs
        Z_E = torch.count_nonzero(pE, dim=-1)  # Support size for edges (B,N,N) - how many non-zero probs

        dt_at_Xt = dX.gather(-1, X_t_label).squeeze(-1)
        dt_at_Et = dE.gather(-1, E_t_label).squeeze(-1)
        # R★: optimal term derived from flow matching in discrete space
        # Formula: R★[i,j] = max(0, dt_p[j] - dt_p[i]) / (Z[i] * p_t[i])
        # This ensures the flow follows the optimal path from current to terminal state
        Rstar_X = F.relu(dX - dt_at_Xt[:, :, None]) / (Z_X * pt_at_Xt + 1e-12)[:, :, None]
        Rstar_E = F.relu(dE - dt_at_Et[:, :, :, None]) / (Z_E * pt_at_Et + 1e-12)[:, :, :, None]

        # R^DB: stochasticity term scaled by eta over the support of p_t
        # Formula: R^DB[i,j] = eta * p_t[j] (if j is in support)
        # This adds random exploration proportional to the probability of reaching state j
        Rdb_X = pX * self.eta
        Rdb_E = pE * self.eta

        X1_onehot = F.one_hot(X1_samp, num_classes=dx).float()
        E1_onehot = F.one_hot(E1_samp, num_classes=de).float()
        mask_X = (X1_samp.unsqueeze(-1) != X_t_label).float()  # Only guide to different states
        mask_E = (E1_samp.unsqueeze(-1) != E_t_label).float()  # Only guide to different states
        # R^TG: target guidance toward a sampled terminal class, scaled by omega
        # Formula: R^TG[i,j] = omega * onehot_target[j] / (Z[i] * p_t[i]) (if j != i)
        # This pulls the flow toward the predicted terminal state
        Rtg_X = (X1_onehot * self.omega * mask_X) / (Z_X * pt_at_Xt + 1e-12)[:, :, None]
        Rtg_E = (E1_onehot * self.omega * mask_E) / (Z_E * pt_at_Et + 1e-12)[:, :, :, None]

        # Final rate matrices with numerical stabilizations
        # R_t = R★ + R^DB + R^TG: combines optimal flow, stochasticity, and target guidance
        R_X = torch.nan_to_num(Rstar_X + Rdb_X + Rtg_X, nan=0.0, posinf=0.0, neginf=0.0)
        R_E = torch.nan_to_num(Rstar_E + Rdb_E + Rtg_E, nan=0.0, posinf=0.0, neginf=0.0)
        return R_X, R_E

def sample_time_with_dense_sampling(T, batch_size, device, time_sampling_power):
    # Sample uniform random variables
    u = torch.rand(batch_size, 1, device=device)
    
    # Transform to non-uniform time distribution: t = u^(1/power)
    # This gives more samples near t=1 when power > 1
    t = u ** (1.0 / time_sampling_power)
    return t

def sample_combined_position_feature_noise(n_samples, n_nodes, mask, nf, pos_dim):
    z_x = utils.sample_gaussian_with_mask(
        size=(n_samples, n_nodes, pos_dim),
        device=mask.device,
        node_mask=mask,
    )
    z_h = utils.sample_gaussian_with_mask(
        size=(n_samples, n_nodes, nf),
        device=mask.device,
        node_mask=mask,
    )
    z = torch.cat([z_x, z_h], dim=2)
    return z

class FlowMatching3D(torch.nn.Module):
    """
    Flow Matching model for protein-ligand generation (3D)
    Based on the flow matching approach from yueldock, adapted for MedusaFlow
    """
    def __init__(self, **kwargs):
        super().__init__()

        self.T = kwargs['flow_matching_steps']
        self.sigma = kwargs['flow_matching_sigma']
        self.dataset = kwargs['dataset_class']
        self.time_sampling_power = kwargs['time_sampling_power']

        self.dynamics = Dynamics3D(**kwargs)

    def forward(self, data):
        x = data['positions']
        h = data['one_hot']
        edge_index = data['edge_index']
        edge_feat = data['edge_feat']
        node_attr = data['node_attr']
        edge_attr = data['edge_attr']

        node_mask = data['node_mask']
        edge_mask = data['edge_mask']
        node_sample_mask = data['node_sample_mask']
        edge_sample_mask = data['edge_sample_mask']

        # Concatenation
        xh = torch.cat([x, h], dim=2)

        bs, n_nodes, node_nf = h.shape

        # Sample random time t with dense sampling near t=1
        batch_size = x.size(0)
        t = sample_time_with_dense_sampling(self.T, batch_size, x.device, self.time_sampling_power)

        # Flow matching interpolation: x_t = (1-t) * x_0 + t * x_1 + sigma * noise
        # where x_0 is noise and x_1 is data
        
        # Sample noise for ligand only (during training)
        noise = sample_combined_position_feature_noise(
            n_samples=batch_size,
            n_nodes=n_nodes,
            mask=node_sample_mask,
            nf=node_nf,
            pos_dim=3,
        )
        
        protein_mask = (1 - node_sample_mask) * node_mask
        ligand_mask = node_sample_mask

        # Sample from prior (noise) for x_0 - only for ligand
        x_0 = xh * protein_mask + torch.randn_like(xh) * ligand_mask

        # initialize a new edge_feat with ones
        edge_feat0 = torch.ones_like(edge_feat) * edge_sample_mask
        edge_feat0 = edge_feat * (1 - edge_sample_mask) * edge_mask + edge_feat0 * edge_sample_mask
        
        # Ground truth data is x_1
        x_1 = xh
        
        # Flow matching interpolation
        x_t = (1 - t.unsqueeze(-1)) * x_0 + t.unsqueeze(-1) * x_1 + self.sigma * noise
        x_t = xh * protein_mask + x_t * ligand_mask

        # Compute flow field (velocity field) vt = x_0 - x_1 (only for ligand)
        vt = (x_1 - x_0) * ligand_mask
        
        # Neural network prediction of velocity field
        vt_pred, edge_feat_pred = self.dynamics.forward(
            t=t, xh=x_t, 
            edge_index=edge_index, edge_feat=edge_feat0,
            edge_attr=edge_attr, node_attr=node_attr,
            node_mask=node_mask, edge_mask=edge_mask,
            node_sample_mask=node_sample_mask,
            edge_sample_mask=edge_sample_mask,
        )
        vt_pred = vt_pred * node_sample_mask
        edge_feat_pred = edge_feat_pred * edge_sample_mask

        return self.dataset.compute_loss(
            v_t=vt, 
            v_t_pred=vt_pred, 
            edge_feat=edge_feat, 
            edge_feat_pred=edge_feat_pred, 
            node_sample_mask=node_sample_mask, 
            edge_sample_mask=edge_sample_mask
        )

    @torch.no_grad()
    def sample_chain(self, data, keep_frames=None, steps=None):
        x = data['positions']
        h = data['one_hot']
        edge_index = data['edge_index']
        edge_feat = data['edge_feat']
        node_attr = data['node_attr']
        edge_attr = data['edge_attr']

        node_mask = data['node_mask']
        node_sample_mask = data['node_sample_mask']
        edge_mask = data['edge_mask']
        edge_sample_mask = data['edge_sample_mask']

        # Handle center of mass removal for x
        center_of_mass_mask = (1 - node_sample_mask) * node_mask
        center_of_mass_mask = torch.where(center_of_mass_mask.sum(dim=1, keepdim=True) == 0, torch.ones_like(center_of_mass_mask), center_of_mass_mask)
        center_of_mass_mask *= node_mask

        # Remove center of mass
        x_masked = x * center_of_mass_mask
        N = center_of_mass_mask.sum(1, keepdims=True)
        mean = torch.sum(x_masked, dim=1, keepdim=True) / N
        mean = mean * node_mask
        x = x - mean

        ligand_mask = node_sample_mask
        protein_mask = (1 - node_sample_mask) * node_mask

        n_samples, n_nodes, node_nf = h.shape

        # Concatenation
        xh = torch.cat([x, h], dim=2)

        # Initialize from prior (noise) - keep protein unchanged during sampling
        z = torch.randn_like(xh) * ligand_mask
        z = xh * protein_mask + z * ligand_mask

        local_T = int(steps) if steps is not None else self.T
        if keep_frames is None:
            keep_frames = local_T
        else:
            assert keep_frames <= local_T
        chain = torch.zeros((keep_frames,) + z.size(), device=z.device)

        # Time schedule from 1 to 0 (reverse time ODE)
        dt = 1.0 / local_T
        dt_frame = max(1, local_T // keep_frames)

        for i in tqdm(range(local_T+1), desc="Flow matching sampling"):
            t = i / local_T
            t_tensor = torch.full((n_samples, 1), fill_value=t, device=z.device)

            # Predict velocity field
            v_pred, _ = self.dynamics.forward(
                xh=z,
                t=t_tensor,
                edge_index=edge_index, edge_feat=edge_feat,
                edge_attr=edge_attr, node_attr=node_attr,
                node_mask=node_mask, edge_mask=edge_mask,
                node_sample_mask=node_sample_mask,
                edge_sample_mask=edge_sample_mask,
            )
            v_pred = v_pred * ligand_mask

            # Reverse time Euler integration step - keep protein unchanged during sampling
            z = z + dt * v_pred
            z = xh * protein_mask + z * ligand_mask

            if i % dt_frame == 0:
                write_index = i // dt_frame
                if write_index < keep_frames:
                    chain[write_index] = z

        # Restore center of mass
        z[:,:,:3] = z[:,:,:3] + mean
        chain[:,:,:,:3] = chain[:,:,:,:3] + mean

        return z, chain

class FlowMatching2D(torch.nn.Module):
    """
    Flow Matching model for 2D features with GNN dynamics (no equivariance)
    Uses embedding layers to map discrete one-hot features to continuous space
    """
    def __init__(self, **kwargs):
        super().__init__()

        self.T = kwargs['flow_matching_steps']
        self.sigma = kwargs['flow_matching_sigma']
        self.dataset = kwargs['dataset_class']
        self.time_sampling_power = kwargs['time_sampling_power']
        
        # Get dataset dimensions
        node_nf = self.dataset.node_nf
        edge_nf = self.dataset.edge_nf
        hidden_dim = kwargs['hidden_nf']
        
        # Feature embedding networks (kept to match existing dataset interface)
        self.node_embedding = FeatureEmbedding(node_nf, hidden_dim)
        self.edge_embedding = FeatureEmbedding(edge_nf, hidden_dim)
        kwargs['in_node_nf'] = hidden_dim
        kwargs['in_edge_nf'] = hidden_dim
        kwargs['out_node_nf'] = hidden_dim
        kwargs['out_edge_nf'] = hidden_dim

        # Predictor for terminal distributions (node and edge class logits)
        self.terminal_node_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, node_nf)
        )
        self.terminal_edge_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, edge_nf)
        )

        # keep existing dynamics so we don't break other modes; not used in DeFoG path
        self.dynamics = Dynamics2D(**kwargs)

        # DeFoG sampling params (defaults aligned with DeFoG)
        self.sample_steps = kwargs.get('defog_sample_steps', 1000)
        self.defog_eta = kwargs.get('defog_eta', 0.0)
        self.defog_omega = kwargs.get('defog_omega', 0.0)
        self.time_distortion = kwargs.get('defog_time_distortion', 'identity')

    def forward(self, data):
        h = data['one_hot']
        edge_index = data['edge_index']
        edge_feat = data['edge_feat']
        node_attr = data['node_attr']
        edge_attr = data['edge_attr']

        node_mask = data['node_mask']
        edge_mask = data['edge_mask']
        node_sample_mask = data['node_sample_mask']
        edge_sample_mask = data['edge_sample_mask']

        bs, n_nodes, node_nf = h.shape
        _, n_edges, edge_nf = edge_feat.shape
        
        # DeFoG-style discrete training
        # 1) sample time t (dense near 1 by time_sampling_power)
        t = sample_time_with_dense_sampling(self.T, bs, h.device, self.time_sampling_power)  # (B,1)
        
        # 2) limit distributions (uniform nodes; edges no-bond as last index)
        limit_X = torch.ones(node_nf, device=h.device) / node_nf
        limit_E = torch.zeros(edge_nf, device=h.device)
        limit_E[-1] = 1.0

        # 3) ground-truth terminal labels X1, E1
        node_targets = torch.argmax(h, dim=-1)            # (B,N)
        edge_targets = torch.argmax(edge_feat, dim=-1)    # (B,E)
        X1_onehot = F.one_hot(node_targets, num_classes=node_nf).float()
        E1_onehot = F.one_hot(edge_targets, num_classes=edge_nf).float()

        # 4) build p(X_t|X_1), p(E_t|E_1) and sample noisy inputs
        # Fix broadcasting: t should be (bs, 1, 1) to match (bs, n_nodes, node_nf)
        t_expanded = t.unsqueeze(-1)  # (bs, 1, 1)
        Xt_prob = t_expanded * X1_onehot + (1 - t_expanded) * limit_X[None, None, :]

        # 5) build p(X_t|X_1), p(E_t|E_1) and sample noisy inputs
        Et_prob = t_expanded * E1_onehot + (1 - t_expanded) * limit_E[None, None, :]

        Xt_idx = Xt_prob.reshape(bs * n_nodes, node_nf).multinomial(1, replacement=True).reshape(bs, n_nodes)
        Et_idx = Et_prob.reshape(bs * n_edges, edge_nf).multinomial(1, replacement=True).reshape(bs, n_edges)

        Xt_onehot = F.one_hot(Xt_idx, num_classes=node_nf).float()
        Et_onehot = F.one_hot(Et_idx, num_classes=edge_nf).float()

        # 5) predict terminal distributions from noisy inputs using Dynamics2D as feature extractor
        h_emb_t = self.node_embedding(Xt_onehot)
        e_emb_t = self.edge_embedding(Et_onehot)
        dyn_h, dyn_e = self.dynamics.forward(
            t=t,
            h=h_emb_t,
            edge_index=edge_index,
            edge_feat=e_emb_t,
            edge_attr=edge_attr,
            node_attr=node_attr,
            node_mask=node_mask,
            edge_mask=edge_mask,
            node_sample_mask=node_sample_mask,
            edge_sample_mask=edge_sample_mask,
        )
        node_logits = self.terminal_node_head(dyn_h)
        edge_logits = self.terminal_edge_head(dyn_e)

        # 6) CE loss to true terminal labels, masked to ligand/learned edges
        # Fix node_sample_mask shape: it has shape (bs, n_nodes, 1) but we need (bs, n_nodes)
        node_sample_mask_flat = node_sample_mask.squeeze(-1)  # (bs, n_nodes)
        node_ce = F.cross_entropy(
            node_logits[node_sample_mask_flat.bool()], node_targets[node_sample_mask_flat.bool()]
        ) if node_sample_mask_flat.sum() > 0 else torch.tensor(0.0, device=h.device)

        # Fix edge masks: they have shape (bs, n_edges, 1) but we need (bs, n_edges)
        edge_sample_mask_flat = edge_sample_mask.squeeze(-1)  # (bs, n_edges)
        edge_mask_flat = edge_mask.squeeze(-1)  # (bs, n_edges)
        edge_mask_bool = (edge_sample_mask_flat * edge_mask_flat).bool()
        edge_ce = F.cross_entropy(
            edge_logits[edge_mask_bool], edge_targets[edge_mask_bool]
        ) if edge_mask_bool.sum() > 0 else torch.tensor(0.0, device=h.device)

        return node_ce + edge_ce

    @torch.no_grad()
    def sample_chain(self, data, keep_frames=None, steps=None):
        h = data['one_hot']
        edge_index = data['edge_index']
        edge_feat = data['edge_feat']
        node_attr = data['node_attr']
        edge_attr = data['edge_attr']

        node_mask = data['node_mask']
        node_sample_mask = data['node_sample_mask']
        edge_mask = data['edge_mask']
        edge_sample_mask = data['edge_sample_mask']

        ligand_mask = node_sample_mask
        protein_mask = (1 - node_sample_mask) * node_mask

        n_samples, n_nodes, node_nf = h.shape

        # DeFoG-style discrete sampling loop
        bs = h.shape[0]
        n = h.shape[1]
        dx = h.shape[2]
        de = edge_feat.shape[2]

        # limit distributions
        limit_X = torch.ones(dx, device=h.device) / dx
        limit_E = torch.zeros(de, device=h.device)
        limit_E[-1] = 1.0

        # init from limit
        X = limit_X[None, None, :].expand(bs, n, -1).clone()
        E = limit_E[None, None, None, :].expand(bs, n, n, -1).clone()

        designer = _RateMatrixDesigner(self.defog_eta, self.defog_omega, limit_X, limit_E)

        local_T = int(steps) if steps is not None else self.sample_steps
        if keep_frames is None:
            keep_frames = local_T
        else:
            assert keep_frames <= local_T
        chain = torch.zeros((keep_frames, bs, n, dx + 0), device=h.device)
        chain_e = torch.zeros((keep_frames, bs, n, n, de), device=h.device)
        dt_frame = max(1, local_T // keep_frames)

        for i in tqdm(range(local_T)):
            t = torch.full((bs, 1), float(i) / local_T, device=h.device)
            s = torch.full((bs, 1), float(i + 1) / local_T, device=h.device)
            # recompute terminal distributions from current state using Dynamics2D
            cur_X_emb = self.node_embedding(X)
            # Convert dense edge matrix E (bs, n, n, de) to sparse edge features (bs, n_edges, de)
            # based on edge_index
            # edge_index has shape (bs, n_edges, 2) or (2, n_edges)
            if edge_index.dim() == 3:  # (bs, n_edges, 2)
                n_edges = edge_index.shape[1]
                cur_E_sparse = torch.zeros(bs, n_edges, de, device=h.device)
                for b in range(bs):
                    for e in range(n_edges):
                        u, v = edge_index[b, e, 0], edge_index[b, e, 1]
                        cur_E_sparse[b, e] = E[b, u, v]
            else:  # (2, n_edges)
                n_edges = edge_index.shape[1]
                cur_E_sparse = torch.zeros(bs, n_edges, de, device=h.device)
                for b in range(bs):
                    for e in range(n_edges):
                        u, v = edge_index[0, e], edge_index[1, e]
                        cur_E_sparse[b, e] = E[b, u, v]
            cur_E_emb = self.edge_embedding(cur_E_sparse)
            dyn_h, dyn_e = self.dynamics.forward(
                t=t,
                h=cur_X_emb,
                edge_index=edge_index,
                edge_feat=cur_E_emb,
                edge_attr=edge_attr,
                node_attr=node_attr,
                node_mask=node_mask,
                edge_mask=edge_mask,
                node_sample_mask=node_sample_mask,
                edge_sample_mask=edge_sample_mask,
            )
            node_logits = self.terminal_node_head(dyn_h)
            edge_logits = self.terminal_edge_head(dyn_e)
            X1_prob = F.softmax(node_logits, dim=-1)
            # map edge logits back to (B,N,N,DE) if needed
            E1_prob_flat = F.softmax(edge_logits, dim=-1)
            # assume dataset stores edge_feat as flattened list aligned with edge_index; we need dense N x N
            # Build dense probs tensor initialized to limit_E; fill entries present in edge_index
            E1_prob = limit_E[None, None, None, :].expand(bs, n, n, de).clone()
            # edge_index shape expected (B, E, 2) or (E,2); handle common case (E,2)
            ei = edge_index
            if ei.dim() == 2 and ei.size(0) == 2:
                u = ei[0]
                v = ei[1]
                # broadcast batch over same topology
                E1_prob[:, u, v, :] = E1_prob_flat
                E1_prob[:, v, u, :] = E1_prob_flat
            elif ei.dim() == 3 and ei.size(-1) == 2:
                # per-batch edge index
                for b in range(bs):
                    u = ei[b, :, 0]
                    v = ei[b, :, 1]
                    E1_prob[b, u, v, :] = E1_prob_flat[b]
                    E1_prob[b, v, u, :] = E1_prob_flat[b]
            else:
                # fallback: treat edge logits as dense already (B,N,N,DE)
                E1_prob = E1_prob_flat.view(bs, n, n, de)

            R_X, R_E = designer.compute(t, node_mask, (X, E), (X1_prob, E1_prob))
            dt = (s - t)[0]
            step_probs_X = (R_X * dt).clone()
            step_probs_E = (R_E * dt).clone()
            step_probs_X.scatter_(-1, X.argmax(-1)[:, :, None], 0.0)
            step_probs_E.scatter_(-1, E.argmax(-1)[:, :, :, None], 0.0)
            step_probs_X.scatter_(
                -1, X.argmax(-1)[:, :, None], (1.0 - step_probs_X.sum(dim=-1, keepdim=True)).clamp(min=0.0)
            )
            step_probs_E.scatter_(
                -1, E.argmax(-1)[:, :, :, None], (1.0 - step_probs_E.sum(dim=-1, keepdim=True)).clamp(min=0.0)
            )
            if s[0].item() >= 1.0 - 1e-12:
                step_probs_X = X1_prob
                step_probs_E = E1_prob
            X_idx, E_idx = _sample_discrete_features(step_probs_X, step_probs_E, node_mask)
            X = F.one_hot(X_idx, num_classes=dx).float()
            E = F.one_hot(E_idx, num_classes=de).float()
            E = (E + E.transpose(1, 2)) / 2

            if i % dt_frame == 0:
                write_index = i // dt_frame
                if write_index < keep_frames:
                    chain[write_index] = torch.cat([X], dim=-1)
                    chain_e[write_index] = E

        # outputs compatible with caller: node logits-like tensor and edge logits-like tensor
        z = torch.cat([X], dim=-1)
        z_edge = E
        return z, chain, z_edge, chain_e

