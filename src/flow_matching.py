import torch
import torch.nn.functional as F
import numpy as np
import math
from tqdm import tqdm

from src import utils
from src.egnn1 import Dynamics
from typing import Union

class FlowMatching(torch.nn.Module):
    """
    Flow Matching model for protein-ligand generation
    Based on the flow matching approach from yueldock, adapted for MedusaFlow
    """
    def __init__(self, dataset=None, **kwargs):
        super().__init__()

        self.T = kwargs['flow_matching_steps']
        self.sigma = kwargs['flow_matching_sigma']
        self.dataset = dataset
        self.time_sampling_power = kwargs['time_sampling_power']

        self.dynamics = Dynamics(**kwargs)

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

        # Sample random time t ~ U[0, 1] for flow matching with more dense sampling near t=1
        batch_size = x.size(0)
        t = self.sample_time_with_dense_sampling(batch_size, x.device)

        # Flow matching interpolation: x_t = (1-t) * x_0 + t * x_1 + sigma * noise
        # where x_0 is noise and x_1 is data
        
        # Sample noise for ligand only (during training)
        noise = self.sample_combined_position_feature_noise(
            n_samples=batch_size, 
            n_nodes=n_nodes, 
            mask=node_sample_mask,
            nf=node_nf
        )
        
        protein_mask = ~node_sample_mask & node_mask
        ligand_mask = node_sample_mask

        # Sample from prior (noise) for x_0 - only for ligand
        x_0 = xh * protein_mask + torch.randn_like(xh) * ligand_mask
        
        # Ground truth data is x_1
        x_1 = xh
        
        # Flow matching interpolation
        x_t = (1 - t.unsqueeze(-1)) * x_0 + t.unsqueeze(-1) * x_1 + self.sigma * noise
        x_t = xh * protein_mask + x_t * ligand_mask

        # Compute flow field (velocity field) v_t = x_0 - x_1 (only for ligand)
        v_t = (x_1 - x_0) * ligand_mask
        
        # Neural network prediction of velocity field
        v_t_pred, edge_feat_pred = self.dynamics.forward(
            t=t, xh=x_t, 
            edge_index=edge_index, edge_feat=edge_feat,
            edge_attr=edge_attr, node_attr=node_attr,
            node_mask=node_mask, edge_mask=edge_mask,
            node_sample_mask=node_sample_mask,
            edge_sample_mask=edge_sample_mask,
        )
        v_t_pred = v_t_pred * node_sample_mask
        edge_feat_pred = edge_feat_pred * edge_sample_mask

        loss_node = self.dataset.compute_node_loss(v_t, v_t_pred, node_sample_mask)
        loss_edge = self.dataset.compute_edge_loss(edge_feat, edge_feat_pred, edge_sample_mask)

        return loss_node + loss_edge

    @torch.no_grad()
    def sample_chain(self, data, keep_frames=None):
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

        ligand_mask = node_sample_mask
        protein_mask = ~node_sample_mask & node_mask

        n_samples, n_nodes, node_nf = h.shape

        # Concatenation
        xh = torch.cat([x, h], dim=2)

        # Initialize from prior (noise) - keep protein unchanged during sampling
        z = torch.randn_like(xh) * ligand_mask
        z = xh * protein_mask + z * ligand_mask

        if keep_frames is None:
            keep_frames = self.T
        else:
            assert keep_frames <= self.T
        chain = torch.zeros((keep_frames,) + z.size(), device=z.device)

        # Time schedule from 1 to 0 (reverse time ODE)
        dt = 1.0 / self.T
        dt_frame = self.T // keep_frames

        for i in tqdm(range(self.T+1), desc="Flow matching sampling"):
            t = i / self.T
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

        return z, chain

    def sample_combined_position_feature_noise(self, n_samples, n_nodes, mask, nf):
        z_x = utils.sample_gaussian_with_mask(
            size=(n_samples, n_nodes, 3),
            device=mask.device,
            node_mask=mask
        )
        z_h = utils.sample_gaussian_with_mask(
            size=(n_samples, n_nodes, nf),
            device=mask.device,
            node_mask=mask
        )
        z = torch.cat([z_x, z_h], dim=2)
        return z

    def sample_time_with_dense_sampling(self, batch_size, device):
        """
        Sample discrete time steps with higher probability near t=1
        Time is discretized into N steps: 0, 1, 2, ..., N
        Then divided by N to get: 0/N, 1/N, ..., N/N
        """
        # Check if time_sampling_power exists (for backward compatibility)
        if not hasattr(self, 'time_sampling_power'):
            # Use uniform sampling for old models
            time_steps = torch.randint(0, self.T + 1, (batch_size, 1), device=device)
        else:
            # Create probability weights that favor higher time steps (near t=1)
            # Higher weights for steps closer to N (which gives t closer to 1)
            step_weights = torch.arange(self.T + 1, dtype=torch.float32, device=device) ** self.time_sampling_power
            step_weights = step_weights / step_weights.sum()  # Normalize to probabilities
            
            # Sample discrete time steps according to the weights
            time_steps = torch.multinomial(step_weights, batch_size, replacement=True)
            time_steps = time_steps.float().unsqueeze(1)  # Shape: (batch_size, 1)
        
        # Convert to continuous time by dividing by N
        t = time_steps / self.T
        return t

