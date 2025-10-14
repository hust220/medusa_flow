import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from tqdm import tqdm

from src import utils
from src.egnn import EGNN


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

class CFM3D(torch.nn.Module):
    """
    CFM3D (Continuous Flow Matching 3D) for protein-ligand generation
    Based on the flow matching approach from yueldock, adapted for MedusaFlow
    """
    def __init__(self, **kwargs):
        super().__init__()

        self.T = kwargs['flow_matching_steps']
        self.sigma = kwargs['flow_matching_sigma']
        self.dataset = kwargs['dataset_class']
        self.time_sampling_power = kwargs['time_sampling_power']

        self.egnn = EGNN(**kwargs)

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
        # EGNN expects separate h and x inputs, not concatenated xh
        h_t = x_t[:, :, 3:]  # Features (everything after position)
        x_t_pos = x_t[:, :, :3]  # Positions (first 3 dimensions)
        
        h_pred, x_pred, edge_feat_pred = self.egnn.forward(
            h=h_t, x=x_t_pos,
            edge_index=edge_index, edge_feat=edge_feat0,
            edge_attr=edge_attr, node_attr=node_attr,
            node_mask=node_mask, edge_mask=edge_mask,
            node_sample_mask=node_sample_mask,
            edge_sample_mask=edge_sample_mask,
        )
        
        # Combine position and feature predictions
        vt_pred = torch.cat([x_pred, h_pred], dim=2)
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
            # EGNN expects separate h and x inputs, not concatenated xh
            h_z = z[:, :, 3:]  # Features (everything after position)
            x_z_pos = z[:, :, :3]  # Positions (first 3 dimensions)
            
            h_pred, x_pred, _ = self.egnn.forward(
                h=h_z, x=x_z_pos,
                edge_index=edge_index, edge_feat=edge_feat,
                edge_attr=edge_attr, node_attr=node_attr,
                node_mask=node_mask, edge_mask=edge_mask,
                node_sample_mask=node_sample_mask,
                edge_sample_mask=edge_sample_mask,
            )
            
            # Combine position and feature predictions
            v_pred = torch.cat([x_pred, h_pred], dim=2)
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
