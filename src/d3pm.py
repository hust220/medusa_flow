import torch
import torch.nn.functional as F
from .base_dist_model import BaseDistModel, normalize_batch_tensors


class HMMTransitionMatrices:
    """Handles transition matrices for discrete HMM-based generative models"""
    
    def __init__(self, num_classes, timesteps, forward_type='uniform'):
        """
        Initialize HMM transition matrices.
        
        Args:
            num_classes: Number of discrete classes
            timesteps: Number of timesteps
            forward_type: Type of forward process ('uniform' or other)
        """
        self.num_classes = num_classes
        self.timesteps = timesteps
        self.forward_type = forward_type
        self.eps = 1e-6
        
        # Create cosine noise schedule for beta values
        steps = torch.arange(timesteps + 1, dtype=torch.float64) / timesteps
        alpha_bar = torch.cos((steps + 0.008) / 1.008 * torch.pi / 2)
        self.beta_t = torch.minimum(
            1 - alpha_bar[1:] / alpha_bar[:-1], torch.ones_like(alpha_bar[1:]) * 0.999
        )
        
        # Precompute transition matrices
        self._compute_transition_matrices()
    
    def _compute_transition_matrices(self):
        """Compute and store transition matrices"""
        # One-step transition matrices
        onestep = []
        for beta in self.beta_t:
            if self.forward_type == "uniform":
                mat = torch.ones(self.num_classes, self.num_classes) * beta / self.num_classes
                mat.diagonal().fill_(1 - (self.num_classes - 1) * beta / self.num_classes)
                onestep.append(mat)
            else:
                raise NotImplementedError(f"Forward type {self.forward_type} not implemented")
        
        # Stack one-step matrices
        one_step = torch.stack(onestep, dim=0)
        one_step_T = one_step.transpose(1, 2)
        
        # Compute cumulative matrices
        q_mat_t = onestep[0]
        cum = [q_mat_t]
        for idx in range(1, self.timesteps):
            q_mat_t = q_mat_t @ onestep[idx]
            cum.append(q_mat_t)
        cum = torch.stack(cum, dim=0)
        
        # Store as buffers
        self.q_one_step_transposed = one_step_T
        self.q_mats = cum
    
    def _at(self, a, t, x):
        """
        Helper function to index into transition matrices.
        
        Args:
            a: Transition matrix tensor of shape [T, num_classes, num_classes]
            t: Timestep tensor of shape [batch_size]
            x: Current state tensor of shape [batch_size, ...]
        
        Returns:
            Selected transition probabilities of shape [batch_size, ..., num_classes]
        """
        bs = t.shape[0]
        t = t.reshape((bs, *[1] * (x.dim() - 1)))
        return a[t - 1, x, :]
    
    def q_posterior_logits(self, x_0, xt, t):
        """
        Compute posterior logits p(x_{t-1} | x_t, x_0) using HMM framework.
        
        Args:
            x_0: Clean data x_0
            xt: Noisy data x_t
            t: Timestep tensor
            q_one_step_transposed: Transposed one-step transition matrices
            q_mats: Cumulative transition matrices
        
        Returns:
            Posterior logits
        """
        if x_0.dtype == torch.int64 or x_0.dtype == torch.int32:
            x_0_logits = torch.log(
                torch.nn.functional.one_hot(x_0, self.num_classes) + self.eps
            )
        else:
            x_0_logits = x_0.clone()
        
        softmaxed = torch.softmax(x_0_logits, dim=-1)
        fact1 = self._at(self.q_one_step_transposed, t, xt)
        t_is_1 = (t == 1).float().reshape((t.shape[0], *[1] * (xt.dim())))
        
        # Handle edge case for t=1
        if t.max() > 1:
            qmats2 = self.q_mats[t - 2].to(dtype=softmaxed.dtype)
            fact2 = torch.einsum("b...c,bcd->b...d", softmaxed, qmats2)
            out = torch.log(fact1 + self.eps) + torch.log(fact2 + self.eps)
        else:
            out = torch.log(fact1 + self.eps)
        
        return torch.where(t_is_1.bool(), x_0_logits, out)
    
    def q_sample(self, x_0, t, noise):
        """
        Sample from q(x_t | x_0) using HMM transition matrices.
        
        Args:
            x_0: Clean data
            t: Timestep tensor
            noise: Random noise for Gumbel sampling
        
        Returns:
            Sampled noisy data x_t
        """
        logits = torch.log(self._at(self.q_mats, t, x_0) + self.eps)
        noise = torch.clip(noise, self.eps, 1.0)
        gumbel_noise = -torch.log(-torch.log(noise))
        return torch.argmax(logits + gumbel_noise, dim=-1)


def compute_vb_masked_loss(dist1, dist2, mask, eps=1e-6):
    """
    Compute masked variational bound loss (KL divergence between two distributions).
    
    Args:
        dist1: Logits of first distribution (target)
        dist2: Logits of second distribution (prediction)
        mask: Mask indicating valid elements
        eps: Small constant for numerical stability
    
    Returns:
        Average KL divergence loss over valid elements only
    """
    dist1 = dist1.flatten(start_dim=0, end_dim=-2)
    dist2 = dist2.flatten(start_dim=0, end_dim=-2)
    
    # Compute KL divergence: D_KL(dist1 || dist2)
    out = torch.softmax(dist1 + eps, dim=-1) * (
        torch.log_softmax(dist1 + eps, dim=-1)
        - torch.log_softmax(dist2 + eps, dim=-1)
    )
    
    # Apply mask and compute mean only over valid elements
    kl_per_element = out.sum(dim=-1)
    masked_kl = kl_per_element * mask
    valid_count = mask.sum()
    
    if valid_count > 0:
        return masked_kl.sum() / valid_count
    else:
        return torch.tensor(0.0, device=dist1.device)


def compute_ce_masked_loss(logits, targets, mask):
    """
    Compute masked cross-entropy loss.
    
    Args:
        logits: Predicted logits (B*N, num_classes)
        targets: Target class indices (B*N,)
        mask: Mask indicating valid elements (B*N,)
    
    Returns:
        Average cross-entropy loss over valid elements only
    """
    # Compute cross-entropy loss
    ce_per_element = torch.nn.functional.cross_entropy(logits, targets, reduction='none')
    
    # Apply mask and compute mean only over valid elements
    masked_ce = ce_per_element * mask
    valid_count = mask.sum()
    
    if valid_count > 0:
        return masked_ce.sum() / valid_count
    else:
        return torch.tensor(0.0, device=logits.device)

class D3PM(BaseDistModel):
    """D3PM (Discrete Denoising Diffusion Probabilistic Model) for molecular generation"""
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        
        # D3PM specific parameters
        self.n_T = self.T
        self.hybrid_loss_coeff = kwargs.get('hybrid_loss_coeff', 0.0)
        self.forward_type = kwargs.get('forward_type', 'uniform')
        
        # Initialize HMM transition matrices using shared utility
        if self.generate_edges:
            self.edge_hmm = HMMTransitionMatrices(
                num_classes=self.num_edge_classes,
                timesteps=self.T,
                forward_type=self.forward_type
            )
        
        if self.generate_nodes:
            self.node_hmm = HMMTransitionMatrices(
                num_classes=self.num_node_classes,
                timesteps=self.T,
                forward_type=self.forward_type
            )

    def forward(self, data, training=None):
        """Forward pass for training with diffusion loss"""
        node_feat, edge_feat, node_mask, edge_mask, fixed_node_mask, fixed_edge_mask = normalize_batch_tensors(
            data['h'], data['edge_feat'], data['node_mask'], data['edge_mask'], data['fixed_node_mask'], data['fixed_edge_mask']
        )

        b = node_mask.shape[0]
        losses = {}
        total_loss = 0.0
        
        cond_base = {
            'node_attr': data['node_attr'],
            'edge_index': data['edge_index'],
            'edge_attr': data['edge_attr'],
            'node_mask': node_mask,
            'edge_mask': edge_mask,
            'fixed_node_mask': fixed_node_mask,
            'fixed_edge_mask': fixed_edge_mask,
        }
        
        # Use a single timestep for joint prediction
        device = data['h'].device
        t = torch.randint(1, self.n_T, (b,), device=device)
        
        # Prepare noisy edge classes for inputs
        x0_e = edge_feat.squeeze(-1).long()
        if self.generate_edges:
            xt_e = self.edge_hmm.q_sample(
                x0_e, t, torch.rand((*x0_e.shape, self.num_edge_classes), device=device)
            )
            xt_e = torch.where(fixed_edge_mask.squeeze(-1).bool(), x0_e, xt_e)
        else:
            xt_e = x0_e
        
        # Prepare noisy node classes
        x0_n = node_feat.squeeze(-1).long()
        if self.generate_nodes:
            xt_n = self.node_hmm.q_sample(
                x0_n, t,
                torch.rand((*x0_n.shape, self.num_node_classes), device=device)
            )
            xt_n = torch.where(fixed_node_mask.squeeze(-1).bool(), x0_n, xt_n)
        else:
            xt_n = x0_n
        
        # Run GNN to get logits
        n_logits, e_logits = self.model_predict(xt_n, xt_e, t, cond_base)
        
        # Edge losses
        if self.generate_edges:
            true_post_e = self.edge_hmm.q_posterior_logits(x0_e, xt_e, t)
            pred_post_e = self.edge_hmm.q_posterior_logits(e_logits, xt_e, t)
            edge_mask_flat = edge_mask.flatten()
            vb_e = compute_vb_masked_loss(true_post_e, pred_post_e, edge_mask_flat)
            ce_e = compute_ce_masked_loss(
                e_logits.flatten(start_dim=0, end_dim=-2),
                x0_e.flatten(start_dim=0, end_dim=-1),
                edge_mask_flat,
            )
            losses['vb_loss_edge'] = vb_e
            losses['ce_loss_edge'] = ce_e
            total_loss = total_loss + (self.hybrid_loss_coeff * vb_e + ce_e)

        # Node losses
        if self.generate_nodes:
            true_post_n = self.node_hmm.q_posterior_logits(x0_n, xt_n, t)
            pred_post_n = self.node_hmm.q_posterior_logits(n_logits, xt_n, t)
            node_mask_flat = node_mask.flatten()
            vb_n = compute_vb_masked_loss(true_post_n, pred_post_n, node_mask_flat)
            ce_n = compute_ce_masked_loss(
                n_logits.flatten(start_dim=0, end_dim=-2),
                x0_n.flatten(start_dim=0, end_dim=-1),
                node_mask_flat,
            )
            losses['vb_loss_node'] = vb_n
            losses['ce_loss_node'] = ce_n
            total_loss = total_loss + (self.hybrid_loss_coeff * vb_n + ce_n)
        
        losses['loss'] = total_loss if isinstance(total_loss, torch.Tensor) else torch.tensor(total_loss, device=device)
        return losses

    @torch.no_grad()
    def sample_chain(self, data, keep_frames=None):
        """Sample using diffusion reverse process"""
        if keep_frames is None:
            keep_frames = self.n_T
        else:
            assert keep_frames <= self.n_T
        
        node_feat, edge_feat, node_mask, edge_mask, fixed_node_mask, fixed_edge_mask = normalize_batch_tensors(
            data['h'], data['edge_feat'], data['node_mask'], data['edge_mask'],
            data.get('fixed_node_mask'), data.get('fixed_edge_mask')
        )
        b = node_feat.size(0)
        n_nodes = node_feat.size(1)
        n_edges = edge_feat.size(1)
        device = edge_feat.device
        
        cond = {
            'edge_index': data['edge_index'],
            'edge_attr': data['edge_attr'],
            'node_mask': node_mask,
            'edge_mask': edge_mask,
            'fixed_node_mask': fixed_node_mask,
            'fixed_edge_mask': fixed_edge_mask,
            'node_attr': data['node_attr'],
        }
        
        # Initialize with pure noise
        if self.generate_edges:
            xt_e = torch.randint(0, self.num_edge_classes, (b, n_edges), device=device)
        else:
            xt_e = edge_feat.squeeze(-1).long()

        if self.generate_nodes:
            xt_n = torch.randint(0, self.num_node_classes, (b, n_nodes), device=device)
        else:
            xt_n = node_feat.squeeze(-1).long()
        
        edge_chain = torch.zeros((keep_frames, b, n_edges), device=device, dtype=xt_e.dtype)
        node_chain = torch.zeros((keep_frames, b, n_nodes), device=device, dtype=xt_n.dtype)
        
        # Reverse diffusion
        for i, t in enumerate(reversed(range(1, self.n_T))):
            t_tensor = torch.full((b,), fill_value=t, device=device, dtype=torch.long)
            n_logits, e_logits = self.model_predict(xt_n, xt_e, t_tensor, cond)
            
            if self.generate_edges:
                post_e = self.edge_hmm.q_posterior_logits(e_logits, xt_e, t_tensor)
            if self.generate_nodes:
                post_n = self.node_hmm.q_posterior_logits(n_logits, xt_n, t_tensor)
            
            # Gumbel sampling
            if self.generate_edges:
                noise_e = torch.rand((b, n_edges, post_e.shape[-1]), device=device).clamp_(self.eps, 1.0)
                g_e = -torch.log(-torch.log(noise_e))
                xt_e = torch.argmax(post_e + g_e, dim=-1)
            if self.generate_nodes:
                noise_n = torch.rand((b, n_nodes, post_n.shape[-1]), device=device).clamp_(self.eps, 1.0)
                g_n = -torch.log(-torch.log(noise_n))
                xt_n = torch.argmax(post_n + g_n, dim=-1)
            
            # Respect fixed masks
            if self.generate_edges:
                xt_e = torch.where(fixed_edge_mask.squeeze(-1).bool(), edge_feat.squeeze(-1).long(), xt_e)
            if self.generate_nodes:
                xt_n = torch.where(fixed_node_mask.squeeze(-1).bool(), node_feat.squeeze(-1).long(), xt_n)
            
            # Store
            write_index = (i * keep_frames) // self.n_T
            if write_index < keep_frames:
                if self.generate_edges:
                    edge_chain[write_index] = xt_e
                else:
                    edge_chain[write_index] = edge_feat.squeeze(-1).long()
                
                if self.generate_nodes:
                    node_chain[write_index] = xt_n
                else:
                    node_chain[write_index] = node_feat.squeeze(-1).long()
        
        # Final step t=1 -> x0
        t_1 = torch.ones((b,), device=device, dtype=torch.long)
        n_logits, e_logits = self.model_predict(xt_n, xt_e, t_1, cond)
        if self.generate_edges:
            post_e = self.edge_hmm.q_posterior_logits(e_logits, xt_e, t_1)
        if self.generate_nodes:
            post_n = self.node_hmm.q_posterior_logits(n_logits, xt_n, t_1)
        
        if self.generate_edges:
            noise_e = torch.rand((b, n_edges, post_e.shape[-1]), device=device).clamp_(self.eps, 1.0)
        if self.generate_nodes:
            noise_n = torch.rand((b, n_nodes, post_n.shape[-1]), device=device).clamp_(self.eps, 1.0)
        
        if self.generate_edges:
            xt_e = torch.argmax(post_e + (-torch.log(-torch.log(noise_e))), dim=-1)
        if self.generate_nodes:
            xt_n = torch.argmax(post_n + (-torch.log(-torch.log(noise_n))), dim=-1)
        
        if self.generate_edges:
            xt_e = torch.where(fixed_edge_mask.squeeze(-1).bool(), edge_feat.squeeze(-1).long(), xt_e)
        if self.generate_nodes:
            xt_n = torch.where(fixed_node_mask.squeeze(-1).bool(), node_feat.squeeze(-1).long(), xt_n)
            
        edge_final = xt_e if self.generate_edges else edge_feat.squeeze(-1).long()
        node_final = xt_n if self.generate_nodes else node_feat.squeeze(-1).long()
        
        edge_chain = edge_chain.unsqueeze(-1)
        node_chain = node_chain.unsqueeze(-1)
        return {
            'edge_final': edge_final,
            'node_final': node_final,
            'edge_chain': edge_chain,
            'node_chain': node_chain,
        }

