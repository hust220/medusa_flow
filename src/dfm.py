import torch
import torch.nn.functional as F
from .base_dist_model import BaseDistModel, normalize_batch_tensors


class DFM(BaseDistModel):
    """DFM (Discrete Flow Matching) for molecular generation using masking strategy"""
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        
        self.learning_rate = kwargs.get('learning_rate', 1e-2)
        self.scheduler_type = kwargs.get('scheduler_type', 'square')
        
        # Initialize scheduler (probability path)
        scheduler = torch.linspace(
            1 / self.T, 1, steps=self.T, dtype=torch.float32
        )
        
        if self.scheduler_type == 'linear':
            pass
        elif self.scheduler_type == 'square':
            # Put more weight on higher (more noisy) timesteps
            # 0 -> 0 (no noise), 0.5 -> 0.75 (50% -> 75% noise), 1 -> 1 (all noise)
            scheduler = 1 - torch.square(1 - scheduler)
        else:
            raise ValueError(f"Invalid scheduler type: {self.scheduler_type}")
        
        self.register_buffer('scheduler', scheduler, persistent=True)

    def forward_noising(self, x_n, x_e, t, should_noise_n=None, should_noise_e=None):
        """
        Mask nodes and edges depending on time step t.
        
        Args:
            x_n: node features (B, N) - integer class indices
            x_e: edge features (B, E) - integer class indices  
            t: timesteps (B,) - integer timestep indices
            should_noise_n: optional mask for which nodes to noise (B, N)
            should_noise_e: optional mask for which edges to noise (B, E)
        
        Returns:
            noised_x_n: masked node features (B, N)
            noised_x_e: masked edge features (B, E)
        """
        device = x_n.device
        
        # Get masking probability from scheduler
        mask_prob = self.scheduler[t]  # (B,)
        
        # Expand to match data dimensions
        mask_prob_n = mask_prob.unsqueeze(-1).expand(-1, x_n.shape[1])  # (B, N)
        mask_prob_e = mask_prob.unsqueeze(-1).expand(-1, x_e.shape[1])  # (B, E)
        
        # Sample which positions to mask using Bernoulli
        generator = torch.Generator(device=device).manual_seed(42)
        will_mask_n = torch.bernoulli(mask_prob_n, generator=generator).to(dtype=torch.bool)
        
        generator = torch.Generator(device=device).manual_seed(43)
        will_mask_e = torch.bernoulli(mask_prob_e, generator=generator).to(dtype=torch.bool)
        
        # Apply should_noise constraints
        if should_noise_n is not None:
            will_mask_n &= should_noise_n.squeeze(-1).bool()
        if should_noise_e is not None:
            will_mask_e &= should_noise_e.squeeze(-1).bool()
        
        # Use last class as mask token
        mask_token_n = self.num_node_classes - 1
        mask_token_e = self.num_edge_classes - 1
        
        # Apply masking
        noised_x_n = x_n.clone()
        noised_x_e = x_e.clone()
        noised_x_n[will_mask_n] = mask_token_n
        noised_x_e[will_mask_e] = mask_token_e
        
        return noised_x_n, noised_x_e

    def forward(self, data, training=None):
        """Training forward pass with flow matching loss"""
        node_feat, edge_feat, node_mask, edge_mask, fixed_node_mask, fixed_edge_mask = normalize_batch_tensors(
            data['h'], data['edge_feat'], data['node_mask'], data['edge_mask'], 
            data['fixed_node_mask'], data['fixed_edge_mask']
        )

        b = node_mask.shape[0]
        device = node_feat.device
        losses = {}
        total_loss = 0.0
        
        # Sample random timesteps
        t = torch.randint(0, self.T, (b,), device=device)
        
        # Get clean data
        x0_n = node_feat.squeeze(-1).long()
        x0_e = edge_feat.squeeze(-1).long()
        
        # Determine which positions should be noised (not fixed)
        should_noise_n = ~fixed_node_mask.bool() if fixed_node_mask is not None else None
        should_noise_e = ~fixed_edge_mask.bool() if fixed_edge_mask is not None else None
        
        # Forward noising: mask tokens based on timestep
        xt_n, xt_e = self.forward_noising(x0_n, x0_e, t, should_noise_n, should_noise_e)
        
        # Model prediction
        cond = {
            'node_attr': data['node_attr'],
            'edge_index': data['edge_index'],
            'edge_attr': data['edge_attr'],
            'node_mask': node_mask,
            'edge_mask': edge_mask,
            'fixed_node_mask': fixed_node_mask,
            'fixed_edge_mask': fixed_edge_mask,
        }
        
        n_logits, e_logits = self.model_predict(xt_n, xt_e, t, cond)
        
        # Compute loss only on masked tokens
        mask_token_n = self.num_node_classes - 1
        mask_token_e = self.num_edge_classes - 1
        
        if self.generate_nodes:
            # Create target for nodes (only masked positions)
            target_n = x0_n.clone()
            target_n[xt_n != mask_token_n] = -100  # Ignore non-masked positions
            
            loss_n = F.cross_entropy(
                n_logits.transpose(-1, -2),  # (B, num_classes, N)
                target_n,
                reduction='mean'
            )
            losses['loss_node'] = loss_n
            total_loss = total_loss + loss_n
        
        if self.generate_edges:
            # Create target for edges (only masked positions)
            target_e = x0_e.clone()
            target_e[xt_e != mask_token_e] = -100  # Ignore non-masked positions
            
            loss_e = F.cross_entropy(
                e_logits.transpose(-1, -2),  # (B, num_classes, E)
                target_e,
                reduction='mean'
            )
            losses['loss_edge'] = loss_e
            total_loss = total_loss + loss_e
        
        losses['loss'] = total_loss if isinstance(total_loss, torch.Tensor) else torch.tensor(total_loss, device=device)
        return losses

    def _get_timestep_step_sizes(self, timesteps):
        """Calculate timestep step sizes"""
        return -torch.diff(
            timesteps,
            append=torch.zeros([1], device=timesteps.device, dtype=timesteps.dtype),
        )

    def _get_sampling_timesteps(self, num_sampling_steps):
        """Get sampling timesteps"""
        device = self.scheduler.device
        return torch.linspace(
            self.T - 1,
            self.T // num_sampling_steps,
            num_sampling_steps,
            device=device,
            dtype=torch.long,
        )

    @torch.no_grad()
    def sample_chain(self, data, keep_frames=None, num_sampling_steps=None, 
                     stochasticity=0.0, temperature=1.0, cfg_scale=1.0):
        """
        Sample using flow matching reverse process with optional advanced features
        
        Args:
            data: input data dict
            keep_frames: number of frames to keep in chain (None = all steps)
            num_sampling_steps: number of denoising steps (None = use T)
            stochasticity: remask probability (0=deterministic, >0=more stochastic)
            temperature: sampling temperature (1.0=default)
            cfg_scale: classifier-free guidance scale (1.0=no guidance)
        
        Returns:
            dict with 'node_final', 'edge_final', 'node_chain', 'edge_chain'
        """
        if num_sampling_steps is None:
            num_sampling_steps = self.T
        if keep_frames is None:
            keep_frames = num_sampling_steps
        
        node_feat, edge_feat, node_mask, edge_mask, fixed_node_mask, fixed_edge_mask = normalize_batch_tensors(
            data['h'], data['edge_feat'], data['node_mask'], data['edge_mask'],
            data.get('fixed_node_mask'), data.get('fixed_edge_mask')
        )
        
        b = node_feat.size(0)
        n_nodes = node_feat.size(1)
        n_edges = edge_feat.size(1)
        device = node_feat.device
        
        # Initialize with mask tokens
        mask_token_n = self.num_node_classes - 1
        mask_token_e = self.num_edge_classes - 1
        
        if self.generate_nodes:
            x_n = torch.full((b, n_nodes), mask_token_n, device=device, dtype=torch.long)
            should_noise_n = None
        else:
            x_n = node_feat.squeeze(-1).long()
            should_noise_n = None
        
        if self.generate_edges:
            x_e = torch.full((b, n_edges), mask_token_e, device=device, dtype=torch.long)
            should_noise_e = None
        else:
            x_e = edge_feat.squeeze(-1).long()
            should_noise_e = None
        
        # Respect fixed tokens and track which positions should be noised
        if fixed_node_mask is not None:
            fixed_mask_n = fixed_node_mask.squeeze(-1).bool()
            x_n = torch.where(fixed_mask_n, node_feat.squeeze(-1).long(), x_n)
            if self.generate_nodes:
                should_noise_n = ~fixed_mask_n
        
        if fixed_edge_mask is not None:
            fixed_mask_e = fixed_edge_mask.squeeze(-1).bool()
            x_e = torch.where(fixed_mask_e, edge_feat.squeeze(-1).long(), x_e)
            if self.generate_edges:
                should_noise_e = ~fixed_mask_e
        
        # Create chains for intermediate results
        node_chain = torch.zeros((keep_frames, b, n_nodes), device=device, dtype=torch.long)
        edge_chain = torch.zeros((keep_frames, b, n_edges), device=device, dtype=torch.long)
        
        # Get sampling schedule
        sampling_timesteps = self._get_sampling_timesteps(num_sampling_steps)
        relative_ts = self.scheduler[sampling_timesteps]
        relative_dts = self._get_timestep_step_sizes(relative_ts)
        
        # Prepare condition
        cond = {
            'node_attr': data['node_attr'],
            'edge_index': data['edge_index'],
            'edge_attr': data['edge_attr'],
            'node_mask': node_mask,
            'edge_mask': edge_mask,
            'fixed_node_mask': fixed_node_mask,
            'fixed_edge_mask': fixed_edge_mask,
        }
        
        # Reverse flow matching process
        for i, (t, relative_t, relative_dt) in enumerate(zip(sampling_timesteps, relative_ts, relative_dts)):
            is_last_step = (i == len(sampling_timesteps) - 1)
            t_batch = t.repeat(b)
            
            # Get model predictions
            n_logits, e_logits = self.model_predict(x_n, x_e, t_batch, cond)
            
            # Classifier-free guidance (if cfg_scale != 1.0)
            if cfg_scale != 1.0:
                # Create unconditional input (fully masked)
                x_n_uncond = x_n.clone()
                x_e_uncond = x_e.clone()
                if should_noise_n is not None:
                    x_n_uncond[should_noise_n] = mask_token_n
                if should_noise_e is not None:
                    x_e_uncond[should_noise_e] = mask_token_e
                
                n_logits_uncond, e_logits_uncond = self.model_predict(x_n_uncond, x_e_uncond, t_batch, cond)
                
                # Mix logits according to cfg_scale
                n_logits = n_logits_uncond + cfg_scale * (n_logits - n_logits_uncond)
                e_logits = e_logits_uncond + cfg_scale * (e_logits - e_logits_uncond)
            
            # Sample tokens with temperature
            if self.generate_nodes:
                samples_n = torch.distributions.Categorical(
                    logits=n_logits / temperature
                ).sample()
            
            if self.generate_edges:
                samples_e = torch.distributions.Categorical(
                    logits=e_logits / temperature
                ).sample()
            
            # Calculate unmask probability
            unmask_threshold = relative_dt / (relative_t + 1e-8)
            if stochasticity != 0:
                unmask_threshold *= (1 + stochasticity * (1 - relative_t))
            
            # Unmask nodes
            if self.generate_nodes:
                was_masked_n = (x_n == mask_token_n)
                will_unmask_n = (torch.rand(x_n.shape, device=device) < unmask_threshold)
                will_unmask_n &= was_masked_n
                
                # Remask (if stochasticity > 0 and not last step)
                if stochasticity != 0 and not is_last_step:
                    remask_threshold_n = relative_dt * stochasticity
                    will_remask_n = (torch.rand(x_n.shape, device=device) < remask_threshold_n)
                    will_remask_n &= ~was_masked_n
                    if should_noise_n is not None:
                        will_remask_n &= should_noise_n
                    x_n[will_remask_n] = mask_token_n
                
                x_n[will_unmask_n] = samples_n[will_unmask_n]
            
            # Unmask edges
            if self.generate_edges:
                was_masked_e = (x_e == mask_token_e)
                will_unmask_e = (torch.rand(x_e.shape, device=device) < unmask_threshold)
                will_unmask_e &= was_masked_e
                
                # Remask (if stochasticity > 0 and not last step)
                if stochasticity != 0 and not is_last_step:
                    remask_threshold_e = relative_dt * stochasticity
                    will_remask_e = (torch.rand(x_e.shape, device=device) < remask_threshold_e)
                    will_remask_e &= ~was_masked_e
                    if should_noise_e is not None:
                        will_remask_e &= should_noise_e
                    x_e[will_remask_e] = mask_token_e
                
                x_e[will_unmask_e] = samples_e[will_unmask_e]
            
            # Respect fixed tokens
            if fixed_node_mask is not None and self.generate_nodes:
                x_n = torch.where(fixed_mask_n, node_feat.squeeze(-1).long(), x_n)
            if fixed_edge_mask is not None and self.generate_edges:
                x_e = torch.where(fixed_mask_e, edge_feat.squeeze(-1).long(), x_e)
            
            # Store in chain
            write_index = (i * keep_frames) // num_sampling_steps
            if write_index < keep_frames:
                node_chain[write_index] = x_n
                edge_chain[write_index] = x_e
        
        node_chain = node_chain.unsqueeze(-1)
        edge_chain = edge_chain.unsqueeze(-1)
        
        return {
            'node_final': x_n,
            'edge_final': x_e,
            'node_chain': node_chain,
            'edge_chain': edge_chain,
        }

