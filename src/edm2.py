import torch
import torch.nn.functional as F
import numpy as np
import math

from src import utils
from src.egnn import EGNN
from src.noise import GammaNetwork, PredefinedNoiseSchedule

def add_time_step(t, x, node_mask):
    # t: (B)
    # x: (B, N, D)
    b, n, d = x.shape

    # Reshaping node features & adding time feature
    # x = x.view(b * n, -1).clone()  # (B*N, D)
    # expand t to (B, N, 1)
    # if t is a integer, create a tensor of shape (B, N, 1)
    if isinstance(t, int):
        t = torch.full((b, n, 1), fill_value=t, device=x.device)
    else:
        # Handle different t shapes
        if t.dim() == 0:  # scalar tensor
            t = torch.full((b, n, 1), fill_value=t.item(), device=x.device)
        elif t.shape == torch.Size([b]):  # (B,) shape
            t = t.unsqueeze(1).unsqueeze(2).expand(b, n, 1)  # (B, 1, 1) -> (B, N, 1)
        elif t.shape == torch.Size([b, n]):  # (B, N) shape
            t = t.unsqueeze(2)  # (B, N, 1)
        elif t.shape == torch.Size([b, n, 1]):  # already correct shape
            pass
        elif t.shape == torch.Size([b, 1]):  # (B, 1) shape - common case
            t = t.unsqueeze(1).expand(b, n, 1)  # (B, 1, 1) -> (B, N, 1)
        else:
            # Try to reshape if possible
            print(f"Unknown t shape: {t.shape}")
            t = t.view(b, n, 1)
    return torch.cat([x, t], dim=2) * node_mask  # (B, N, D+1)



def numbers_of_nodes(mask):
    return torch.sum(mask.squeeze(2), dim=1)

def inflate_batch_array(array, target):
    """
    Inflates the batch array (array) with only a single axis (i.e. shape = (batch_size,),
    or possibly more empty axes (i.e. shape (batch_size, 1, ..., 1)) to match the target shape.
    """
    target_shape = (array.size(0),) + (1,) * (len(target.size()) - 1)
    return array.view(target_shape)

def sum_except_batch(x):
    return x.view(x.size(0), -1).sum(-1)

def expm1(x: torch.Tensor) -> torch.Tensor:
    return torch.expm1(x)

def softplus(x: torch.Tensor) -> torch.Tensor:
    return F.softplus(x)


def sigma(gamma, target_tensor):
    """Computes sigma given gamma."""
    return inflate_batch_array(torch.sqrt(torch.sigmoid(gamma)), target_tensor)


def alpha(gamma, target_tensor):
    """Computes alpha given gamma."""
    return inflate_batch_array(torch.sqrt(torch.sigmoid(-gamma)), target_tensor)


def SNR(gamma):
    """Computes signal to noise ratio (alpha^2/sigma^2) given gamma."""
    return torch.exp(-gamma)


def sigma_and_alpha_t_given_s(gamma_t: torch.Tensor, gamma_s: torch.Tensor, target_tensor: torch.Tensor):
    """
    Computes sigma t given s, using gamma_t and gamma_s. Used during sampling.

    These are defined as:
        alpha t given s = alpha t / alpha s,
        sigma t given s = sqrt(1 - (alpha t given s) ^2 ).
    """
    sigma2_t_given_s = inflate_batch_array(
        -expm1(softplus(gamma_s) - softplus(gamma_t)),
        target_tensor
    )

    # alpha_t_given_s = alpha_t / alpha_s
    log_alpha2_t = F.logsigmoid(-gamma_t)
    log_alpha2_s = F.logsigmoid(-gamma_s)
    log_alpha2_t_given_s = log_alpha2_t - log_alpha2_s

    alpha_t_given_s = torch.exp(0.5 * log_alpha2_t_given_s)
    alpha_t_given_s = inflate_batch_array(alpha_t_given_s, target_tensor)
    sigma_t_given_s = torch.sqrt(sigma2_t_given_s)

    return sigma2_t_given_s, sigma_t_given_s, alpha_t_given_s

class EDM(torch.nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        
        # Get dataset configuration parameters from kwargs
        in_node_nf = kwargs.get('num_node_features')
        node_attr_nf = kwargs.get('num_node_attr_features')
        edge_feat_nf = kwargs.get('num_edge_features')
        bidirectional = kwargs.get('bidirectional')
        n_dims = kwargs.get('n_dims')
        
        # Dynamics parameters
        device = kwargs.get('device')
        
        # Create EGNN
        self.egnn = EGNN(
            in_node_nf=in_node_nf + 1,  # +1 for time (added in add_time_step)
            node_attr_nf=node_attr_nf,  # separate node attributes
            hidden_nf=kwargs.get('nf', 64),
            inv_sublayers=kwargs.get('inv_sublayers', 1),
            out_node_nf=in_node_nf,  # output positions + features
            edge_feat_nf=edge_feat_nf,  # no time added to edge features
            activation=kwargs.get('activation', 'silu'),
            n_layers=kwargs.get('n_layers', 16),
            attention=kwargs.get('attention', True),
            tanh=kwargs.get('tanh', False),
            norm_constant=kwargs.get('norm_constant', 0),
            normalization_factor=kwargs.get('normalization_factor', 1),
            aggregation_method=kwargs.get('aggregation_method', 'sum'),
            bidirectional=bidirectional,
        )
        
        # Extract parameters with defaults
        timesteps = kwargs.get('diffusion_steps', 100)
        noise_schedule = kwargs.get('diffusion_noise_schedule', 'polynomial_2')
        noise_precision = kwargs.get('diffusion_noise_precision', 1e-5)
        if noise_schedule == 'learned':
            self.gamma = GammaNetwork()
        else:
            self.gamma = PredefinedNoiseSchedule(noise_schedule, timesteps=timesteps, precision=noise_precision)

        self.in_node_nf = in_node_nf
        self.n_dims = n_dims
        self.T = timesteps
        self.t_weight_power = kwargs.get('t_weight_power', 0.0)
        self.coord_scale_factor = kwargs.get('coord_scale_factor', 0.2)
        self.data_augmentation = kwargs.get('data_augmentation', False)

    def sample_weighted_t(self, batch_size, device):
        """使用加权采样来采样时间步 t,让更大的 t 值有更高的概率"""
        # 动态计算权重和概率
        t_weights = torch.arange(1, self.T + 1, dtype=torch.float32, device=device) ** self.t_weight_power
        t_probs = t_weights / t_weights.sum()
        
        # 使用 torch.multinomial 进行加权采样
        t_indices = torch.multinomial(t_probs, batch_size, replacement=True)
        t_int = (t_indices + 1).float().unsqueeze(1)  # +1 因为索引从0开始，但t从1开始
        return t_int

    def _prepare_egnn_inputs(self, z, t, edge_index, edge_attr, node_attr, node_mask, linker_mask, edge_mask):
        """Helper function to prepare inputs for EGNN forward pass"""
        # Add time step to node features (only z, not node_attr)
        z_with_time = add_time_step(t, z, node_mask)
        
        return z_with_time, edge_index, edge_attr, node_attr, node_mask, linker_mask, edge_mask

    def _egnn_forward(self, z, t, cond):
        """Helper function to run EGNN forward pass"""
        z_with_time, edge_index, edge_attr, node_attr, node_mask, linker_mask, edge_mask = self._prepare_egnn_inputs(
            z, t, cond['edge_index'], cond['edge_attr'], cond['node_attr'], cond['node_mask'], cond['linker_mask'], cond['edge_mask']
        )
        
        # Neural net prediction - EGNN now handles flatten_batch and filter_valid_edges internally
        h_out, x_out = self.egnn.forward(
            h=z_with_time[:, :, self.n_dims:],  # features only (after coordinates)
            x=z_with_time[:, :, :self.n_dims],  # positions
            edge_index=edge_index,
            edge_attr=edge_attr,
            node_attr=node_attr,
            node_mask=node_mask,
            linker_mask=linker_mask,
            edge_mask=edge_mask,
        )
        
        # EGNN returns (h, x) where h has shape (in_node_nf), x has shape (n_dims)
        # We need both: h_out contains features, x_out contains updated coordinates
        eps_hat = torch.cat([x_out, h_out], dim=1)
        eps_hat = eps_hat.view(z.size(0), z.size(1), -1)
        return eps_hat

    def forward(self, data, training=None):
        """Unified forward method that handles both raw data and preprocessed data"""
        x = data['positions']
        h = data['one_hot']

        cond = {
            'edge_index': data['edge_index'],
            'edge_attr': data['edge_attr'],
            'node_attr': data['node_attr'],
            'node_mask': data['node_mask'],
            'fragment_mask': data['fragment_mask'],
            'linker_mask': data['linker_mask'],
            'edge_mask': data['edge_mask']
        }

        x, mean_pos = utils.remove_partial_mean_with_mask(x, cond['node_mask'], cond['fragment_mask'])
        x = x * self.coord_scale_factor
        if training and self.data_augmentation:
            x = utils.random_rotation(x)

        # Concatenation
        xh = torch.cat([x, h], dim=2)

        # Sample t with weighted sampling (favoring larger t values)
        t_int = self.sample_weighted_t(x.size(0), x.device)
        t = t_int / self.T
        gamma_t = inflate_batch_array(self.gamma(t), x)
        alpha_t = alpha(gamma_t, x)
        sigma_t = sigma(gamma_t, x)

        # Sample noise
        eps_t = self.sample_combined_position_feature_noise(n_samples=x.size(0), n_nodes=x.size(1), mask=cond['linker_mask'])

        # Sample z_t given x, h for timestep t, from q(z_t | x, h)
        z_t = alpha_t * xh + sigma_t * eps_t

        eps_t_hat = self._egnn_forward(z_t, t, cond)
        error_t = sum_except_batch((eps_t - eps_t_hat) ** 2)

        # Computing L2-loss for t>0
        normalization = (self.n_dims + self.in_node_nf) * numbers_of_nodes(cond['linker_mask'])
        l2_loss = error_t / normalization
        l2_loss = l2_loss.mean()

        return {'loss': l2_loss}

    @torch.no_grad()
    def sample_chain(self, data, keep_frames=None):
        """Unified sample_chain method that handles raw data"""
        # Create cond dictionary directly from data
        cond = {
            'edge_index': data['edge_index'],
            'edge_attr': data['edge_attr'],
            'node_attr': data['node_attr'],
            'node_mask': data['node_mask'],
            'fragment_mask': data['fragment_mask'],
            'linker_mask': data['linker_mask'],
            'edge_mask': data['edge_mask']
        }

        # Raw data format - apply preprocessing
        x = data['positions']
        h = data['one_hot']


        x, mean_pos = utils.remove_partial_mean_with_mask(x, cond['node_mask'], cond['fragment_mask'])

        x = x * self.coord_scale_factor

        # Core sampling logic
        n_samples = x.size(0)
        n_nodes = x.size(1)

        # Concatenation
        xh = torch.cat([x, h], dim=2)

        # Initial linker sampling from N(0, I)
        z = self.sample_combined_position_feature_noise(n_samples, n_nodes, mask=cond['linker_mask'])
        z = xh * cond['fragment_mask'] + z * cond['linker_mask']

        if keep_frames is None:
            keep_frames = self.T
        else:
            assert keep_frames <= self.T
        chain = torch.zeros((keep_frames,) + z.size(), device=z.device)

        # Sample p(z_s | z_t)
        for s in reversed(range(0, self.T)):
            s_array = torch.full((n_samples, 1), fill_value=s, device=z.device)
            t_array = s_array + 1
            s_array = s_array / self.T
            t_array = t_array / self.T

            gamma_t = inflate_batch_array(self.gamma(t_array), x)
            alpha_t = alpha(gamma_t, x)
            z = alpha_t * xh * cond['fragment_mask'] + z * cond['linker_mask']

            # Sample z_s given z_t
            z = self.sample_p_zs_given_zt_only_linker(s_array, t_array, z, cond)
            # if sum of fragment_mask is 0, then recenter the chain
            if cond['fragment_mask'].sum() < 1e-5:
                z = z - z.mean(dim=1, keepdim=True)

            write_index = (s * keep_frames) // self.T
            chain[write_index] = z

        # Finally sample p(x, h | z_0)
        gamma_0 = inflate_batch_array(self.gamma(torch.zeros((n_samples, 1), device=z.device)), x)
        alpha_0 = alpha(gamma_0, x)
        z = alpha_0 * xh * cond['fragment_mask'] + z * cond['linker_mask']

        x, h = self.sample_p_xh_given_z0_only_linker(z, cond)
        chain[0] = torch.cat([x, h], dim=2)

        chain[:, :, :, :3] = chain[:, :, :, :3] / self.coord_scale_factor
        chain[:, :, :, :3] = chain[:, :, :, :3] + mean_pos

        return chain

    def sample_p_zs_given_zt_only_linker(self, s, t, z_t, cond):
        """Samples from zs ~ p(zs | zt). Only used during sampling. Samples only linker features and coords"""
        gamma_s = self.gamma(s)
        gamma_t = self.gamma(t)

        sigma2_t_given_s, sigma_t_given_s, alpha_t_given_s = sigma_and_alpha_t_given_s(gamma_t, gamma_s, z_t)
        sigma_s = sigma(gamma_s, target_tensor=z_t)
        sigma_t = sigma(gamma_t, target_tensor=z_t)

        # Neural net prediction
        eps_hat = self._egnn_forward(z_t, t, cond)
        eps_hat = eps_hat * cond['linker_mask']

        # Compute mu for p(z_s | z_t)
        mu = z_t / alpha_t_given_s - (sigma2_t_given_s / alpha_t_given_s / sigma_t) * eps_hat

        # Compute sigma for p(z_s | z_t)
        sigma_sampling = sigma_t_given_s * sigma_s / sigma_t

        # Sample z_s given the parameters derived from zt
        z_s = self.sample_normal(mu, sigma_sampling, cond['linker_mask'])
        # z_s = z_t * fragment_mask + z_s * linker_mask 

        return z_s

    def sample_p_xh_given_z0_only_linker(self, z_0, cond):
        """Samples x ~ p(x|z0). Samples only linker features and coords"""
        zeros = torch.zeros(size=(z_0.size(0), 1), device=z_0.device)
        gamma_0 = self.gamma(zeros)

        # Computes sqrt(sigma_0^2 / alpha_0^2)
        sigma_x = SNR(-0.5 * gamma_0).unsqueeze(1)
        
        # Neural net prediction
        eps_hat = self._egnn_forward(z_0, zeros, cond)
        eps_hat = eps_hat * cond['linker_mask']

        mu_x = self.compute_x_pred(eps_t=eps_hat, z_t=z_0, gamma_t=gamma_0)
        xh = self.sample_normal(mu=mu_x, std=sigma_x, node_mask=cond['linker_mask'])
        # xh = z_0 * fragment_mask + xh * linker_mask

        x, h = xh[:, :, :self.n_dims], xh[:, :, self.n_dims:]
        h = F.one_hot(torch.argmax(h, dim=2), self.in_node_nf) * cond['node_mask']

        return x, h

    def compute_x_pred(self, eps_t, z_t, gamma_t):
        """Computes x_pred, i.e. the most likely prediction of x."""
        sigma_t = sigma(gamma_t, target_tensor=eps_t)
        alpha_t = alpha(gamma_t, target_tensor=eps_t)
        x_pred = 1. / alpha_t * (z_t - sigma_t * eps_t)
        return x_pred


    def sample_combined_position_feature_noise(self, n_samples, n_nodes, mask):
        z_x = utils.sample_gaussian_with_mask(
            size=(n_samples, n_nodes, self.n_dims),
            device=mask.device,
            node_mask=mask
        )
        z_h = utils.sample_gaussian_with_mask(
            size=(n_samples, n_nodes, self.in_node_nf),
            device=mask.device,
            node_mask=mask
        )
        z = torch.cat([z_x, z_h], dim=2)
        return z

    def sample_normal(self, mu, std, node_mask):
        """Samples from a Normal distribution."""
        eps = self.sample_combined_position_feature_noise(mu.size(0), mu.size(1), node_mask)
        return mu + std * eps






