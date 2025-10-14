import torch
from .egnn import GNN
from .datasets.distance_discretization import get_num_distance_bins, DISTANCE_BIN_CONFIGS
from .datasets import DATASET_CONFIGS
from .egnn import add_time_step, flatten_batch

def to_3d(x):
    if x is None:
        return None
    if x.dim() == 2:
        return x.unsqueeze(-1)
    return x

def normalize_batch_tensors(node_feat, edge_feat, node_mask, edge_mask, fixed_node_mask, fixed_edge_mask):
    """Ensure consistent 3D shapes (B, *, 1) for masks/feats that may come as (B, *)."""
    # Handle node_feat: if one-hot (last dim > 1), convert to class indices and keepdim
    if node_feat is not None:
        if node_feat.dim() == 3 and node_feat.size(-1) != 1:
            node_feat = torch.argmax(node_feat, dim=-1, keepdim=True)
        else:
            node_feat = to_3d(node_feat)
    # Handle edge_feat similarly
    if edge_feat is not None:
        if edge_feat.dim() == 3 and edge_feat.size(-1) != 1:
            edge_feat = torch.argmax(edge_feat, dim=-1, keepdim=True)
        else:
            edge_feat = to_3d(edge_feat)
    node_mask = to_3d(node_mask)
    edge_mask = to_3d(edge_mask)
    fixed_node_mask = to_3d(fixed_node_mask)
    fixed_edge_mask = to_3d(fixed_edge_mask)
    return node_feat, edge_feat, node_mask, edge_mask, fixed_node_mask, fixed_edge_mask

class BaseDistModel(torch.nn.Module):
    """Base class for discrete distance-based generative models (D3PM and DFM)"""
    
    def __init__(self, **kwargs):
        super().__init__()

        # Common parameters
        timesteps = kwargs.get('timesteps', kwargs.get('diffusion_steps', 1000))
        self.T = timesteps
        self.t_weight_power = kwargs.get('t_weight_power', 1.0)
        
        self.node_feat_nf = kwargs['node_feat_nf']
        self.node_attr_nf = kwargs['node_attr_nf']
        self.edge_feat_nf = kwargs['edge_feat_nf']
        self.edge_attr_nf = kwargs['edge_attr_nf']
        self.num_node_classes = kwargs['node_feat_nf']
        self.num_edge_classes = kwargs['edge_feat_nf']
        self.node_out_nf = kwargs['node_out_nf']
        self.edge_out_nf = kwargs['edge_out_nf']
        
        # Generation target control: 'edge' | 'node' | 'both'
        self.generation_target = kwargs.get('generation_target', 'edge')
        self.generate_edges = self.generation_target in ('edge', 'both')
        self.generate_nodes = self.generation_target in ('node', 'both')
        
        self.eps = 1e-6
        
        # Create the GNN
        hidden_nf = kwargs['nf']
        self.gnn = GNN(
            hidden_nf=hidden_nf,
            in_node_nf=self.node_feat_nf + self.node_attr_nf + 1 + 1,  # + time + fixed_node_mask
            out_node_nf=self.num_node_classes,
            in_edge_nf=self.edge_feat_nf + self.edge_attr_nf + 1 + 1,  # + time + fixed_edge_mask
            out_edge_nf=self.num_edge_classes,
            activation=kwargs['activation'],
            n_layers=kwargs['n_layers'],
            attention=kwargs['attention'],
            normalization_factor=kwargs['normalization_factor'],
            aggregation_method=kwargs['aggregation_method'],
            bidirectional=kwargs['bidirectional'],
        )

    def model_predict(self, xt_n, xt_e, t, cond):
        """Common model prediction method for both diffusion and flow matching"""
        node_attr = cond['node_attr']
        edge_index = cond['edge_index']
        edge_attr = cond['edge_attr']
        node_mask = cond['node_mask']
        edge_mask = cond['edge_mask']
        fixed_node_mask = cond.get('fixed_node_mask', None)
        fixed_edge_mask = cond.get('fixed_edge_mask', None)

        b, n = xt_n.shape[0], xt_n.shape[1]
        _, e, _ = edge_attr.shape

        # Build node features: onehot(xt_n) + node_attr, then add time
        h_onehot = torch.nn.functional.one_hot(xt_n.long(), num_classes=self.num_node_classes).float()
        ht_base = torch.cat([h_onehot, node_attr, fixed_node_mask], dim=2)
        ht = add_time_step(t, ht_base, node_mask)

        # Edge feature: edge_attr + one-hot(xt_e), then add time
        e_onehot = torch.nn.functional.one_hot(xt_e.long(), num_classes=self.num_edge_classes).float()
        et_base = torch.cat([e_onehot, edge_attr, fixed_edge_mask], dim=2)
        et = add_time_step(t, et_base, edge_mask)

        # Run GNN (now handles flatten_batch and filter_valid_edges internally)
        n_logits, e_logits = self.gnn.forward(
            h=ht,
            edge_index=edge_index,
            edge_feat=et,
            node_mask=node_mask,
            edge_mask=edge_mask,
            edge_attr=None,  # Already concatenated
            node_attr=None,  # Already concatenated
        )
        return n_logits, e_logits

    def forward(self, data, training=None):
        """Abstract forward method to be implemented by subclasses"""
        raise NotImplementedError("Subclasses must implement forward method")

    @torch.no_grad()
    def sample_chain(self, data, keep_frames=None):
        """Abstract sampling method to be implemented by subclasses"""
        raise NotImplementedError("Subclasses must implement sample_chain method")
