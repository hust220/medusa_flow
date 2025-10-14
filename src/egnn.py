import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src import utils


def add_time_step(t, x, node_mask):
    """Add time step to node features"""
    # t: (B)
    # x: (B, N, D)
    b, n, d = x.shape

    # Handle different t shapes
    if isinstance(t, int):
        t = torch.full((b, n, 1), fill_value=t, device=x.device)
    else:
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


def flatten_batch(h, edge_index, edge_attr, node_mask, edge_mask, node_attr=None, linker_mask=None):
    """Flatten batch dimensions for GNN processing"""
    b, n, d = h.shape
    _, n_edges, d_edges = edge_attr.shape

    h = h.view(b * n, d)  # (B*N, D)
    node_mask = node_mask.view(b * n, 1)  # (B*N, 1)
    edge_mask = edge_mask.view(b * n_edges, 1)  # (B*N_EDGES, 1)
    edge_attr = edge_attr.view(b * n_edges, d_edges)  # (B*N_EDGES, edge_feat_nf)

    # Handle optional node_attr
    if node_attr is not None:
        node_attr = node_attr.view(b * n, node_attr.size(-1))  # (B*N, node_attr_dim)
    
    # Handle optional linker_mask
    if linker_mask is not None:
        linker_mask = linker_mask.view(b * n, 1)  # (B*N, 1)

    edge_index = edge_index.reshape(b, n_edges, 2)  # Ensure shape is (batch_size, n_edges, 2)
    # Calculate fixed node offsets for each graph in the batch
    node_offsets = torch.arange(0, b * n, n, device=edge_index.device, dtype=torch.long)
    # Add offsets to edge indices directly using broadcasting
    edge_index = edge_index + node_offsets.view(-1, 1, 1)
    # Reshape and transpose to (2, batch_size*n_edges)
    edge_index = edge_index.reshape(-1, 2).t()
    
    return h, edge_index, edge_attr, node_mask, edge_mask, node_attr, linker_mask


def filter_valid_edges(edge_index, edge_attr, edge_mask):
    """
    Filter out invalid edges based on edge_mask.
    
    Args:
        edge_index: (2, num_edges) tensor of edge indices
        edge_attr: (num_edges, edge_feat_dim) tensor of edge attributes
        edge_mask: (num_edges, 1) tensor indicating valid edges (1) vs invalid (0)
    
    Returns:
        filtered_edge_index, filtered_edge_attr, filtered_edge_mask
    """
    # Flatten edge_mask to 1D
    valid_mask = edge_mask.squeeze(-1).bool()  # (num_edges,)
    
    # Filter edge_index, edge_attr, and edge_mask
    filtered_edge_index = edge_index[:, valid_mask]  # (2, num_valid_edges)
    filtered_edge_attr = edge_attr[valid_mask]  # (num_valid_edges, edge_feat_dim)
    filtered_edge_mask = edge_mask[valid_mask]  # (num_valid_edges, 1)
    
    return filtered_edge_index, filtered_edge_attr, filtered_edge_mask

def attention_aggregation(att_logits, row, col, num_nodes, bidirectional=False, edge_feat=None):
    max_logits = unsorted_segment_sum(att_logits, row, num_nodes, 1.0, 'max') # You need a max aggregation
    if bidirectional:
        max_logits_col = unsorted_segment_sum(att_logits, col, num_nodes, 1.0, 'max')
        max_logits = torch.max(max_logits, max_logits_col, dim=0)

    exp_logits = torch.exp(att_logits - max_logits[row]) # Shift for stability
    sum_exp_logits = unsorted_segment_sum(exp_logits, row, num_nodes, 1.0, 'sum') # You need a sum aggregation
    if bidirectional:
        exp_logits_col = torch.exp(att_logits - max_logits_col[col])
        sum_exp_logits_col = unsorted_segment_sum(exp_logits_col, col, num_nodes, 1.0, 'sum')
        sum_exp_logits = sum_exp_logits + sum_exp_logits_col

    normalized_att_weights = exp_logits / (sum_exp_logits[row] + 1e-8)
    edge_feat_norm = edge_feat * normalized_att_weights

    edge_feat_norm_col = None
    if bidirectional:
        normalized_att_weights_col = exp_logits_col / (sum_exp_logits_col[col] + 1e-8)
        edge_feat_norm_col = edge_feat * normalized_att_weights_col

    return edge_feat_norm, edge_feat_norm_col

class GCL(nn.Module):
    def __init__(self,
                 hidden_nf,
                 in_node_nf, out_node_nf, 
                 in_edge_nf, out_edge_nf,
                 node_attr_nf, edge_attr_nf,
                 normalization_factor, 
                 aggregation_method,
                 activation,
                 attention=False,
                 normalization=None,
                 bidirectional=False):
        super(GCL, self).__init__()
        self.normalization_factor = normalization_factor
        self.aggregation_method = aggregation_method
        self.attention = attention
        self.bidirectional = bidirectional

        self.edge_mlp = nn.Sequential(
            nn.Linear(in_node_nf+in_node_nf+in_edge_nf+edge_attr_nf, hidden_nf),
            nn.LayerNorm(hidden_nf),
            activation,
            nn.Linear(hidden_nf, out_edge_nf),
            activation)

        if normalization is None:
            self.node_mlp = nn.Sequential(
                nn.Linear(in_node_nf+out_edge_nf+node_attr_nf, hidden_nf),
                nn.LayerNorm(hidden_nf),
                activation,
                nn.Linear(hidden_nf, out_node_nf)
            )
        elif normalization == 'batch_norm':
            self.node_mlp = nn.Sequential(
                nn.Linear(in_node_nf+out_edge_nf+node_attr_nf, hidden_nf),
                nn.BatchNorm1d(hidden_nf),
                activation,
                nn.Linear(hidden_nf, out_node_nf),
                nn.BatchNorm1d(out_node_nf),
            )
        else:
            raise NotImplementedError

        if self.attention:
            self.att_mlp = nn.Linear(hidden_nf, 1)
            # self.att_mlp = nn.Sequential(nn.Linear(hidden_nf, 1), nn.Sigmoid())

    def edge_model(self, source, target, edge_feat, edge_attr):
        out = torch.cat([source, target, edge_feat, edge_attr], dim=1)
        # out: (B*N_EDGES, in_node_nf+in_node_nf+in_edge_nf+edge_attr_nf)
        # mij: (B*N_EDGES, hidden_nf)
        mij = self.edge_mlp(out)

        if self.attention:
            # att_logits: (B*N_EDGES, 1)
            att_logits = self.att_mlp(mij)
        else:
            att_logits = None
            
        return mij, att_logits

    # edge_index: (2, E)
    def node_model(self, h, edge_index, edge_feat, att_logits, node_attr):
        row, col = edge_index
        num_nodes = h.size(0)

        if self.attention and att_logits is not None:
            edge_feat_norm, edge_feat_norm_col = attention_aggregation(att_logits, row, col, num_nodes, self.bidirectional, edge_feat)
            agg = unsorted_segment_sum(edge_feat_norm, row, num_segments=num_nodes, # num_nodes replaces x.size(0) for clarity
                                     normalization_factor=self.normalization_factor, # This factor might be redundant now
                                     aggregation_method=self.aggregation_method)
            if self.bidirectional:
                agg_col = unsorted_segment_sum(edge_feat_norm_col, col, num_segments=num_nodes,
                                            normalization_factor=self.normalization_factor,
                                            aggregation_method=self.aggregation_method)
                agg = agg + agg_col
        else:
            agg = unsorted_segment_sum(edge_feat, row, num_segments=num_nodes,
                                     normalization_factor=self.normalization_factor,
                                     aggregation_method=self.aggregation_method)
            if self.bidirectional:
                # Aggregate messages from incoming edges
                agg_col = unsorted_segment_sum(edge_feat, col, num_segments=h.size(0),
                                            normalization_factor=self.normalization_factor,
                                            aggregation_method=self.aggregation_method)
                # Combine incoming and outgoing messages
                agg = agg + agg_col

        agg = torch.cat([h, agg, node_attr], dim=1)

        # agg: (B*N, in_node_nf+out_edge_nf+node_attr_nf)
        # out: (B*N, out_node_nf)
        out = h + self.node_mlp(agg)
        return out

    def forward(self, h, edge_index, edge_feat, node_attr, edge_attr, node_mask, edge_mask):
        row, col = edge_index
        edge_feat, att_logits = self.edge_model(h[row], h[col], edge_feat, edge_attr)
        edge_feat = edge_feat * edge_mask
        h = self.node_model(h, edge_index, edge_feat, att_logits, node_attr)
        h = h * node_mask
        return h, edge_feat, att_logits

class EquivariantUpdate(nn.Module):
    def __init__(self,
                 hidden_nf,
                 in_node_nf, 
                 in_edge_nf,
                 normalization_factor, aggregation_method,
                 activation=nn.SiLU(), bidirectional=False):
        super(EquivariantUpdate, self).__init__()
        self.bidirectional = bidirectional
        layer = nn.Linear(hidden_nf, 1, bias=False)
        torch.nn.init.xavier_uniform_(layer.weight, gain=0.001)
        self.coord_mlp = nn.Sequential(
            nn.Linear(in_node_nf+in_node_nf+in_edge_nf, hidden_nf),
            nn.LayerNorm(hidden_nf),
            activation,
            nn.Linear(hidden_nf, hidden_nf),
            nn.LayerNorm(hidden_nf),
            activation,
            layer)
        self.normalization_factor = normalization_factor
        self.aggregation_method = aggregation_method

    def coord_model(self, h, x, edge_index, edge_feat, coord_diff, att_logits, edge_mask):
        row, col = edge_index
        input_tensor = torch.cat([h[row], h[col], edge_feat], dim=1)
        if self.bidirectional:
            input_tensor_col = torch.cat([h[col], h[row], edge_feat], dim=1)

        if att_logits is not None:
            input_tensor, input_tensor_col = attention_aggregation(att_logits, row, col, x.size(0), self.bidirectional, input_tensor)

        # input_tensor: (B*N_EDGES, in_node_nf+in_node_nf+in_edge_nf)
        # trans: (B*N_EDGES, hidden_nf)
        trans = coord_diff * self.coord_mlp(input_tensor)
        trans = trans * edge_mask
        agg = unsorted_segment_sum(trans, row, num_segments=x.size(0),
                                     normalization_factor=self.normalization_factor,
                                     aggregation_method=self.aggregation_method)

        if self.bidirectional:
            trans_col = coord_diff * self.coord_mlp(input_tensor_col)
            trans_col = trans_col * edge_mask
            agg_col = unsorted_segment_sum(trans_col, col, num_segments=x.size(0),
                                        normalization_factor=self.normalization_factor,
                                        aggregation_method=self.aggregation_method)
            agg = agg + agg_col

        # coord = coord + agg
        return agg

    def forward(
            self, h, x, edge_index, edge_feat, coord_diff, node_mask, edge_mask, att_logits=None
    ):
        x = self.coord_model(h, x, edge_index, edge_feat, coord_diff, att_logits, edge_mask)
        x = x * node_mask
        return x

class EquivariantBlock(nn.Module):
    def __init__(self,
                 hidden_nf,
                 in_node_nf, out_node_nf, 
                 in_edge_nf, out_edge_nf,
                 node_attr_nf=0, edge_attr_nf=0,
                 device='cpu',
                 activation=nn.SiLU(),
                 attention=True,
                 norm_constant=1, 
                 normalization_factor=100,
                 aggregation_method='sum',
                 bidirectional=False):
        super(EquivariantBlock, self).__init__()

        self.device = device
        self.normalization_factor = normalization_factor
        self.aggregation_method = aggregation_method
        self.norm_constant = norm_constant

        self.gcl = GCL(
            hidden_nf=hidden_nf,
            in_node_nf=in_node_nf, out_node_nf=out_node_nf,
            in_edge_nf=in_edge_nf, out_edge_nf=out_edge_nf,
            node_attr_nf=node_attr_nf,
            edge_attr_nf=edge_attr_nf+1,
            activation=activation,
            attention=attention,
            normalization_factor=self.normalization_factor,
            aggregation_method=self.aggregation_method,
            bidirectional=bidirectional
        )

        self.gcl_equiv = EquivariantUpdate(
            hidden_nf=hidden_nf,
            in_node_nf=out_node_nf,
            in_edge_nf=out_edge_nf,
            activation=activation,
            normalization_factor=self.normalization_factor,
            aggregation_method=self.aggregation_method,
            bidirectional=bidirectional
        )

        if torch.cuda.is_available():
            self.to(self.device)
        else:
            self.to('cpu')

    def forward(self, h, x, edge_index, edge_feat, node_mask, edge_mask, node_attr=None, edge_attr=None):
        # distances: (B*N_EDGES, 1), coord_diff: (B*N_EDGES, 3)
        distances, coord_diff = coord2diff(x, edge_index, norm_constant=self.norm_constant)
        edge_attr = torch.cat([distances, edge_attr], dim=1)
        
        h, edge_feat, att_logits = self.gcl(
            h, edge_index, edge_feat, 
            node_attr=node_attr,
            edge_attr=edge_attr,
            node_mask=node_mask, 
            edge_mask=edge_mask
        )

        # x: (B*N, 3)
        x = self.gcl_equiv(
            h, x, edge_index, edge_feat,
            node_mask=node_mask,
            edge_mask=edge_mask,
            coord_diff=coord_diff,
            att_logits=att_logits,
        )

        if node_mask is not None:
            h = h * node_mask

        return h, x, edge_feat

class EGNN(nn.Module):
    def __init__(self, **kwargs):
        super(EGNN, self).__init__()

        self.device = kwargs['device']
        self.n_layers = kwargs['n_layers']
        self.normalization_factor = kwargs['normalization_factor']
        self.aggregation_method = kwargs['aggregation_method']
        dataset = kwargs['dataset_class']
        hidden_nf = kwargs['nf']
        in_node_nf = dataset.node_nf + 1
        out_node_nf = dataset.node_nf
        in_edge_nf = dataset.edge_nf
        out_edge_nf = dataset.edge_nf
        node_attr_nf = dataset.node_attr_nf
        edge_attr_nf = dataset.edge_attr_nf
        attention = kwargs['attention']
        norm_constant = kwargs['norm_constant']
        bidirectional = kwargs['bidirectional']

        # Add node type embedding
        self.node_type_embedding = nn.Embedding(2, hidden_nf)  # 2 types: movable and fixed
        
        self.node_embedding = nn.Linear(in_node_nf + node_attr_nf + hidden_nf, hidden_nf)
        self.edge_embedding = nn.Linear(in_edge_nf + edge_attr_nf + 1, hidden_nf)
        self.node_embedding_out = nn.Linear(hidden_nf, out_node_nf)
        self.edge_embedding_out = nn.Linear(hidden_nf, out_edge_nf)

        for i in range(0, self.n_layers):
            self.add_module("e_block_%d" % i, 
                EquivariantBlock(
                    hidden_nf=hidden_nf, 
                    in_node_nf=hidden_nf, out_node_nf=hidden_nf, 
                    in_edge_nf=hidden_nf, out_edge_nf=hidden_nf, 
                    node_attr_nf=node_attr_nf,
                    edge_attr_nf=edge_attr_nf, 
                    device=self.device,
                    attention=attention,
                    norm_constant=norm_constant,
                    normalization_factor=self.normalization_factor,
                    aggregation_method=self.aggregation_method,
                    bidirectional=bidirectional))

        if torch.cuda.is_available():
            self.to(self.device)
        else:
            self.to('cpu')

    def forward(self, h, x, edge_index, edge_feat, node_mask, edge_mask, edge_attr=None, node_attr=None, node_sample_mask=None, edge_sample_mask=None):
        # Store original batch shape
        original_batch_size, original_n_nodes = h.shape[0], h.shape[1]
        
        if node_sample_mask is None:
            node_sample_mask = node_mask
        if edge_sample_mask is None:
            edge_sample_mask = edge_mask

        # Flatten batch dimensions
        h_flat, edge_index_flat, edge_feat_flat, node_mask_flat, edge_mask_flat, node_attr_flat, _ = flatten_batch(
            h, edge_index, edge_feat, node_mask, edge_mask, node_attr, None
        )

        # Filter valid edges
        edge_index_filtered, edge_feat_filtered, edge_mask_filtered = filter_valid_edges(
            edge_index_flat, edge_feat_flat, edge_mask_flat
        )

        # Flatten x coordinates
        x_flat = x.view(original_batch_size * original_n_nodes, -1)

        # Add node type embedding using sample_mask
        node_types = node_sample_mask.squeeze(-1).long()  # Convert to long for embedding
        type_embedding = self.node_type_embedding(node_types)
        h_flat = torch.cat([h_flat, type_embedding], dim=1)

        if node_attr_flat is not None:
            h_flat = torch.cat([h_flat, node_attr_flat], dim=1)
        
        distances, _ = coord2diff(x_flat, edge_index_filtered)
        edge_feat_filtered = torch.cat([distances, edge_feat_filtered], dim=1)

        if edge_attr is not None:
            edge_feat_filtered = torch.cat([edge_feat_filtered, edge_attr], dim=1)

        # (B*N, in_node_nf + node_attr_nf + hidden_nf) => (B*N, hidden_nf)
        h_flat = self.node_embedding(h_flat) 
        # (B*N_EDGES, in_edge_nf + edge_attr_nf + 1) => (B*N_EDGES, hidden_nf)
        edge_feat_filtered = self.edge_embedding(edge_feat_filtered)
        
        for i in range(0, self.n_layers):
            h_flat, x_flat, edge_feat_filtered = self._modules["e_block_%d" % i](
                h_flat, x_flat, edge_index_filtered, edge_feat_filtered,
                node_attr=node_attr_flat,
                edge_attr=None,  # Already concatenated
                node_mask=node_mask_flat,
                edge_mask=edge_mask_filtered
            )

        # (B*N, hidden_nf) => (B*N, out_node_nf)
        h_flat = self.node_embedding_out(h_flat)
        h_flat = h_flat * node_mask_flat

        # (B*N_EDGES, hidden_nf) => (B*N_EDGES, out_edge_nf)
        edge_feat_filtered = self.edge_embedding_out(edge_feat_filtered)
        edge_feat_filtered = edge_feat_filtered * edge_mask_filtered

        # Restore batch dimensions
        h_final = h_flat.view(original_batch_size, original_n_nodes, -1)
        x_final = x_flat.view(original_batch_size, original_n_nodes, -1)
        
        # For edge features, we need to restore to original shape
        # Create a full edge_feat tensor and fill in the valid edges
        original_n_edges = edge_feat.shape[1]
        edge_feat_final = torch.zeros(original_batch_size, original_n_edges, edge_feat_filtered.shape[-1], 
                                    device=edge_feat_filtered.device, dtype=edge_feat_filtered.dtype)
        
        # Fill in the valid edges
        valid_indices = edge_mask_flat.squeeze(-1).bool()
        if valid_indices.any():
            # Map back to original edge indices
            batch_indices = torch.arange(original_batch_size, device=edge_feat_filtered.device)
            batch_indices = batch_indices.unsqueeze(1).expand(-1, original_n_edges)
            batch_indices = batch_indices[valid_indices]
            edge_indices = torch.arange(original_n_edges, device=edge_feat_filtered.device)
            edge_indices = edge_indices.unsqueeze(0).expand(original_batch_size, -1)
            edge_indices = edge_indices[valid_indices]
            
            edge_feat_final[batch_indices, edge_indices] = edge_feat_filtered

        return h_final, x_final, edge_feat_final

class GNN(nn.Module):
    def __init__(self, **kwargs):
        super(GNN, self).__init__()

        self.device = kwargs['device']
        self.n_layers = kwargs['n_layers']
        self.normalization_factor = kwargs['normalization_factor']
        self.aggregation_method = kwargs['aggregation_method']
        hidden_nf = kwargs['hidden_nf']
        in_node_nf = kwargs['in_node_nf'] + 1
        out_node_nf = kwargs['out_node_nf']
        in_edge_nf = kwargs['in_edge_nf']
        out_edge_nf = kwargs['out_edge_nf']
        node_attr_nf = kwargs['node_attr_nf']
        edge_attr_nf = kwargs['edge_attr_nf']
        attention = kwargs['attention']
        bidirectional = kwargs['bidirectional']

        self.node_type_embedding = nn.Embedding(2, hidden_nf)

        self.node_embedding = nn.Linear(in_node_nf + node_attr_nf + hidden_nf, hidden_nf)
        self.edge_embedding = nn.Linear(in_edge_nf + edge_attr_nf, hidden_nf)
        self.node_embedding_out = nn.Linear(hidden_nf, out_node_nf)
        self.edge_embedding_out = nn.Linear(hidden_nf, out_edge_nf)

        for i in range(0, self.n_layers):
            self.add_module(
                "g_block_%d" % i,
                GCL(
                    hidden_nf=hidden_nf,
                    in_node_nf=hidden_nf,
                    out_node_nf=hidden_nf,
                    in_edge_nf=hidden_nf,
                    out_edge_nf=hidden_nf,
                    node_attr_nf=node_attr_nf,
                    edge_attr_nf=edge_attr_nf,
                    activation=nn.SiLU(),
                    attention=attention,
                    normalization_factor=self.normalization_factor,
                    aggregation_method=self.aggregation_method,
                    bidirectional=bidirectional,
                ),
            )

        if torch.cuda.is_available():
            self.to(self.device)
        else:
            self.to('cpu')

    def forward(self, h, edge_index, edge_feat, node_mask, edge_mask, edge_attr=None, node_attr=None, node_sample_mask=None, edge_sample_mask=None):
        # Store original batch shape
        original_batch_size, original_n_nodes = h.shape[0], h.shape[1]
        
        if node_sample_mask is None:
            node_sample_mask = node_mask
        if edge_sample_mask is None:
            edge_sample_mask = edge_mask

        # Flatten batch dimensions
        h_flat, edge_index_flat, edge_feat_flat, node_mask_flat, edge_mask_flat, node_attr_flat, _ = flatten_batch(
            h, edge_index, edge_feat, node_mask, edge_mask, node_attr, None
        )

        # Filter valid edges
        edge_index_filtered, edge_feat_filtered, edge_mask_filtered = filter_valid_edges(
            edge_index_flat, edge_feat_flat, edge_mask_flat
        )

        # Process flattened data
        node_types = node_sample_mask.squeeze(-1).long()
        type_embedding = self.node_type_embedding(node_types)
        h_flat = torch.cat([h_flat, type_embedding], dim=1)

        if node_attr_flat is not None:
            h_flat = torch.cat([h_flat, node_attr_flat], dim=1)

        if edge_attr is not None:
            edge_feat_filtered = torch.cat([edge_feat_filtered, edge_attr], dim=1)

        h_flat = self.node_embedding(h_flat)
        edge_feat_filtered = self.edge_embedding(edge_feat_filtered)

        for i in range(0, self.n_layers):
            h_flat, edge_feat_filtered, _ = self._modules["g_block_%d" % i](
                h_flat,
                edge_index_filtered,
                edge_feat_filtered,
                node_attr=node_attr_flat,
                edge_attr=None,  # Already concatenated
                node_mask=node_mask_flat,
                edge_mask=edge_mask_filtered,
            )

        h_flat = self.node_embedding_out(h_flat)
        h_flat = h_flat * node_mask_flat

        edge_feat_filtered = self.edge_embedding_out(edge_feat_filtered)
        edge_feat_filtered = edge_feat_filtered * edge_mask_filtered

        # Restore batch dimensions
        h_final = h_flat.view(original_batch_size, original_n_nodes, -1)
        
        # For edge features, we need to restore to original shape
        # Create a full edge_feat tensor and fill in the valid edges
        original_n_edges = edge_feat.shape[1]
        edge_feat_final = torch.zeros(original_batch_size, original_n_edges, edge_feat_filtered.shape[-1], 
                                    device=edge_feat_filtered.device, dtype=edge_feat_filtered.dtype)
        
        # Fill in the valid edges
        valid_indices = edge_mask_flat.squeeze(-1).bool()
        if valid_indices.any():
            # Map back to original edge indices
            batch_indices = torch.arange(original_batch_size, device=edge_feat_filtered.device)
            batch_indices = batch_indices.unsqueeze(1).expand(-1, original_n_edges)
            batch_indices = batch_indices[valid_indices]
            edge_indices = torch.arange(original_n_edges, device=edge_feat_filtered.device)
            edge_indices = edge_indices.unsqueeze(0).expand(original_batch_size, -1)
            edge_indices = edge_indices[valid_indices]
            
            edge_feat_final[batch_indices, edge_indices] = edge_feat_filtered

        return h_final, edge_feat_final

def coord2diff(x, edge_index, norm_constant=1):
    row, col = edge_index
    coord_diff = x[row] - x[col]
    radial = torch.sum((coord_diff) ** 2, 1).unsqueeze(1)
    norm = torch.sqrt(radial + 1e-8)
    coord_diff = coord_diff/(norm + norm_constant)
    return radial, coord_diff

def unsorted_segment_sum(data, segment_ids, num_segments, normalization_factor=1.0, aggregation_method: str = 'sum'):
    """Custom PyTorch op to replicate TensorFlow's `unsorted_segment_sum`.
        Normalization: 'sum' or 'mean'.
        Added 'max' aggregation.
    """
    if aggregation_method == 'sum':
        result_shape = (num_segments, data.size(1))
        result = data.new_full(result_shape, 0)
        segment_ids_expanded = segment_ids.unsqueeze(-1).expand(-1, data.size(1))
        result.scatter_add_(0, segment_ids_expanded, data)
        # Apply normalization_factor for 'sum' method as per original code
        result = result / normalization_factor
    elif aggregation_method == 'mean':
        result_shape = (num_segments, data.size(1))
        result = data.new_full(result_shape, 0)
        segment_ids_expanded = segment_ids.unsqueeze(-1).expand(-1, data.size(1))
        result.scatter_add_(0, segment_ids_expanded, data)

        norm = data.new_zeros(result.shape)
        norm.scatter_add_(0, segment_ids_expanded, data.new_ones(data.shape))
        norm[norm == 0] = 1
        result = result / norm
    elif aggregation_method == 'max':
        # For 'max' aggregation, initialize with negative infinity for robust max finding
        result_shape = (num_segments, data.size(1))
        result = data.new_full(result_shape, float('-inf')) # Initialize with -inf
        segment_ids_expanded = segment_ids.unsqueeze(-1).expand(-1, data.size(1))
        
        # Use scatter_reduce with 'amax' mode for max aggregation
        # Note: torch.scatter_reduce was introduced in PyTorch 2.0
        # For older versions, you might need to use torch_scatter library or a manual loop/scatter_max.
        result = torch.scatter_reduce(
            result,             # The output tensor
            0,                  # Dimension along which to scatter (segments)
            segment_ids_expanded, # Indices to scatter along the given dimension
            data,               # Values to scatter
            reduce='amax',      # Reduction operation (maximum)
            include_self=False  # Do not include initial value in reduction, unless it's valid data
        )
        # A common practice is to filter out -inf values if a segment was empty.
        # This isn't strictly necessary if `segment_ids` are guaranteed to cover all `num_segments`.
    else:
        raise ValueError(f"Invalid aggregation method: {aggregation_method}")
    
    return result

class FeatureEmbedding(nn.Module):
    """Network for embedding discrete features to continuous space and projecting back"""
    def __init__(self, input_dim, hidden_dim, output_dim=None):
        super().__init__()
        if output_dim is None:
            output_dim = input_dim
            
        # Embedding network
        self.embedding = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Projection network
        self.projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, output_dim)
        )
    
    def forward(self, x):
        """Embed discrete features to continuous space"""
        return self.embedding(x)
    
    def project(self, x):
        """Project continuous features back to discrete space"""
        return self.projection(x)
