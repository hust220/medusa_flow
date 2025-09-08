import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src import utils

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
    def __init__(self, input_nf, output_nf, hidden_nf, normalization_factor, aggregation_method, activation,
                 edges_in_d=0, nodes_att_dim=0, attention=False, normalization=None, bidirectional=False):
        super(GCL, self).__init__()
        input_edge = input_nf * 2
        self.normalization_factor = normalization_factor
        self.aggregation_method = aggregation_method
        self.attention = attention
        self.bidirectional = bidirectional

        self.edge_mlp = nn.Sequential(
            nn.Linear(input_edge + edges_in_d, hidden_nf),
            nn.LayerNorm(hidden_nf),
            activation,
            nn.Linear(hidden_nf, hidden_nf),
            activation)

        if normalization is None:
            self.node_mlp = nn.Sequential(
                nn.Linear(hidden_nf + input_nf + nodes_att_dim, hidden_nf),
                nn.LayerNorm(hidden_nf),
                activation,
                nn.Linear(hidden_nf, output_nf)
            )
        elif normalization == 'batch_norm':
            self.node_mlp = nn.Sequential(
                nn.Linear(hidden_nf + input_nf + nodes_att_dim, hidden_nf),
                nn.BatchNorm1d(hidden_nf),
                activation,
                nn.Linear(hidden_nf, output_nf),
                nn.BatchNorm1d(output_nf),
            )
        else:
            raise NotImplementedError

        if self.attention:
            self.att_mlp = nn.Linear(hidden_nf, 1)
            # self.att_mlp = nn.Sequential(nn.Linear(hidden_nf, 1), nn.Sigmoid())

    def edge_model(self, source, target, edge_attr, edge_mask):
        if edge_attr is None:  # Unused.
            out = torch.cat([source, target], dim=1)
        else:
            out = torch.cat([source, target, edge_attr], dim=1)
        mij = self.edge_mlp(out)

        if self.attention:
            att_logits = self.att_mlp(mij)
        else:
            att_logits = None

        if edge_mask is not None:
            mij = mij * edge_mask
            
        return mij, att_logits

    # edge_index: (2, E)
    def node_model(self, x, edge_index, edge_feat, att_logits, node_attr):
        row, col = edge_index
        num_nodes = x.size(0)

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
                agg_col = unsorted_segment_sum(edge_feat, col, num_segments=x.size(0),
                                            normalization_factor=self.normalization_factor,
                                            aggregation_method=self.aggregation_method)
                # Combine incoming and outgoing messages
                agg = agg + agg_col

        if node_attr is not None:
            agg = torch.cat([x, agg, node_attr], dim=1)
        else:
            agg = torch.cat([x, agg], dim=1)

        out = x + self.node_mlp(agg)
        return out

    def forward(self, h, edge_index, edge_attr=None, node_attr=None, node_mask=None, edge_mask=None):
        row, col = edge_index
        edge_feat, att_logits = self.edge_model(h[row], h[col], edge_attr, edge_mask)
        h = self.node_model(h, edge_index, edge_feat, att_logits, node_attr)
        if node_mask is not None:
            h = h * node_mask
        return h, edge_feat, att_logits

class EquivariantUpdate(nn.Module):
    def __init__(self, hidden_nf, normalization_factor, aggregation_method,
                 edges_in_d=1, activation=nn.SiLU(), tanh=False, coords_range=10.0, bidirectional=False):
        super(EquivariantUpdate, self).__init__()
        self.tanh = tanh
        self.coords_range = coords_range
        self.bidirectional = bidirectional
        input_edge = hidden_nf * 2 + edges_in_d
        layer = nn.Linear(hidden_nf, 1, bias=False)
        torch.nn.init.xavier_uniform_(layer.weight, gain=0.001)
        self.coord_mlp = nn.Sequential(
            nn.Linear(input_edge, hidden_nf),
            nn.LayerNorm(hidden_nf),
            activation,
            nn.Linear(hidden_nf, hidden_nf),
            nn.LayerNorm(hidden_nf),
            activation,
            layer)
        self.normalization_factor = normalization_factor
        self.aggregation_method = aggregation_method

    def coord_model(self, h, coord, edge_index, coord_diff, edge_attr, att_logits, edge_mask):
        row, col = edge_index
        input_tensor = torch.cat([h[row], h[col], edge_attr], dim=1)
        if self.bidirectional:
            input_tensor_col = torch.cat([h[col], h[row], edge_attr], dim=1)

        if att_logits is not None:
            input_tensor, input_tensor_col = attention_aggregation(att_logits, row, col, coord.size(0), self.bidirectional, input_tensor)

        trans = coord_diff * self.coord_mlp(input_tensor)
        if edge_mask is not None:
            trans = trans * edge_mask
        agg = unsorted_segment_sum(trans, row, num_segments=coord.size(0),
                                     normalization_factor=self.normalization_factor,
                                     aggregation_method=self.aggregation_method)

        if self.bidirectional:
            trans_col = coord_diff * self.coord_mlp(input_tensor_col)
            if edge_mask is not None:
                trans_col = trans_col * edge_mask
            agg_col = unsorted_segment_sum(trans_col, col, num_segments=coord.size(0),
                                        normalization_factor=self.normalization_factor,
                                        aggregation_method=self.aggregation_method)
            agg = agg + agg_col

        # coord = coord + agg
        return agg

    def forward(
            self, h, coord, edge_index, coord_diff, edge_attr=None, att_logits=None, node_mask=None, edge_mask=None
    ):
        coord = self.coord_model(h, coord, edge_index, coord_diff, edge_attr, att_logits, edge_mask)
        if node_mask is not None:
            coord = coord * node_mask
        return coord

class EquivariantBlock(nn.Module):
    def __init__(self, hidden_nf, edge_feat_nf=2, device='cpu', activation=nn.SiLU(), n_layers=2, attention=True,
                 norm_diff=True, tanh=False, coords_range=15, norm_constant=1, 
                 normalization_factor=100, aggregation_method='sum', bidirectional=False):
        super(EquivariantBlock, self).__init__()
        self.hidden_nf = hidden_nf
        self.device = device
        self.n_layers = n_layers
        self.coords_range_layer = float(coords_range)
        self.norm_diff = norm_diff
        self.norm_constant = norm_constant
        self.normalization_factor = normalization_factor
        self.aggregation_method = aggregation_method

        for i in range(0, n_layers):
            self.add_module("gcl_%d" % i, GCL(self.hidden_nf, self.hidden_nf, self.hidden_nf, edges_in_d=edge_feat_nf+2,
                                              activation=activation, attention=attention,
                                              normalization_factor=self.normalization_factor,
                                              aggregation_method=self.aggregation_method,
                                              bidirectional=bidirectional))
        self.add_module("gcl_equiv", EquivariantUpdate(hidden_nf, edges_in_d=edge_feat_nf+2, activation=activation, tanh=tanh,
                                                       coords_range=self.coords_range_layer,
                                                       normalization_factor=self.normalization_factor,
                                                       aggregation_method=self.aggregation_method,
                                                       bidirectional=bidirectional))
        if torch.cuda.is_available():
            self.to(self.device)
        else:
            self.to('cpu')

    def forward(self, h, x, edge_index, edge_attr, node_mask=None, edge_mask=None):
        distances, coord_diff = coord2diff(x, edge_index, self.norm_constant)
        edge_attr = torch.cat([distances, edge_attr], dim=1)
        
        for i in range(0, self.n_layers):
            h, edge_feat, att_logits = self._modules["gcl_%d" % i](h, edge_index, edge_attr=edge_attr, node_mask=node_mask, edge_mask=edge_mask)
        
        x = self._modules["gcl_equiv"](
            h, x,
            edge_index=edge_index,
            coord_diff=coord_diff,
            edge_attr=edge_attr,
            att_logits=att_logits,
            node_mask=node_mask,
            edge_mask=edge_mask,
        )

        if node_mask is not None:
            h = h * node_mask

        return h, x, edge_feat

class EGNN(nn.Module):
    def __init__(self, in_node_nf, hidden_nf, device='cpu', activation=nn.SiLU(), 
                 n_layers=3, attention=False, node_attr_nf=0, edge_feat_nf=2,
                 norm_diff=True, out_node_nf=None, tanh=False, coords_range=15, norm_constant=1, inv_sublayers=2,
                 normalization_factor=100, aggregation_method='sum', bidirectional=False):
        super(EGNN, self).__init__()
        if out_node_nf is None:
            out_node_nf = in_node_nf
        self.node_attr_nf = node_attr_nf
        self.hidden_nf = hidden_nf
        self.device = device
        self.n_layers = n_layers
        self.coords_range_layer = float(coords_range/n_layers)
        self.norm_diff = norm_diff
        self.normalization_factor = normalization_factor
        self.aggregation_method = aggregation_method

        # Add node type embedding
        self.node_type_embedding = nn.Embedding(2, hidden_nf)  # 2 types: movable and fixed
        
        self.embedding = nn.Linear(in_node_nf + node_attr_nf + hidden_nf, self.hidden_nf)  # +hidden_nf for type embedding
        self.embedding_out = nn.Linear(self.hidden_nf, out_node_nf)
        for i in range(0, n_layers):
            self.add_module("e_block_%d" % i, EquivariantBlock(hidden_nf, edge_feat_nf=edge_feat_nf, device=device,
                                                               activation=activation, n_layers=inv_sublayers,
                                                               attention=attention, norm_diff=norm_diff, tanh=tanh,
                                                               coords_range=coords_range, norm_constant=norm_constant,
                                                               normalization_factor=self.normalization_factor,
                                                               aggregation_method=self.aggregation_method,
                                                               bidirectional=bidirectional))
        if torch.cuda.is_available():
            self.to(self.device)
        else:
            self.to('cpu')

    def forward(self, h, x, edge_index, edge_attr, node_attr=None, node_mask=None, sample_mask=None, edge_mask=None):
        distances, _ = coord2diff(x, edge_index)
        edge_attr = torch.cat([distances, edge_attr], dim=1)

        if self.node_attr_nf > 0:
            # print('node_attr.shape', node_attr.shape)
            # print('h.shape', h.shape)
            h = torch.cat([h, node_attr], dim=1)
            
        # Add node type embedding using sample_mask
        if sample_mask is not None:
            node_types = sample_mask.squeeze(-1).long()  # Convert to long for embedding
            type_embedding = self.node_type_embedding(node_types)
            h = torch.cat([h, type_embedding], dim=1)

        h = self.embedding(h)
        for i in range(0, self.n_layers):
            h, x, edge_feat = self._modules["e_block_%d" % i](
                h, x, edge_index, edge_attr,
                node_mask=node_mask,
                edge_mask=edge_mask,
            )

        h = self.embedding_out(h)
        if node_mask is not None:
            h = h * node_mask
        return h, x, edge_feat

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

class Dynamics(nn.Module):
    def __init__(
            self, n_dims, in_node_nf, hidden_nf, node_attr_nf, device='cpu', activation=nn.SiLU(), edge_feat_nf=2,
            n_layers=4, attention=False, condition_time=True, tanh=False, norm_constant=0, inv_sublayers=2,
            normalization_factor=100, aggregation_method='sum', model='egnn_dynamics',
            normalization=None, centering=False, graph_type='FC',
            bidirectional=False,
    ):
        super().__init__()
        self.device = device
        self.n_dims = n_dims
        self.condition_time = condition_time
        self.model = model
        self.centering = centering
        self.graph_type = graph_type
        self.node_attr_nf = node_attr_nf
        self.edge_feat_nf = edge_feat_nf
        in_node_nf = in_node_nf + condition_time

        self.dynamics = EGNN(
            in_node_nf=in_node_nf,
            hidden_nf=hidden_nf, device=device,
            activation=activation,
            n_layers=n_layers,
            attention=attention,
            node_attr_nf=node_attr_nf,
            edge_feat_nf=edge_feat_nf,
            tanh=tanh,
            norm_constant=norm_constant,
            inv_sublayers=inv_sublayers,
            normalization_factor=normalization_factor,
            aggregation_method=aggregation_method,
            bidirectional=bidirectional,
        )

        self.edge_cache = {}

    def forward(self, t, xh, edge_index, edge_attr, node_attr=None, node_mask=None, sample_mask=None, edge_mask=None):
        """
        - t: (B)
        - xh: (B, N, D), where D = 3 + nf
        - node_mask: (B, N, 1)
        - edge_mask: (B*N*N, 1)
        """

        assert self.graph_type == 'FC'

        # print('t.shape', t.shape)
        # print('xh.shape', xh.shape)
        # print('node_mask.shape', node_mask.shape)
        # print('node_attr.shape', node_attr.shape)
        # print('sample_mask.shape', sample_mask.shape)
        # print('edge_mask.shape', edge_mask.shape)
        # print('edge_attr.shape', edge_attr.shape)

        bs, n_nodes = xh.shape[0], xh.shape[1]

        node_mask = node_mask.view(-1, 1)  # (B*N, 1)
        # print('node_mask.shape', node_mask.shape)
        # print('node_attr.shape', node_attr.shape)
        node_attr = node_attr.view(bs*n_nodes, -1)  # (B*N, node_attr_nf)
        sample_mask = sample_mask.view(-1, 1)  # (B*N, 1)
        edge_mask = edge_mask.view(-1, 1)  # (B*N_EDGES, 1)
        edge_attr = edge_attr.view(-1, self.edge_feat_nf)  # (B*N_EDGES, edge_feat_nf)

        # Reshaping node features & adding time feature
        xh = xh.view(bs * n_nodes, -1).clone() * node_mask  # (B*N, D)
        x = xh[:, :self.n_dims].clone()  # (B*N, 3)
        h = xh[:, self.n_dims:].clone()  # (B*N, nf)
        if self.condition_time:
            if np.prod(t.size()) == 1:
                # t is the same for all elements in batch.
                h_time = torch.empty_like(h[:, 0:1]).fill_(t.item())
            else:
                # t is different over the batch dimension.
                h_time = t.view(bs, 1).repeat(1, n_nodes)
                h_time = h_time.view(bs * n_nodes, 1)
            h = torch.cat([h, h_time], dim=1)  # (B*N, nf+1)

        # add offsets to edge index ofbatch 2, 3, ...
        edge_index = edge_index.reshape(bs, -1, 2)  # Ensure shape is (batch_size, n_edges, 2)
        # Calculate fixed node offsets for each graph in the batch
        node_offsets = torch.arange(0, bs * n_nodes, n_nodes, device=edge_index.device, dtype=torch.long)
        # Add offsets to edge indices directly using broadcasting
        edge_index = edge_index + node_offsets.view(-1, 1, 1)
        # Reshape and transpose to (2, batch_size*n_edges)
        edge_index = edge_index.reshape(-1, 2).t()

        # Forward EGNN
        # Output: h_final (B*N, nf), x_final (B*N, 3), vel (B*N, 3)
        h_final, x_final, edge_feat_final = self.dynamics(
            h,
            x,
            edge_index=edge_index,
                         edge_attr=edge_attr,
             node_attr=node_attr,
             node_mask=node_mask,
             sample_mask=sample_mask,
             edge_mask=edge_mask
        )
        # vel = (x_final - x) * node_mask  # This masking operation is redundant but just in case
        # [Jian Wang @ 2025-06-12]
        # Here the output has been changed to be the velocity of the nodes
        vel = x_final * node_mask

        # Slice off last dimension which represented time.
        if self.condition_time:
            h_final = h_final[:, :-1]

        vel = vel.view(bs, n_nodes, -1)  # (B, N, 3)
        h_final = h_final.view(bs, n_nodes, -1)  # (B, N, D)
        node_mask = node_mask.view(bs, n_nodes, 1)  # (B, N, 1)

        # print(vel)
        # print(h_final)

        if torch.any(torch.isnan(vel)) or torch.any(torch.isnan(h_final)):
            raise utils.FoundNaNException(vel, h_final)

        if self.centering:
            vel = utils.remove_mean_with_mask(vel, node_mask)

        return torch.cat([vel, h_final], dim=2), edge_feat_final
