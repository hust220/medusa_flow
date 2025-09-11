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
        if node_sample_mask is None:
            node_sample_mask = node_mask
        if edge_sample_mask is None:
            edge_sample_mask = edge_mask

        # Add node type embedding using sample_mask
        node_types = node_sample_mask.squeeze(-1).long()  # Convert to long for embedding
        type_embedding = self.node_type_embedding(node_types)
        h = torch.cat([h, type_embedding], dim=1)

        if node_attr is not None:
            h = torch.cat([h, node_attr], dim=1)
        
        distances, _ = coord2diff(x, edge_index)
        edge_feat = torch.cat([distances, edge_feat], dim=1)

        if edge_attr is not None:
            edge_feat = torch.cat([edge_feat, edge_attr], dim=1)

        # (B*N, in_node_nf + node_attr_nf + hidden_nf) => (B*N, hidden_nf)
        h = self.node_embedding(h) 
        # (B*N_EDGES, in_edge_nf + edge_attr_nf + 1) => (B*N_EDGES, hidden_nf)
        edge_feat = self.edge_embedding(edge_feat)
        for i in range(0, self.n_layers):
            h, x, edge_feat = self._modules["e_block_%d" % i](
                h, x, edge_index, edge_feat,
                node_attr=node_attr,
                edge_attr=edge_attr,
                node_mask=node_mask,
                edge_mask=edge_mask
            )

        # (B*N, hidden_nf) => (B*N, out_node_nf)
        h = self.node_embedding_out(h)
        h = h * node_mask

        # (B*N_EDGES, hidden_nf) => (B*N_EDGES, out_edge_nf)
        edge_feat = self.edge_embedding_out(edge_feat)
        edge_feat = edge_feat * edge_mask

        return h, x, edge_feat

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
        if node_sample_mask is None:
            node_sample_mask = node_mask
        if edge_sample_mask is None:
            edge_sample_mask = edge_mask

        node_types = node_sample_mask.squeeze(-1).long()
        type_embedding = self.node_type_embedding(node_types)
        h = torch.cat([h, type_embedding], dim=1)

        if node_attr is not None:
            h = torch.cat([h, node_attr], dim=1)

        if edge_attr is not None:
            edge_feat = torch.cat([edge_feat, edge_attr], dim=1)

        h = self.node_embedding(h)
        edge_feat = self.edge_embedding(edge_feat)

        for i in range(0, self.n_layers):
            h, edge_feat, _ = self._modules["g_block_%d" % i](
                h,
                edge_index,
                edge_feat,
                node_attr=node_attr,
                edge_attr=edge_attr,
                node_mask=node_mask,
                edge_mask=edge_mask,
            )

        h = self.node_embedding_out(h)
        h = h * node_mask

        edge_feat = self.edge_embedding_out(edge_feat)
        edge_feat = edge_feat * edge_mask

        return h, edge_feat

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

class Dynamics3D(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()

        self.centering = kwargs['centering']
        self.egnn = EGNN(**kwargs)

    def forward(self, t, xh, edge_index, edge_feat, edge_attr=None, node_attr=None, node_mask=None, node_sample_mask=None, edge_mask=None, edge_sample_mask=None):
        bs, n_nodes = xh.shape[0], xh.shape[1]

        if node_attr is not None:
            node_attr = node_attr.view(bs*n_nodes, -1)  # (B*N, node_attr_nf)
        node_mask = node_mask.view(-1, 1)  # (B*N, 1)
        node_sample_mask = node_sample_mask.view(-1, 1)

        # Reshaping node features & adding time feature
        xh = xh.view(bs*n_nodes, -1).clone() * node_mask  # (B*N, D)
        x = xh[:, :3].clone()  # (B*N, 3)
        h = xh[:, 3:].clone()  # (B*N, nf)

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
        _, n_edges, _ = edge_index.shape
        # Calculate fixed node offsets for each graph in the batch
        node_offsets = torch.arange(0, bs * n_nodes, n_nodes, device=edge_index.device, dtype=torch.long)
        # Add offsets to edge indices directly using broadcasting
        edge_index = edge_index + node_offsets.view(-1, 1, 1)
        # Reshape and transpose to (2, batch_size*n_edges)
        edge_index = edge_index.reshape(-1, 2).t()

        edge_feat = edge_feat.view(bs*n_edges, -1)  # (B*N_EDGES, edge_feat_nf)
        edge_mask = edge_mask.view(bs*n_edges, 1)  # (B*N_EDGES, 1)
        edge_sample_mask = edge_sample_mask.view(bs*n_edges, 1)
        if edge_attr is not None:
            edge_attr = edge_attr.view(bs*n_edges, -1)  # (B*N_EDGES, edge_attr_nf)

        # Forward EGNN
        # Output: h_final (B*N, nf), x_final (B*N, 3), vel (B*N, 3)
        h_final, x_final, edge_feat_final = self.egnn(
            h, x, edge_index, edge_feat,
            node_mask=node_mask,
            edge_mask=edge_mask,
            edge_attr=edge_attr,
            node_attr=node_attr,
            node_sample_mask=node_sample_mask,
            edge_sample_mask=edge_sample_mask,
        )
        vel = x_final * node_mask

        vel = vel.view(bs, n_nodes, -1)  # (B, N, 3)
        h_final = h_final.view(bs, n_nodes, -1)  # (B, N, D)
        node_mask = node_mask.view(bs, n_nodes, 1)  # (B, N, 1)
        
        # Reshape edge_feat_final to (B, N_EDGES, edge_nf)
        edge_feat_final = edge_feat_final.view(bs, n_edges, -1)

        if torch.any(torch.isnan(vel)) or torch.any(torch.isnan(h_final)):
            raise utils.FoundNaNException(vel, h_final)

        if self.centering:
            vel = utils.remove_mean_with_mask(vel, node_mask)

        return torch.cat([vel, h_final], dim=2), edge_feat_final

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
    
class Dynamics2D(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()

        self.gnn = GNN(**kwargs)

    def forward(self, t, h, edge_index, edge_feat, edge_attr=None, node_attr=None, node_mask=None, node_sample_mask=None, edge_mask=None, edge_sample_mask=None):
        bs, n_nodes = h.shape[0], h.shape[1]

        if node_attr is not None:
            node_attr = node_attr.view(bs*n_nodes, -1)
        node_mask = node_mask.view(-1, 1)
        node_sample_mask = node_sample_mask.view(-1, 1)

        # Flatten node features
        h = h.view(bs*n_nodes, -1).clone() * node_mask

        # Time feature
        if np.prod(t.size()) == 1:
            h_time = torch.empty_like(h[:, 0:1]).fill_(t.item())
        else:
            h_time = t.view(bs, 1).repeat(1, n_nodes)
            h_time = h_time.view(bs * n_nodes, 1)
        h = torch.cat([h, h_time], dim=1)

        # Batch edge_index offsets
        edge_index = edge_index.reshape(bs, -1, 2)
        _, n_edges, _ = edge_index.shape
        node_offsets = torch.arange(0, bs * n_nodes, n_nodes, device=edge_index.device, dtype=torch.long)
        edge_index = edge_index + node_offsets.view(-1, 1, 1)
        edge_index = edge_index.reshape(-1, 2).t()

        edge_feat = edge_feat.view(bs*n_edges, -1)
        edge_mask = edge_mask.view(bs*n_edges, 1)
        edge_sample_mask = edge_sample_mask.view(bs*n_edges, 1)
        if edge_attr is not None:
            edge_attr = edge_attr.view(bs*n_edges, -1)

        # Forward GNN (no x)
        h_final, edge_feat_final = self.gnn(
            h, edge_index, edge_feat,
            node_mask=node_mask,
            edge_mask=edge_mask,
            edge_attr=edge_attr,
            node_attr=node_attr,
            node_sample_mask=node_sample_mask,
            edge_sample_mask=edge_sample_mask,
        )

        h_final = h_final.view(bs, n_nodes, -1)
        edge_feat_final = edge_feat_final.view(bs, n_edges, -1)

        return h_final, edge_feat_final
