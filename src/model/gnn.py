from __future__ import annotations

import torch
import torch.nn.functional as F
import torch.nn as nn

try:
    from torch_geometric.nn import GCNConv, TransformerConv, GATConv, GATv2Conv
    HAS_PYG_NN = True
except ImportError:
    HAS_PYG_NN = False
    GCNConv = None
    TransformerConv = None
    GATConv = None
    GATv2Conv = None


class _FallbackGATv2Conv(nn.Module):
    """Exact GATv2Conv fallback in pure PyTorch used ONLY when torch_geometric is unavailable."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        heads: int = 4,
        concat: bool = True,
        edge_dim: int | None = None,
        dropout: float = 0.0,
        add_self_loops: bool = True,
        negative_slope: float = 0.2,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.concat = concat
        self.edge_dim = edge_dim
        self.dropout = dropout
        self.add_self_loops = add_self_loops
        self.negative_slope = negative_slope

        self.lin_l = nn.Linear(in_channels, heads * out_channels, bias=True)
        self.lin_r = nn.Linear(in_channels, heads * out_channels, bias=True)
        self.lin_edge = nn.Linear(edge_dim, heads * out_channels, bias=False) if edge_dim is not None else None
        self.att = nn.Parameter(torch.empty(1, heads, out_channels))
        nn.init.xavier_uniform_(self.att)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor | None = None) -> torch.Tensor:
        num_nodes = x.size(0)
        if num_nodes == 0:
            out_dim = self.heads * self.out_channels if self.concat else self.out_channels
            return x.new_zeros((0, out_dim))

        src = edge_index[0].long()
        dst = edge_index[1].long()
        e_attr = edge_attr

        if self.add_self_loops:
            loop_idx = torch.arange(num_nodes, device=x.device, dtype=torch.long)
            loop_edges = torch.stack([loop_idx, loop_idx], dim=0)
            src = torch.cat([src, loop_edges[0]], dim=0)
            dst = torch.cat([dst, loop_edges[1]], dim=0)
            if self.lin_edge is not None:
                if e_attr is None or e_attr.numel() == 0:
                    e_attr = x.new_zeros((src.numel(), self.edge_dim))
                else:
                    e_attr = torch.cat([e_attr, e_attr.new_zeros((num_nodes, e_attr.size(-1)))], dim=0)

        h_l = self.lin_l(x).view(num_nodes, self.heads, self.out_channels)
        h_r = self.lin_r(x).view(num_nodes, self.heads, self.out_channels)

        if src.numel() == 0:
            out = h_r
            return out.reshape(num_nodes, self.heads * self.out_channels) if self.concat else out.mean(dim=1)

        pair = h_l[dst] + h_r[src]
        if self.lin_edge is not None and e_attr is not None:
            pair = pair + self.lin_edge(e_attr).view(-1, self.heads, self.out_channels)
        alpha = (F.leaky_relu(pair, negative_slope=self.negative_slope) * self.att).sum(dim=-1)  # [E, H]

        # Stable segmented softmax over destination nodes
        max_per_dst = alpha.new_full((num_nodes, self.heads), float("-inf"))
        max_per_dst.scatter_reduce_(
            0,
            dst.unsqueeze(-1).expand(-1, self.heads),
            alpha,
            reduce="amax",
            include_self=True,
        )
        max_per_dst = torch.where(torch.isfinite(max_per_dst), max_per_dst, torch.zeros_like(max_per_dst))
        exp_alpha = torch.exp(alpha - max_per_dst[dst])
        denom = alpha.new_zeros((num_nodes, self.heads))
        denom.index_add_(0, dst, exp_alpha)
        alpha_norm = exp_alpha / denom[dst].clamp(min=1e-12)
        alpha_norm = F.dropout(alpha_norm, p=self.dropout, training=self.training)

        msg = h_r[src] * alpha_norm.unsqueeze(-1)  # [E, H, D]
        out = x.new_zeros((num_nodes, self.heads, self.out_channels))
        out.index_add_(0, dst, msg)
        if self.concat:
            return out.reshape(num_nodes, self.heads * self.out_channels)
        return out.mean(dim=1)


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers):
        super(MLP, self).__init__()
        self.layers = nn.ModuleList()
        self.layers.append(nn.Linear(input_dim, 2 * hidden_dim))
        # Hidden layers
        for _ in range(num_layers - 2):
            self.layers.append(nn.Linear(2 * hidden_dim, 2 * hidden_dim))
        # Output a scalar
        self.layers.append(nn.Linear(2 * hidden_dim, 1))

    def forward(self, x):
        for layer in self.layers[:-1]:
            x = F.relu(layer(x))
        x = self.layers[-1](x)
        return x


class GAT(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, dropout, mlp_layers=3, num_heads=4, operator="euclidean"):
        super(GAT, self).__init__()
        self.operator = operator
        self.convs = nn.ModuleList()
        self.convs.append(GATConv(in_channels, hidden_channels, heads=num_heads, concat=False))
        self.bns = nn.ModuleList()
        self.bns.append(nn.BatchNorm1d(hidden_channels))
        for _ in range(num_layers - 2):
            self.convs.append(GATConv(hidden_channels, hidden_channels, heads=num_heads, concat=False))
            self.bns.append(nn.BatchNorm1d(hidden_channels))
        self.convs.append(GATConv(hidden_channels, out_channels, heads=num_heads, concat=False))
        self.dropout = dropout

        # Define two MLPs, one for node features and one for edge attributes
        self.mlp_x = MLP(in_channels, hidden_channels, mlp_layers)
        self.mlp_edge_attr = MLP(in_channels, hidden_channels, mlp_layers)

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()
        self.mlp_x.apply(self.reset_weights)
        self.mlp_edge_attr.apply(self.reset_weights)

    def reset_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.constant_(m.bias, 0)

    def euclidean_distance(self, x, y):
        return torch.sqrt((x - y) ** 2 + 1e-8)

    def manhattan_distance(self, x, y):
        return torch.abs(x - y)

    def element_distance(self, x, y):
        return x - y

    def forward(self, x, edge_index, question_node, edge_attr, question_edge):
        if self.operator == "euclidean":
            x_dist = self.euclidean_distance(x, question_node)
        elif self.operator == "manhattan":
            x_dist = self.manhattan_distance(x, question_node)
        elif self.operator == "element":
            x_dist = self.element_distance(x, question_node)
        else:
            raise ValueError("Choose from 'euclidean', 'manhattan' and 'element'.")
        x_weights = self.mlp_x(x_dist).sigmoid()
        x = x * x_weights

        has_edge_attr = edge_attr is not None and edge_attr.numel() > 0 and torch.any(edge_attr)
        if has_edge_attr:
            if edge_attr.dim() == 3:
                edge_attr = edge_attr.view(-1, edge_attr.size(2))

            if self.operator == "euclidean":
                edge_dist = self.euclidean_distance(edge_attr, question_edge)
            elif self.operator == "manhattan":
                edge_dist = self.manhattan_distance(edge_attr, question_edge)
            elif self.operator == "element":
                edge_dist = self.element_distance(edge_attr, question_edge)
            else:
                raise ValueError("Choose from 'euclidean', 'manhattan' and 'element'.")
            edge_weights = self.mlp_edge_attr(edge_dist).sigmoid()
            edge_weights = edge_weights.view(*edge_attr.shape[:-1], 1)
            edge_attr = edge_attr * edge_weights

            if edge_attr.dim() > 2:
                edge_attr = edge_attr.view(2, -1, edge_attr.size(-1))

        if not has_edge_attr:
            for i, conv in enumerate(self.convs[:-1]):
                x = conv(x, edge_index=edge_index)
                if x.size(0) > 1 or not self.training:
                    x = self.bns[i](x)
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
            x = self.convs[-1](x, edge_index=edge_index)
        else:
            for i, conv in enumerate(self.convs[:-1]):
                x = conv(x, edge_index=edge_index, edge_attr=edge_attr)
                if x.size(0) > 1 or not self.training:
                    x = self.bns[i](x)
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
            x = self.convs[-1](x, edge_index=edge_index, edge_attr=edge_attr)
        return x, edge_attr


class GraphTransformer(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, dropout, mlp_layers=3, num_heads=-1, operator="euclidean"):
        super(GraphTransformer, self).__init__()
        self.operator = operator
        self.convs = torch.nn.ModuleList()
        self.convs.append(TransformerConv(in_channels=in_channels, out_channels=hidden_channels // num_heads, heads=num_heads, dropout=dropout))
        self.bns = torch.nn.ModuleList()
        self.bns.append(torch.nn.BatchNorm1d(hidden_channels))
        for _ in range(num_layers - 2):
            self.convs.append(TransformerConv(in_channels=hidden_channels, out_channels=hidden_channels // num_heads, heads=num_heads, dropout=dropout))
            self.bns.append(torch.nn.BatchNorm1d(hidden_channels))
        self.convs.append(TransformerConv(in_channels=hidden_channels, out_channels=out_channels // num_heads, heads=num_heads, dropout=dropout))
        self.dropout = dropout

        self.mlp_x = MLP(input_dim=in_channels * 2, hidden_dim=1024, num_layers=mlp_layers)
        self.mlp_edge_attr = MLP(input_dim=in_channels * 2, hidden_dim=1024, num_layers=mlp_layers)

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()
        self.mlp_x.apply(self.reset_weights)
        self.mlp_edge_attr.apply(self.reset_weights)

    def reset_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.constant_(m.bias, 0)

    def euclidean_distance(self, x, y):
        return torch.sqrt((x - y) ** 2 + 1e-8)

    def manhattan_distance(self, x, y):
        return torch.abs(x - y)

    def element_distance(self, x, y):
        return x - y

    def forward(self, x, edge_index, question_node, edge_attr, question_edge):
        if self.operator == "euclidean":
            x_dist = self.euclidean_distance(x, question_node)
        elif self.operator == "manhattan":
            x_dist = self.manhattan_distance(x, question_node)
        elif self.operator == "element":
            x_dist = self.element_distance(x, question_node)
        else:
            raise ValueError("Choose from 'euclidean', 'manhattan' and 'element'.")
        x_weights = self.mlp_x(x_dist).sigmoid()
        x = x * x_weights

        has_edge_attr = edge_attr is not None and edge_attr.numel() > 0 and torch.any(edge_attr)
        if has_edge_attr:
            if edge_attr.dim() == 3:
                edge_attr = edge_attr.view(-1, edge_attr.size(2))

            if self.operator == "euclidean":
                edge_dist = self.euclidean_distance(edge_attr, question_edge)
            elif self.operator == "manhattan":
                edge_dist = self.manhattan_distance(edge_attr, question_edge)
            elif self.operator == "element":
                edge_dist = self.element_distance(edge_attr, question_edge)
            else:
                raise ValueError("Choose from 'euclidean', 'manhattan' and 'element'.")
            edge_weights = self.mlp_edge_attr(edge_dist).sigmoid()
            edge_weights = edge_weights.view(*edge_attr.shape[:-1], 1)
            edge_attr = edge_attr * edge_weights

            if edge_attr.dim() > 2:
                edge_attr = edge_attr.view(2, -1, edge_attr.size(-1))

        if not has_edge_attr:
            for i, conv in enumerate(self.convs[:-1]):
                x = conv(x, edge_index=edge_index)
                if x.size(0) > 1 or not self.training:
                    x = self.bns[i](x)
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
            x = self.convs[-1](x, edge_index=edge_index)
        else:
            for i, conv in enumerate(self.convs[:-1]):
                x = conv(x, edge_index=edge_index, edge_attr=edge_attr)
                if x.size(0) > 1 or not self.training:
                    x = self.bns[i](x)
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
            x = self.convs[-1](x, edge_index=edge_index, edge_attr=edge_attr)
        return x, edge_attr


class GCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, dropout, mlp_layers=3, num_heads=-1, operator="euclidean"):
        super(GCN, self).__init__()
        self.operator = operator
        self.convs = torch.nn.ModuleList()
        self.convs.append(GCNConv(in_channels, hidden_channels))
        self.bns = torch.nn.ModuleList()
        self.bns.append(torch.nn.BatchNorm1d(hidden_channels))
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))
            self.bns.append(torch.nn.BatchNorm1d(hidden_channels))
        self.convs.append(GCNConv(hidden_channels, out_channels))
        self.dropout = dropout

        self.mlp_x = MLP(input_dim=in_channels * 2, hidden_dim=1024, num_layers=mlp_layers)
        self.mlp_edge_attr = MLP(input_dim=in_channels * 2, hidden_dim=1024, num_layers=mlp_layers)

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()
        self.mlp_x.apply(self.reset_weights)
        self.mlp_edge_attr.apply(self.reset_weights)

    def euclidean_distance(self, x, y):
        return torch.sqrt((x - y) ** 2 + 1e-8)

    def manhattan_distance(self, x, y):
        return torch.abs(x - y)

    def element_distance(self, x, y):
        return x - y

    def forward(self, x, adj_t, question_node, edge_attr, question_edge):
        if self.operator == "euclidean":
            x_dist = self.euclidean_distance(x, question_node)
        elif self.operator == "manhattan":
            x_dist = self.manhattan_distance(x, question_node)
        elif self.operator == "element":
            x_dist = self.element_distance(x, question_node)
        else:
            raise ValueError("Choose from 'euclidean', 'manhattan' and 'element'.")
        x_weights = self.mlp_x(x_dist).sigmoid()
        x *= x_weights

        if not torch.any(edge_attr):
            pass
        else:
            if edge_attr.dim() == 3:
                edge_attr = edge_attr.view(-1, edge_attr.size(2))

            if self.operator == "euclidean":
                edge_dist = self.euclidean_distance(edge_attr, question_edge)
            elif self.operator == "manhattan":
                edge_dist = self.manhattan_distance(edge_attr, question_edge)
            elif self.operator == "element":
                edge_dist = self.element_distance(edge_attr, question_edge)
            else:
                raise ValueError("Choose from 'euclidean', 'manhattan' and 'element'.")
            edge_weights = self.mlp_edge_attr(edge_dist).sigmoid()
            edge_weights = edge_weights.view(*edge_attr.shape[:-1], 1)
            edge_attr *= edge_weights

            if edge_attr.dim() > 2:
                edge_attr = edge_attr.view(2, -1, edge_attr.size(-1))

        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, adj_t)
            x = self.bns[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.convs[-1](x, adj_t)
        return x, edge_attr


class EdgeAwareGATv2(nn.Module):
    """Lean 2-layer Edge-Aware GATv2Conv encoder for RG-GRAG v2 (~1.2M params at d=256).

    Drops legacy 7M-param distance MLPs and Z-supernode; injects per-node question
    relevance via a single scalar cos(x_v, q_emb) feature and distinguishes observed
    UMLS MRREL edges (kind=0) from MedCPT semantic bridges (kind=1).
    """

    def __init__(
        self,
        in_channels: int = 768,
        hidden_channels: int = 256,
        out_channels: int = 256,
        num_layers: int = 2,
        dropout: float = 0.1,
        num_heads: int = 4,
        edge_dim: int = 768,
        num_edge_kinds: int = 2,
        **kwargs,
    ):
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1.")
        if hidden_channels % num_heads != 0:
            raise ValueError(f"hidden_channels ({hidden_channels}) must be divisible by num_heads ({num_heads}).")
        if out_channels % num_heads != 0:
            raise ValueError(f"out_channels ({out_channels}) must be divisible by num_heads ({num_heads}).")

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.dropout = dropout
        self.num_heads = num_heads
        self.edge_dim = edge_dim
        self.num_edge_kinds = num_edge_kinds

        self.node_in_proj = nn.Sequential(
            nn.Linear(in_channels + 1, hidden_channels),
            nn.LayerNorm(hidden_channels),
            nn.GELU(),
        )
        self.edge_kind_emb = nn.Embedding(num_edge_kinds, edge_dim)
        self.edge_in_proj = nn.Sequential(
            nn.Linear(edge_dim, hidden_channels),
            nn.LayerNorm(hidden_channels),
            nn.GELU(),
        )

        conv_cls = GATv2Conv if HAS_PYG_NN else _FallbackGATv2Conv
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for i in range(num_layers):
            is_last = i == num_layers - 1
            layer_out = out_channels if is_last else hidden_channels
            self.convs.append(
                conv_cls(
                    hidden_channels,
                    layer_out // num_heads,
                    heads=num_heads,
                    concat=True,
                    edge_dim=hidden_channels,
                    dropout=dropout,
                    add_self_loops=True,
                )
            )
            self.norms.append(nn.LayerNorm(layer_out))

        self.res_proj = nn.Identity() if hidden_channels == out_channels else nn.Linear(hidden_channels, out_channels)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor | None,
        batch: torch.Tensor | None,
        q_emb: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
        edge_kind: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_f = x.float()
        if x_f.size(0) == 0:
            return x_f.new_zeros((0, self.out_channels))

        q_f = q_emb.float()
        if q_f.dim() == 1:
            q_f = q_f.unsqueeze(0)
        if batch is None or batch.numel() == 0:
            q_node = q_f[0:1].expand(x_f.size(0), -1)
        else:
            q_node = q_f[batch.long()]

        cos_sim = F.cosine_similarity(x_f, q_node, dim=-1).unsqueeze(-1)
        h = self.node_in_proj(torch.cat([x_f, cos_sim], dim=-1))

        if edge_index is None or edge_index.numel() == 0:
            h = self.norms[-1](self.res_proj(h))
            return h

        ei = edge_index.long()
        num_edges = ei.size(1)
        if edge_attr is None or edge_attr.numel() == 0:
            e = h.new_zeros((num_edges, self.edge_dim))
        else:
            e = edge_attr.float()
        if edge_kind is not None and edge_kind.numel() > 0:
            e = e + self.edge_kind_emb(edge_kind.long().clamp(0, self.num_edge_kinds - 1))
        e_h = self.edge_in_proj(e)

        for i, conv in enumerate(self.convs):
            is_last = i == len(self.convs) - 1
            h_next = conv(h, ei, edge_attr=e_h)
            res = self.res_proj(h) if is_last else h
            h = self.norms[i](res + F.dropout(h_next, p=self.dropout, training=self.training))
            if not is_last:
                h = F.gelu(h)
        return h


load_gnn_model = {
    'gat': GAT,
    'trans': GraphTransformer,
    'gcn': GCN,
    'edge_gatv2': EdgeAwareGATv2,
}
