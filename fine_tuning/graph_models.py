import dgl
import torch
import torch.nn as nn

from model_utils import *
import torch.nn.functional as F
import math

class Attentive(nn.Module):
    def __init__(self, isize):
        super(Attentive, self).__init__()
        self.w = nn.Parameter(torch.ones(isize))

    def forward(self, x):
        return x @ torch.diag(self.w)

def sim_knn_adj_matrix(features, k):
    # features: (num_nodes, num_features)
    features = F.normalize(features, p=2, dim=1)
    similarity = torch.matmul(features, features.t())  # (num_nodes, num_nodes)
    num_nodes = features.shape[0]

    # Exclude self-similarity by setting diagonal to -inf
    mask = torch.eye(num_nodes, device=features.device).bool()
    similarity.masked_fill_(mask, float('-inf'))

    _, indices = torch.topk(similarity, k, dim=1)

    # Build adjacency matrix
    rows = torch.arange(num_nodes, device=features.device).unsqueeze(1).repeat(1, k).reshape(-1)
    cols = indices.reshape(-1)
    values = similarity[rows, cols]
    # Build dense adjacency matrix
    adj = torch.zeros((num_nodes, num_nodes), device=features.device)
    adj[rows, cols] = values

    return adj

def eu_knn_adj_matrix(features, k):
    # features: (num_nodes, num_features)
    features = F.normalize(features, p=2, dim=1)
    distances = torch.cdist(features, features, p=2)  # (num_nodes, num_nodes)
    similarity = -distances  # Convert distances to similarity (negative distance)
    num_nodes = features.shape[0]

    # Exclude self-similarity by setting diagonal to -inf
    mask = torch.eye(num_nodes, device=features.device).bool()
    similarity.masked_fill_(mask, float('-inf'))

    _, indices = torch.topk(similarity, k, dim=1)

    # Build adjacency matrix
    rows = torch.arange(num_nodes, device=features.device).unsqueeze(1).repeat(1, k).reshape(-1)
    cols = indices.reshape(-1)
    values = similarity[rows, cols]
    # Build dense adjacency matrix
    adj = torch.zeros((num_nodes, num_nodes), device=features.device)
    adj[rows, cols] = values

    return adj


class ATT_learner(nn.Module):
    def __init__(self, nlayers, isize, k, i, dropedge_rate, sparse, act):
        super(ATT_learner, self).__init__()

        self.layers = nn.ModuleList()
        for _ in range(nlayers):
            self.layers.append(Attentive(isize))

        self.k = k
        self.non_linearity = 'relu'
        self.i = i
        self.sparse = sparse
        self.act = act
        self.dropedge_rate = dropedge_rate

    def internal_forward(self, h):
        for i, layer in enumerate(self.layers):
            h = layer(h)
            if i != (len(self.layers) - 1):
                if self.act == "relu":
                    h = F.relu(h)
                elif self.act == "tanh":
                    h = F.tanh(h)

        return h

    def forward(self, features):
        embeddings = self.internal_forward(features)

        return embeddings

    def graph_process(self, embeddings):
        if self.sparse:
            rows, cols, values = knn_fast(embeddings, self.k, 1000)
            rows_ = torch.cat((rows, cols))
            cols_ = torch.cat((cols, rows))
            values_ = torch.cat((values, values))
            values_ = apply_non_linearity(values_, self.non_linearity, self.i)
            values_ = F.dropout(values_, p=self.dropedge_rate, training=self.training)
            learned_adj = dgl.graph((rows_, cols_), num_nodes=embeddings.shape[0], device='cuda')
            learned_adj.edata['w'] = values_
            return learned_adj
        else:
            embeddings = F.normalize(embeddings, dim=1, p=2)
            similarities = cal_similarity_graph(embeddings)
            similarities = top_k(similarities, self.k + 1)
            similarities = symmetrize(similarities)
            similarities = apply_non_linearity(similarities, self.non_linearity, self.i)

            learned_adj = normalize(similarities, 'sym')
            learned_adj = F.dropout(learned_adj, p=self.dropedge_rate, training=self.training)

            return learned_adj




import dgl.function as fn
import torch
import torch.nn as nn

EOS = 1e-10

class GCNConv_dense(nn.Module):
    def __init__(self, input_size, output_size):
        super(GCNConv_dense, self).__init__()
        self.linear = nn.Linear(input_size, output_size)

    def init_para(self):
        self.linear.reset_parameters()

    def forward(self, input, A, sparse=False):
        hidden = self.linear(input)
        if sparse:
            output = torch.sparse.mm(A, hidden)
        else:
            output = torch.matmul(A, hidden)
        return output


class GCNConv_dgl(nn.Module):
    def __init__(self, input_size, output_size):
        super(GCNConv_dgl, self).__init__()
        self.linear = nn.Linear(input_size, output_size)

    def forward(self, x, g):
        with g.local_scope():
            g.ndata['h'] = self.linear(x)
            g.update_all(fn.u_mul_e('h', 'w', 'm'), fn.sum(msg='m', out='h'))
            return g.ndata['h']
        

class GraphEncoder(nn.Module):
    def __init__(self, nlayers, in_dim, hidden_dim, emb_dim, dropout, sparse):

        super(GraphEncoder, self).__init__()
        self.dropout = dropout
        self.gnn_encoder_layers = nn.ModuleList()
        self.act = nn.ReLU()

        if sparse:
            self.gnn_encoder_layers.append(GCNConv_dgl(in_dim, hidden_dim))
            for _ in range(nlayers - 2):
                self.gnn_encoder_layers.append(GCNConv_dgl(hidden_dim, hidden_dim))
            self.gnn_encoder_layers.append(GCNConv_dgl(hidden_dim, emb_dim))
        else:
            self.gnn_encoder_layers.append(GCNConv_dense(in_dim, hidden_dim))
            for _ in range(nlayers - 2):
                self.gnn_encoder_layers.append(GCNConv_dense(hidden_dim, hidden_dim))
            self.gnn_encoder_layers.append(GCNConv_dense(hidden_dim, emb_dim))
        self.sparse = sparse

    def forward(self, x, Adj):

        x = F.dropout(x, p=self.dropout, training=self.training)
        for conv in self.gnn_encoder_layers[:-1]:
            x = conv(x, Adj)
            x = self.act(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.gnn_encoder_layers[-1](x, Adj)
        return x
