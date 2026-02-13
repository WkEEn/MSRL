import dgl
import torch
import torch.nn as nn
import torch.nn.functional as F

from layers import Attentive
from utils import (
    apply_non_linearity,
    cal_similarity_graph,
    knn_fast,
    normalize,
    symmetrize,
    top_k,
)


class ATT_learner(nn.Module):
    def __init__(self, nlayers, isize, k, i, dropedge_rate, sparse, act):
        super().__init__()

        self.layers = nn.ModuleList([Attentive(isize) for _ in range(nlayers)])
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
                h = F.relu(h) if self.act == 'relu' else torch.tanh(h)
        return h

    def forward(self, features):
        return self.internal_forward(features)

    def graph_process(self, embeddings):
        if self.sparse:
            rows, cols, values = knn_fast(embeddings, self.k, 1000)
            rows_ = torch.cat((rows, cols))
            cols_ = torch.cat((cols, rows))
            values_ = torch.cat((values, values))
            values_ = apply_non_linearity(values_, self.non_linearity, self.i)
            values_ = F.dropout(values_, p=self.dropedge_rate, training=self.training)
            learned_adj = dgl.graph((rows_, cols_), num_nodes=embeddings.shape[0], device=embeddings.device)
            learned_adj.edata['w'] = values_
            return learned_adj

        embeddings = F.normalize(embeddings, dim=1, p=2)
        similarities = cal_similarity_graph(embeddings)
        similarities = top_k(similarities, self.k + 1)
        similarities = symmetrize(similarities)
        similarities = apply_non_linearity(similarities, self.non_linearity, self.i)

        learned_adj = normalize(similarities, 'sym')
        learned_adj = F.dropout(learned_adj, p=self.dropedge_rate, training=self.training)
        return learned_adj