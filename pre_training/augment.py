import copy

import torch
import torch.nn.functional as F

from utils import get_sparse_diag, remove_self_loop, torch_sparse_to_dgl_graph


def graph_augment(adjs_original, dropedge_rate, training, sparse):
    adjs_aug = []
    adjs = copy.deepcopy(adjs_original)

    if not sparse:
        adjs = [adj.to_sparse().coalesce() for adj in adjs]

    for i in range(len(adjs)):
        adj_aug = adjs[i]
        diag_indices, diag_value = get_sparse_diag(adj_aug)
        adj_aug = remove_self_loop([adj_aug])[0]
        value = F.dropout(adj_aug.values(), p=dropedge_rate, training=training)

        adj_aug = torch.sparse.FloatTensor(
            torch.cat((adj_aug.indices(), diag_indices), dim=1),
            torch.cat((value, diag_value), dim=0),
            adj_aug.shape,
        ).coalesce().to(adjs[i].device)
        adjs_aug.append(adj_aug)

    if sparse:
        adjs_aug = [torch_sparse_to_dgl_graph(a) for a in adjs_aug]
    else:
        adjs_aug = [adj.to_dense() for adj in adjs_aug]

    return adjs_aug