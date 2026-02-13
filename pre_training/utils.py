import torch
import torch.nn.functional as F
import dgl

EOS = 1e-10


def apply_non_linearity(tensor, non_linearity, i):
    if non_linearity == 'elu':
        return F.elu(tensor * i - i) + 1
    if non_linearity == 'relu':
        return F.relu(tensor)
    if non_linearity == 'none':
        return tensor
    raise NameError('Unsupported non-linearity')


def split_batch(init_list, batch_size):
    groups = zip(*(iter(init_list),) * batch_size)
    end_list = [list(i) for i in groups]
    count = len(init_list) % batch_size
    if count != 0:
        end_list.append(init_list[-count:])
    return end_list


def normalize(adj, mode, sparse=False):
    if not sparse:
        if mode == 'sym':
            inv_sqrt_degree = 1.0 / (torch.sqrt(adj.sum(dim=1, keepdim=False)) + EOS)
            return inv_sqrt_degree[:, None] * adj * inv_sqrt_degree[None, :]
        if mode == 'row':
            inv_degree = 1.0 / (adj.sum(dim=1, keepdim=False) + EOS)
            return inv_degree[:, None] * adj
        raise ValueError('wrong norm mode')

    adj = adj.coalesce()
    if mode == 'sym':
        inv_sqrt_degree = 1.0 / (torch.sqrt(torch.sparse.sum(adj, dim=1).values()) + EOS)
        d_value = inv_sqrt_degree[adj.indices()[0]] * inv_sqrt_degree[adj.indices()[1]]
    elif mode == 'row':
        inv_degree = 1.0 / (torch.sparse.sum(adj, dim=1).values() + EOS)
        d_value = inv_degree[adj.indices()[0]]
    else:
        raise ValueError('wrong norm mode')

    new_values = adj.values() * d_value
    return torch.sparse.FloatTensor(adj.indices(), new_values, adj.size()).coalesce()


def symmetrize(adj):
    return (adj + adj.T) / 2


def cal_similarity_graph(node_embeddings):
    similarity_graph = torch.mm(node_embeddings, node_embeddings.t())
    similarity_graph.fill_diagonal_(0)
    return similarity_graph


def top_k(raw_graph, k):
    _, indices = raw_graph.topk(k=int(k), dim=-1)
    mask = torch.zeros(raw_graph.shape, device=raw_graph.device)
    mask[torch.arange(raw_graph.shape[0], device=raw_graph.device).view(-1, 1), indices] = 1.0
    mask.requires_grad = False
    return raw_graph * mask


def knn_fast(x, k, b):
    x = F.normalize(x, dim=1, p=2)
    index = 0
    values = torch.zeros(x.shape[0] * (k + 1), device=x.device)
    rows = torch.zeros(x.shape[0] * (k + 1), device=x.device)
    cols = torch.zeros(x.shape[0] * (k + 1), device=x.device)
    norm_row = torch.zeros(x.shape[0], device=x.device)
    norm_col = torch.zeros(x.shape[0], device=x.device)

    while index < x.shape[0]:
        end = min(index + b, x.shape[0])
        sub_tensor = x[index:index + b]
        similarities = torch.mm(sub_tensor, x.t())
        vals, inds = similarities.topk(k=k + 1, dim=-1)
        values[index * (k + 1):end * (k + 1)] = vals.reshape(-1)
        cols[index * (k + 1):end * (k + 1)] = inds.reshape(-1)
        rows[index * (k + 1):end * (k + 1)] = torch.arange(index, end, device=x.device).view(-1, 1).repeat(1, k + 1).reshape(-1)
        norm_row[index:end] = torch.sum(vals, dim=1)
        norm_col.index_add_(-1, inds.reshape(-1), vals.reshape(-1))
        index += b

    norm = norm_row + norm_col
    rows = rows.long()
    cols = cols.long()
    values *= torch.pow(norm[rows], -0.5) * torch.pow(norm[cols], -0.5)
    return rows, cols, values


def torch_sparse_to_dgl_graph(torch_sparse_mx):
    torch_sparse_mx = torch_sparse_mx.coalesce()
    indices = torch_sparse_mx.indices()
    values = torch_sparse_mx.values()
    rows_, cols_ = indices[0, :], indices[1, :]
    dgl_graph = dgl.graph((rows_, cols_), num_nodes=torch_sparse_mx.shape[0], device=values.device)
    dgl_graph.edata['w'] = values.detach()
    return dgl_graph


def remove_self_loop(adjs):
    adjs_ = []
    for adj in adjs:
        adj = adj.coalesce()
        non_diag_index = torch.nonzero(adj.indices()[0] != adj.indices()[1]).flatten()
        adj = torch.sparse.FloatTensor(
            adj.indices()[:, non_diag_index],
            adj.values()[non_diag_index],
            adj.shape,
        ).coalesce()
        adjs_.append(adj)
    return adjs_


def get_sparse_diag(adj):
    adj = adj.coalesce()
    diag_index = torch.nonzero(adj.indices()[0] == adj.indices()[1]).flatten()
    values = adj.values()[diag_index]
    indices = adj.indices()[:, diag_index]
    return indices, values


def sparse_tensor_add_self_loop(adj):
    adj = adj.coalesce()
    node_num = adj.shape[0]
    index = torch.stack((torch.arange(node_num, device=adj.device), torch.arange(node_num, device=adj.device)), dim=0)
    values = torch.ones(node_num, device=adj.device)

    adj_new = torch.sparse.FloatTensor(
        torch.cat((index, adj.indices()), dim=1),
        torch.cat((values, adj.values()), dim=0),
        adj.shape,
    )
    return adj_new.coalesce()


def adj_values_one(adj):
    adj = adj.coalesce()
    index = adj.indices()
    return torch.sparse.FloatTensor(index, torch.ones(len(index[0]), device=adj.device), adj.shape).coalesce()