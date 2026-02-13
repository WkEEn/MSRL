import warnings

import torch

from utils import adj_values_one, normalize, remove_self_loop, sparse_tensor_add_self_loop

warnings.simplefilter('ignore')


def preprocess_adjs(adj1, adj2):
    adj1 = adj1.to_sparse().coalesce()
    adj2 = adj2.to_sparse().coalesce()
    adjs = [adj1, adj2]
    adjs = remove_self_loop(adjs)
    adjs = [sparse_tensor_add_self_loop(adj) for adj in adjs]
    adjs = [adj_values_one(adj).coalesce().to_dense() for adj in adjs]
    adjs = [normalize(adj, mode='sym') for adj in adjs]
    return adjs


def load_mine():
    pretrain_data_path = '/share/home/wukun/workplace/EXP/GSL/PGGCL/graph_data/2omic_features_graph_data/fpkm_uq_unstranded_log_transformed/hallmarks_signatures/tcga_pan_cancer_train_7k.pth'
    pretrain_data = torch.load(pretrain_data_path)
    omic_sizes = pretrain_data['omic_sizes']

    pretrain_omic = pretrain_data['rna_features']
    pretrain_omic_adjs = pretrain_data['rna_adj']
    pretrain_image = pretrain_data['slide_features']
    pretrain_image_adjs = pretrain_data['slide_adj']
    adjs_pretrain = preprocess_adjs(pretrain_omic_adjs, pretrain_image_adjs)

    pretrain_features = [pretrain_omic, pretrain_image]

    return (
        pretrain_features,
        pretrain_image.shape[1],
        adjs_pretrain,
        omic_sizes,
    )


def load_data(args):
    if args.dataset != 'mine':
        raise ValueError("This lightweight pre_training package only supports dataset='mine'.")
    return load_mine()