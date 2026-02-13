import copy
import os
import random

import numpy as np
import torch

from augment import graph_augment
from data_loader import load_data
from graph_learners import ATT_learner
from model_fused import Adaptor, GCL
from params import set_params
from utils import split_batch


args = set_params()


class Experiment:
    def __init__(self):
        super().__init__()
        self.training = False

    @staticmethod
    def setup_seed(seed):
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        np.random.seed(seed)
        random.seed(seed)

    def loss_gcl(self, model, specific_graph_learner, fused_graph_learner, features, adjs, optimizer_cl, optimizer_learner):
        optimizer_cl.zero_grad()
        optimizer_learner.zero_grad()

        learned_specific_adjs = []
        for i in range(len(adjs)):
            specific_adjs_embedding = specific_graph_learner[i](features[i])
            learned_specific_adj = specific_graph_learner[i].graph_process(specific_adjs_embedding)
            learned_specific_adjs.append(learned_specific_adj)

        fused_embedding = fused_graph_learner(torch.cat(features, dim=1))
        learned_fused_adj = fused_graph_learner.graph_process(fused_embedding)

        z_specific_adjs = [
            model(features[i], learned_specific_adjs[i], mode='omic' if i == 0 else 'path')
            for i in range(len(adjs))
        ]
        z_fused_adjs = model(fused_embedding, learned_fused_adj, mode='fused')

        adjs_aug = graph_augment(adjs, args.dropedge_rate, training=self.training, sparse=args.sparse)
        if args.sparse:
            for i in range(len(adjs)):
                adjs_aug[i].edata['w'] = adjs_aug[i].edata['w'].detach()
        else:
            adjs_aug = [a.detach() for a in adjs_aug]

        z_aug_adjs = [
            model(features[i], adjs_aug[i], mode='omic' if i == 0 else 'path')
            for i in range(len(adjs))
        ]

        if args.contrast_batch_size:
            node_idxs = list(range(features[0].shape[0]))
            random.shuffle(node_idxs)
            batches = split_batch(node_idxs, args.contrast_batch_size)
            loss = 0
            for batch in batches:
                weight = len(batch) / features[0].shape[0]
                loss += model.cal_loss(
                    [z[batch] for z in z_specific_adjs],
                    [z[batch] for z in z_aug_adjs],
                    [z[batch] for z in z_fused_adjs],
                )[-1] * weight
            loss_fused, loss_smi, loss_umi, loss_aug_fused = 0.0, 0.0, 0.0, 0.0
        else:
            loss_fused, loss_smi, loss_umi, loss_aug_fused, loss = model.cal_loss(
                z_specific_adjs,
                z_aug_adjs,
                z_fused_adjs,
            )

        loss.backward()
        optimizer_cl.step()
        optimizer_learner.step()

        return loss_fused, loss_smi, loss_umi, loss_aug_fused, loss

    def train(self, args):
        print(args)
        os.makedirs(args.save_path, exist_ok=True)
        torch.cuda.set_device(args.gpu)

        features_pt_original, nfeats, adjs_pt_original, omic_sizes = load_data(args)

        for trial in range(args.ntrials):
            self.setup_seed(trial)

            adjs_pt = copy.deepcopy(adjs_pt_original)
            features_pt = copy.deepcopy(features_pt_original)

            specific_graph_learner = [
                ATT_learner(2, nfeats, args.k, 6, args.dropedge_rate, args.sparse, args.activation_learner)
                for _ in range(len(adjs_pt))
            ]
            fused_graph_learner = ATT_learner(
                2,
                nfeats * len(adjs_pt),
                args.k,
                6,
                args.dropedge_rate,
                args.sparse,
                args.activation_learner,
            )
            omic_adaptor = Adaptor(omic_sizes)
            model = GCL(
                nlayers=args.nlayers,
                in_dim=nfeats,
                hidden_dim=args.hidden_dim,
                emb_dim=args.rep_dim,
                proj_dim=args.proj_dim,
                dropout=args.dropout,
                sparse=args.sparse,
                num_g=len(adjs_pt),
            )

            optimizer_cl = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.w_decay)
            optimizer_learner = torch.optim.Adam(
                [{'params': omic_adaptor.parameters()}]
                + [{'params': specific_graph_learner[i].parameters()} for i in range(len(adjs_pt))]
                + [{'params': fused_graph_learner.parameters()}],
                lr=args.lr,
                weight_decay=args.w_decay,
            )

            n_parameters = (
                sum(p.numel() for p in model.parameters() if p.requires_grad)
                + sum(p.numel() for p in specific_graph_learner[0].parameters() if p.requires_grad) * len(adjs_pt)
                + sum(p.numel() for p in fused_graph_learner.parameters() if p.requires_grad)
                + sum(p.numel() for p in omic_adaptor.parameters() if p.requires_grad)
            )
            print('number of requires_grad params (M): %.2f' % (n_parameters / 1.0e6))

            if torch.cuda.is_available():
                omic_adaptor = omic_adaptor.cuda()
                model = model.cuda()
                specific_graph_learner = [m.cuda() for m in specific_graph_learner]
                fused_graph_learner = fused_graph_learner.cuda()

                features_pt_path = features_pt[1].cuda()
                features_pt_omic_list = [
                    [torch.tensor(omic_feature).cuda() for omic_feature in f] for f in features_pt[0]
                ]

                adjs_pt = [adj.cuda() for adj in adjs_pt]

            for epoch in range(1, args.epochs + 1):
                omic_adaptor.train()
                omic_feature_pt = omic_adaptor(features_pt_omic_list)

                model.train()
                [learner.train() for learner in specific_graph_learner]
                fused_graph_learner.train()
                self.training = True

                features_pt_new = [omic_feature_pt, features_pt_path]
                loss_fused, loss_smi, loss_umi, loss_aug_fused, loss = self.loss_gcl(
                    model,
                    specific_graph_learner,
                    fused_graph_learner,
                    features_pt_new,
                    adjs_pt,
                    optimizer_cl,
                    optimizer_learner,
                )
                print(
                    'Epoch {:05d} | CL Loss {:.4f}| fused Loss {:.4f}| smi Loss {:.4f}| umi Loss {:.4f}| aug_fused Loss {:.4f}'.format(
                        epoch,
                        loss.item(),
                        float(loss_fused) if isinstance(loss_fused, (int, float)) else loss_fused,
                        float(loss_smi) if isinstance(loss_smi, (int, float)) else loss_smi.item(),
                        float(loss_umi) if isinstance(loss_umi, (int, float)) else loss_umi.item(),
                        float(loss_aug_fused) if isinstance(loss_aug_fused, (int, float)) else loss_aug_fused,
                    )
                )

                if epoch % 10 == 0:
                    torch.save(
                        {
                            'epoch': epoch,
                            'omic_graph_learner': specific_graph_learner[0].state_dict(),
                            'path_graph_learner': specific_graph_learner[1].state_dict(),
                            'fused_graph_learner': fused_graph_learner.state_dict(),
                            'omic_adaptor': omic_adaptor.state_dict(),
                            'GCL_model': model.state_dict(),
                        },
                        os.path.join(args.save_path, f'{epoch}_checkpoint.pth.tar'),
                    )

            self.training = False


if __name__ == '__main__':
    experiment = Experiment()
    experiment.train(args)