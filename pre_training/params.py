import argparse


def set_params():
    parser = argparse.ArgumentParser()

    parser.add_argument('-dataset', type=str, default='mine', choices=['mine'])
    parser.add_argument('-save-path', type=str, default='./')
    parser.add_argument('-ntrials', type=int, default=1)
    parser.add_argument('-sparse', type=int, default=False)
    parser.add_argument('-gpu', type=int, default=0)

    parser.add_argument('-epochs', type=int, default=400)
    parser.add_argument('-lr', type=float, default=0.0001)
    parser.add_argument('-w_decay', type=float, default=0)
    parser.add_argument('-hidden_dim', type=int, default=384)
    parser.add_argument('-rep_dim', type=int, default=256)
    parser.add_argument('-proj_dim', type=int, default=256)
    parser.add_argument('-dropout', type=float, default=0.2)
    parser.add_argument('-contrast_batch_size', type=int, default=0)
    parser.add_argument('-nlayers', type=int, default=3)

    parser.add_argument('-dropedge_rate', type=float, default=0.5)
    parser.add_argument('-k', type=int, default=12)
    parser.add_argument('-activation_learner', type=str, default='relu', choices=['relu', 'tanh'])

    return parser.parse_args()