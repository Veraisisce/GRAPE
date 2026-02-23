import argparse
import sys
import os
import os.path as osp
import numpy as np
import torch
from loguru import logger
from training.gnn_mdi import train_gnn_mdi
from uci.uci_data import load_data
from uci.uci_subparser import add_uci_subparser
from utils.utils import auto_select_gpu


def apply_dynamic_preset(args):
    if args.dynamic_preset is None:
        return
    args.dynamic_train = True

    presets = {
        'basic': {
            'dynamic_lr_scheduler': 'plateau',
            'dynamic_lr_factor': 0.3,
            'dynamic_lr_patience': 100,
            'dynamic_lr_min': 5e-4,
            'dynamic_stop': True,
            'dynamic_stop_patience': 1000,
            'dynamic_stop_min_delta_factor': 5e-4,
            'dynamic_stop_stat_window': 100,
            'dynamic_stop_stat_threshold': 5e-5,
            'dynamic_stop_use_relative_std': True,
            'dynamic_stop_use_statistical': True,
            'dynamic_stop_use_patience': True,
        },
        'aggressive': {
            'dynamic_lr_scheduler': 'plateau',
            'dynamic_lr_factor': 0.5,
            'dynamic_lr_patience': 50,
            'dynamic_lr_min': 1e-4,
            'dynamic_stop': True,
            'dynamic_stop_patience': 300,
            'dynamic_stop_min_delta_factor': 1e-4,
            'dynamic_stop_stat_window': 50,
            'dynamic_stop_stat_threshold': 1e-5,
            'dynamic_stop_use_relative_std': True,
            'dynamic_stop_use_statistical': True,
            'dynamic_stop_use_patience': True,
        },
        'conservative': {
            'dynamic_lr_scheduler': 'plateau',
            'dynamic_lr_factor': 0.2,
            'dynamic_lr_patience': 200,
            'dynamic_lr_min': 1e-3,
            'dynamic_stop': True,
            'dynamic_stop_patience': 2000,
            'dynamic_stop_min_delta_factor': 1e-3,
            'dynamic_stop_stat_window': 200,
            'dynamic_stop_stat_threshold': 1e-4,
            'dynamic_stop_use_relative_std': True,
            'dynamic_stop_use_statistical': True,
            'dynamic_stop_use_patience': True,
        },
    }

    preset = presets.get(args.dynamic_preset)
    if preset is None:
        return

    # Only apply values when user left them at default
    for key, value in preset.items():
        if not hasattr(args, key):
            continue
        current = getattr(args, key)
        if current is None:
            setattr(args, key, value)
        elif key == 'dynamic_lr_scheduler' and current == 'none':
            setattr(args, key, value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_types', type=str, default='EGSAGE_EGSAGE_EGSAGE')
    parser.add_argument(
        '--post_hiddens',
        type=str,
        default=None,
    )  # default to be 1 hidden of node_dim
    parser.add_argument('--concat_states', action='store_true', default=False)
    parser.add_argument(
        '--norm_embs',
        type=str,
        default=None,
    )  # default to be all true
    parser.add_argument(
        '--aggr',
        type=str,
        default='mean',
    )
    parser.add_argument('--node_dim', type=int, default=64)
    parser.add_argument('--edge_dim', type=int, default=64)
    parser.add_argument(
        '--edge_mode', type=int, default=1
    )  # 0: use it as weight; 1: as input to mlp
    parser.add_argument('--gnn_activation', type=str, default='relu')
    parser.add_argument('--impute_hiddens', type=str, default='64')
    parser.add_argument('--impute_activation', type=str, default='relu')
    parser.add_argument('--epochs', type=int, default=2000)
    parser.add_argument('--opt', type=str, default='adam')
    parser.add_argument('--opt_scheduler', type=str, default='none')
    parser.add_argument('--opt_restart', type=int, default=0)
    parser.add_argument('--opt_decay_step', type=int, default=1000)
    parser.add_argument('--opt_decay_rate', type=float, default=0.9)
    parser.add_argument('--dropout', type=float, default=0.0)
    parser.add_argument('--weight_decay', type=float, default=0.0)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--known', type=float, default=0.7)  # 1 - edge dropout rate
    parser.add_argument('--auto_known', action='store_true', default=False)
    parser.add_argument(
        '--loss_mode', type=int, default=0
    )  # 0: loss on all train edge, 1: loss only on unknown train edge
    parser.add_argument('--valid', type=float, default=0.0)  # valid-set ratio
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--log_dir', type=str, default='0')
    parser.add_argument('--save_model', action='store_true', default=False)
    parser.add_argument('--save_prediction', action='store_true', default=False)
    parser.add_argument('--transfer_dir', type=str, default=None)
    parser.add_argument('--transfer_extra', type=str, default='')
    parser.add_argument('--mode', type=str, default='train')
    parser.add_argument('--loss_type', type=str, default='mse', choices=['nll', 'mse', 'beta_nll'])
    parser.add_argument('--scaling', type=str, default='minmax', choices=['minmax', 'zscore'])

    parser.add_argument('--output_head', type=str, default='multi', choices=['single', 'multi'])
    # Categorical feature handling
    parser.add_argument('--categorical_cols', type=str, default='auto',
                        help='Underscore-separated list of categorical column indices, e.g., "0_3_5"')
    parser.add_argument('--one_hot_edge', type=lambda x: x.lower() == 'true', default=False,
                        help='Use one-hot encoding for categorical edge attributes')

    # Dynamic training (optional)
    parser.add_argument('--dynamic_train', action='store_true', default=False)
    parser.add_argument('--lr_shared', type=float, default=None)
    parser.add_argument('--lr_head', type=float, default=None)
    parser.add_argument('--dynamic_preset', type=str, default=None,
                        choices=['basic', 'aggressive', 'conservative'])

    parser.add_argument('--dynamic_lr_scheduler', type=str, default='none',
                        choices=['none', 'step', 'cosine', 'plateau'])
    parser.add_argument('--dynamic_lr_factor', type=float, default=0.3)
    parser.add_argument('--dynamic_lr_patience', type=int, default=100)
    parser.add_argument('--dynamic_lr_min', type=float, default=5e-4)
    parser.add_argument('--dynamic_lr_step', type=int, default=1000)

    parser.add_argument('--dynamic_stop', action='store_true', default=False)
    parser.add_argument('--dynamic_stop_patience', type=int, default=1000)
    parser.add_argument('--dynamic_stop_min_delta_factor', type=float, default=5e-4)
    parser.add_argument('--dynamic_stop_stat_window', type=int, default=100)
    parser.add_argument('--dynamic_stop_stat_threshold', type=float, default=5e-5)
    parser.add_argument('--dynamic_stop_use_relative_std', action='store_true', default=True)
    parser.add_argument('--dynamic_stop_use_statistical', action='store_true', default=True)
    parser.add_argument('--dynamic_stop_use_patience', action='store_true', default=True)

    parser.add_argument('--dynamic_loss_ema', action='store_true', default=False)
    parser.add_argument('--dynamic_loss_ema_alpha', type=float, default=0.05)
    parser.add_argument('--dynamic_loss_clamp_min', type=float, default=0.6)
    parser.add_argument('--dynamic_loss_clamp_max', type=float, default=1.5)
    parser.add_argument('--dynamic_cat_min', type=float, default=1.0)

    parser.add_argument('--dynamic_feat_weights', action='store_true', default=False)
    parser.add_argument('--dynamic_feat_ema_alpha', type=float, default=0.3)
    parser.add_argument('--dynamic_feat_clamp_min', type=float, default=0.6)
    parser.add_argument('--dynamic_feat_clamp_max', type=float, default=1.5)
    parser.add_argument('--dynamic_log_every', type=int, default=50)

    # debug
    subparsers = parser.add_subparsers()
    add_uci_subparser(subparsers)
    args = parser.parse_args()
    apply_dynamic_preset(args)
    logger.info(args)

    # select device
    if torch.cuda.is_available():
        cuda = auto_select_gpu()
        os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
        os.environ['CUDA_VISIBLE_DEVICES'] = str(cuda)
        logger.info('Using GPU {}'.format(os.environ['CUDA_VISIBLE_DEVICES']))
        device = torch.device('cuda:{}'.format(cuda))
    else:
        logger.info('Using CPU')
        device = torch.device('cpu')

    seed = args.seed
    np.random.seed(seed)
    torch.manual_seed(seed)

    data = load_data(args)


    log_path = './{}/test/{}/{}/'.format(args.domain, args.data, args.log_dir)
    os.makedirs(log_path, exist_ok=True)

    cmd_input = 'python ' + ' '.join(sys.argv) + '\n'
    with open(osp.join(log_path, 'cmd_input.txt'), 'a') as f:
        f.write(cmd_input)

    train_gnn_mdi(data, args, log_path, device)


if __name__ == '__main__':
    main()
