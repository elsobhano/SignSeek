"""Command-line arguments for retrieval evaluation and embedding extraction."""

import argparse
import datetime
import os
from pathlib import Path

from configs.datasets import DATASETS


def get_args_parser():
    parser = argparse.ArgumentParser('SignSeek', add_help=False)
    parser.add_argument('--dataset', default='WLASL', choices=sorted(DATASETS))
    parser.add_argument('--batch-size', default=1, type=int)
    parser.add_argument('--num_workers', default=8, type=int)
    parser.add_argument('--no-pin-mem', action='store_false', dest='pin_mem',
                        help='Do not pin CPU memory in the DataLoader.')
    parser.set_defaults(pin_mem=True)
    parser.add_argument('--pre_trained_ckpt', type=str, default=None,
                        help='Local weights file (.safetensors). Defaults to '
                             '$SIGNSEEK_CKPT, then the Hugging Face Hub.')
    parser.add_argument('--dtype', type=str, default='bf16', choices=['fp16', 'bf16', 'fp32'])
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--output_dir', default='output/',
                        help='Where to write results; a <dataset>/<timestamp> '
                             'sub-directory is created inside it.')
    return parser


def parse_args(extra=None):
    """Parse arguments and create the run's output directory.

    `extra` is an optional callable that adds script-specific arguments.
    """
    parser = argparse.ArgumentParser('SignSeek', parents=[get_args_parser()])
    if extra is not None:
        extra(parser)
    args = parser.parse_args()

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    args.output_dir = os.path.join(args.output_dir, args.dataset, timestamp)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    return args
