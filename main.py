#!/usr/bin/env python3
import argparse
import random


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dir', default='debug', type=str)
    parser.add_argument('--eval', action='store_true')
    parser.add_argument('--vis', action='store_true')
    parser.add_argument('--config', type=str, required=True)

    parser.add_argument(
        '--load_dir',
        default=None,
        type=str,
        help='Checkpoint directory name to load from during eval, e.g. best'
    )
    parser.add_argument(
        '--save_dir',
        default=None,
        type=str,
        help='Use this new directory name for training or evaluation outputs'
    )

    # Debug dump options.
    parser.add_argument(
        '--dump_debug',
        action='store_true',
        help='Dump per-video model / ERM debug json during evaluation'
    )
    parser.add_argument(
        '--debug_max_videos',
        default=-1,
        type=int,
        help='Maximum number of videos to dump debug json for; -1 means all'
    )
    args = parser.parse_args()

    import numpy as np
    import torch
    try:
        from runner import Runner
    except ModuleNotFoundError as exc:
        if exc.name in ("datasets", "datasets.gtg_dataset_loader", "datasets.loader_graph"):
            parser.error("Run python scripts/setup_loaders.py from the repository root first.")
        raise

    np.random.seed(0)
    random.seed(0)
    torch.manual_seed(0)
    run = Runner(args)
    if args.eval:
        run.evaluate()
    else:
        run.train()


if __name__ == "__main__":
    main()
