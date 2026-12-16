"""Train and predict the fixed Norman and RPE1 CellKAFC protocols."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from cellkafc.norman_runtime import (
    fit_norman_postprocessing, predict_norman, train_norman,
)
from cellkafc.rpe1_runtime import (
    fit_rpe1_postprocessing, predict_rpe1, train_rpe1,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "postprocess", "predict"))
    parser.add_argument("--protocol", choices=("norman-additive", "norman-holdout", "rpe1"), required=True)
    parser.add_argument("--assets-root", type=Path, required=True)
    parser.add_argument("--latent-root", type=Path, help="RPE1 latent asset root")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--esm2-cache", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--condition", action="append", help="Intervention name to predict; repeatable")
    parser.add_argument("--output", type=Path, help="Prediction .npz path")
    args = parser.parse_args()
    if args.protocol == "rpe1" and args.latent_root is None:
        parser.error("RPE1 requires --latent-root")
    if args.command == "predict":
        if not args.condition or args.output is None or args.output.suffix != ".npz":
            parser.error("predict requires --condition and an --output ending in .npz")
    elif args.condition or args.output:
        parser.error("--condition and --output are only used by predict")

    if args.protocol == "rpe1":
        if args.command == "train":
            train_rpe1(args.assets_root, args.latent_root, args.checkpoint_dir,
                       args.seed, args.device, args.esm2_cache)
            fit_rpe1_postprocessing(args.assets_root, args.latent_root, args.checkpoint_dir,
                                    args.seed, args.device, args.esm2_cache)
        elif args.command == "postprocess":
            fit_rpe1_postprocessing(args.assets_root, args.latent_root, args.checkpoint_dir,
                                    args.seed, args.device, args.esm2_cache)
        else:
            predictions, genes = predict_rpe1(
                args.assets_root, args.latent_root, args.checkpoint_dir,
                args.seed, args.device, args.condition, args.esm2_cache,
            )
    else:
        protocol = args.protocol.removeprefix("norman-")
        if args.command == "train":
            train_norman(args.assets_root, args.checkpoint_dir, args.seed,
                         protocol, args.device, args.esm2_cache)
            fit_norman_postprocessing(args.assets_root, args.checkpoint_dir,
                                      args.seed, protocol, args.device, args.esm2_cache)
        elif args.command == "postprocess":
            fit_norman_postprocessing(args.assets_root, args.checkpoint_dir,
                                      args.seed, protocol, args.device, args.esm2_cache)
        else:
            predictions, genes = predict_norman(
                args.assets_root, args.checkpoint_dir, args.seed,
                protocol, args.device, args.condition, args.esm2_cache,
            )

    if args.command == "predict":
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.output,
            conditions=np.asarray(args.condition),
            gene_names=genes,
            expression=np.stack([predictions[name] for name in args.condition]),
        )
        print(f"Saved {len(args.condition)} condition(s) to {args.output}")
    else:
        print(f"Saved {args.protocol} assets to {args.checkpoint_dir}")


if __name__ == "__main__":
    main()
