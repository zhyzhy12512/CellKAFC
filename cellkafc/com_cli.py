"""Run the fixed ComboSciPlex CellKAFC pipeline from prepared assets."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from cellkafc.com_runtime import fit_com_postprocessing, predict_com, train_flow


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Fit the final 6000-step COM model")
    train.add_argument("--assets-root", type=Path, required=True)
    train.add_argument("--output-dir", type=Path, required=True)
    train.add_argument("--seed", type=int, required=True)
    train.add_argument("--device", default="cuda")

    postprocess = commands.add_parser("postprocess", help="Fit pair and residual models from a completed flow")
    postprocess.add_argument("--assets-root", type=Path, required=True)
    postprocess.add_argument("--checkpoint-dir", type=Path, required=True)
    postprocess.add_argument("--seed", type=int, required=True)
    postprocess.add_argument("--device", default="cuda")

    predict = commands.add_parser("predict", help="Predict one or more named drug conditions")
    predict.add_argument("--assets-root", type=Path, required=True)
    predict.add_argument("--checkpoint-dir", type=Path, required=True)
    predict.add_argument("--seed", type=int, required=True)
    predict.add_argument("--condition", action="append", required=True)
    predict.add_argument("--output", type=Path, required=True)
    predict.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.command == "train":
        train_flow(args.assets_root, args.output_dir, args.seed, args.device)
        fit_com_postprocessing(
            args.assets_root, args.output_dir / "flow_model.pt",
            args.output_dir, args.seed, args.device,
        )
        print(f"Saved flow_model.pt, pair.pt and reference.pt to {args.output_dir}")
    elif args.command == "postprocess":
        fit_com_postprocessing(
            args.assets_root, args.checkpoint_dir / "flow_model.pt",
            args.checkpoint_dir, args.seed, args.device,
        )
        print(f"Saved pair.pt and reference.pt to {args.checkpoint_dir}")
    else:
        if args.output.suffix != ".npz":
            parser.error("--output must end in .npz")
        predictions, genes = predict_com(
            args.assets_root, args.checkpoint_dir, args.seed, args.device, args.condition
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.output,
            conditions=np.asarray(args.condition),
            gene_names=genes,
            expression=np.stack([predictions[name] for name in args.condition]),
        )
        print(f"Saved {len(args.condition)} conditions to {args.output}")


if __name__ == "__main__":
    main()
