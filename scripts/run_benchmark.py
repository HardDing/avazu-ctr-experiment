import argparse
import csv
import json
import logging
import os
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
import torch.nn as nn
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from avazu_ctr.models import DeepFM
from avazu_ctr.models import DCNV2
from avazu_ctr.data import CAT_COLS, TARGET
from avazu_ctr.models import FM
from avazu_ctr.models import WideDeep
from avazu_ctr.training import make_loaders, set_seed, train_model


def load_data(data_path, train_size, val_size, seed):
    total_rows = train_size + val_size
    frame = pd.read_csv(data_path, nrows=total_rows, usecols=CAT_COLS + [TARGET])
    if len(frame) < total_rows:
        raise ValueError(f"Need {total_rows:,} rows, but data has only {len(frame):,}")
    frame[CAT_COLS] = frame[CAT_COLS].fillna("missing").astype(str)
    train_df, val_df = train_test_split(
        frame, train_size=train_size, test_size=val_size, random_state=seed, stratify=frame[TARGET]
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)


def write_svg(results, path):
    width, height = 900, 360
    aucs = [r["auc"] for r in results]
    losses = [r["logloss"] for r in results]
    def bars(values, x0, color, minimum, maximum):
        out = []
        for i, (r, value) in enumerate(zip(results, values)):
            bar_h = max(2, 220 * (value - minimum) / (maximum - minimum))
            x = x0 + i * 85
            out.append(f'<rect x="{x}" y="{290-bar_h:.1f}" width="64" height="{bar_h:.1f}" fill="{color}"/>')
            out.append(f'<text x="{x+32}" y="{310}" text-anchor="middle">{r["model"]}</text>')
            out.append(f'<text x="{x+32}" y="{280-bar_h:.1f}" text-anchor="middle">{value:.4f}</text>')
        return "".join(out)
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
           '<rect width="100%" height="100%" fill="white"/><style>text{font:14px sans-serif;fill:#222}.t{font:20px sans-serif;font-weight:bold}</style>'
           '<text class="t" x="220" y="32" text-anchor="middle">Validation AUC (higher is better)</text>'
           '<text class="t" x="680" y="32" text-anchor="middle">Validation LogLoss (lower is better)</text>'
           '<line x1="45" y1="290" x2="405" y2="290" stroke="#555"/><line x1="505" y1="290" x2="865" y2="290" stroke="#555"/>'
           + bars(aucs, 58, "#3b82f6", min(aucs)-0.01, max(aucs)+0.01)
           + bars(losses, 518, "#f97316", min(losses)-0.01, max(losses)+0.01) + '</svg>')
    path.write_text(svg, encoding="utf-8")


def parse_args():
    base = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Fair FM, Wide & Deep, DeepFM and DCN-V2 experiment on Avazu")
    parser.add_argument("--data-path", type=Path, default=base / "train" / "train.csv")
    parser.add_argument("--output-dir", type=Path, default=base / "results" / "fm_deepfm_100k")
    parser.add_argument("--train-size", type=int, default=100_000)
    parser.add_argument("--val-size", type=int, default=20_000)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--embedding-dim", type=int, default=16)
    parser.add_argument("--hidden-dims", type=int, nargs="+", default=[128, 64])
    parser.add_argument("--num-cross-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output directory is not empty: {args.output_dir}; choose another path")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(args.output_dir / "training.log", encoding="utf-8"), logging.StreamHandler()])
    logger = logging.getLogger("ctr_experiment")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    train_df, val_df = load_data(args.data_path, args.train_size, args.val_size, args.seed)
    train_loader, val_loader, num_features = make_loaders(train_df, val_df, args.batch_size, args.seed)
    args.num_features = num_features
    metadata = {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
                "pandas": pd.__version__, "sklearn": sklearn.__version__, "device": str(device),
                "data_path": str(args.data_path.resolve()), "train_ctr": float(train_df[TARGET].mean()),
                "val_ctr": float(val_df[TARGET].mean()), **vars(args)}
    metadata["data_path"] = str(args.data_path.resolve())
    metadata["output_dir"] = str(args.output_dir.resolve())
    (args.output_dir / "config.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    logger.info("device=%s train=%d val=%d features=%d", device, len(train_df), len(val_df), num_features)

    all_history, summaries = [], []
    builders = {
        "FM": lambda: FM(num_features, args.embedding_dim),
        "WideDeep": lambda: WideDeep(
            num_features,
            len(CAT_COLS),
            args.embedding_dim,
            tuple(args.hidden_dims),
            args.dropout,
        ),
        "DeepFM": lambda: DeepFM(num_features, len(CAT_COLS), args.embedding_dim, tuple(args.hidden_dims), args.dropout),
        "DCNV2": lambda: DCNV2(
            num_features,
            len(CAT_COLS),
            args.embedding_dim,
            args.num_cross_layers,
            tuple(args.hidden_dims),
            args.dropout,
        ),
    }
    for name, builder in builders.items():
        set_seed(args.seed)
        # Recreate loaders so every model sees the same seeded shuffle order.
        train_loader, val_loader, _ = make_loaders(train_df, val_df, args.batch_size, args.seed)
        model = builder().to(device)
        history, best = train_model(name, model, train_loader, val_loader, args, device, args.output_dir, logger)
        all_history.extend(history)
        summaries.append(best)
    pd.DataFrame(all_history).to_csv(args.output_dir / "epoch_metrics.csv", index=False)
    pd.DataFrame(summaries).to_csv(args.output_dir / "comparison.csv", index=False)
    write_svg(summaries, args.output_dir / "auc_logloss_comparison.svg")
    logger.info("results=%s", args.output_dir.resolve())


if __name__ == "__main__":
    main()
