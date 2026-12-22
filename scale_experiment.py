import argparse
import copy
import json
import logging
import time
from pathlib import Path

import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from ctr_experiment import make_loaders, set_seed, train_model
from deepfm_model import DeepFM
from dcn_v2_model import DCNV2
from fm_dataset import CAT_COLS, TARGET
from fm_new_model import FM
from wide_deep_model import WideDeep


def load_fixed_split(data_path, max_train_size, val_size, seed):
    total = max_train_size + val_size
    frame = pd.read_csv(data_path, nrows=total, usecols=CAT_COLS + [TARGET])
    if len(frame) < total:
        raise ValueError(f"Need {total:,} rows, found {len(frame):,}")
    frame[CAT_COLS] = frame[CAT_COLS].fillna("missing").astype(str)
    train_pool, val_df = train_test_split(
        frame, test_size=val_size, random_state=seed, stratify=frame[TARGET]
    )
    train_pool = train_pool.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return train_pool, val_df.reset_index(drop=True)


def svg_line(rows, path):
    width, height = 820, 400
    sizes = sorted({r["train_size"] for r in rows})
    models = list(dict.fromkeys(row["model"] for row in rows))
    colors = {"FM": "#2563eb", "WideDeep": "#16a34a", "DeepFM": "#ea580c", "DCNV2": "#7c3aed"}
    def panel(metric, x0, title, better):
        vals = [r[metric] for r in rows]
        low, high = min(vals) - 0.005, max(vals) + 0.005
        out = [f'<text class="title" x="{x0+170}" y="35" text-anchor="middle">{title}</text>',
               f'<line x1="{x0}" y1="320" x2="{x0+340}" y2="320" stroke="#555"/>',
               f'<line x1="{x0}" y1="70" x2="{x0}" y2="320" stroke="#555"/>']
        for model in models:
            pts = []
            selected = [next(r for r in rows if r["model"] == model and r["train_size"] == size) for size in sizes]
            for i, (size, row) in enumerate(zip(sizes, selected)):
                x = x0 + 45 + i * 125
                y = 320 - 230 * (row[metric] - low) / (high - low)
                pts.append(f"{x},{y:.1f}")
                out.extend([f'<circle cx="{x}" cy="{y:.1f}" r="5" fill="{colors[model]}"/>',
                            f'<text x="{x}" y="{y-10:.1f}" text-anchor="middle">{row[metric]:.4f}</text>',
                            f'<text x="{x}" y="342" text-anchor="middle">{size//1000}k</text>'])
            out.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{colors[model]}" stroke-width="3"/>')
        out.append(f'<text x="{x0+170}" y="375" text-anchor="middle">train size · {better}</text>')
        return "".join(out)
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">'
           '<rect width="100%" height="100%" fill="white"/><style>text{font:12px sans-serif}.title{font:19px sans-serif;font-weight:bold}</style>'
           + panel("auc", 45, "Validation AUC", "higher is better")
           + panel("logloss", 445, "Validation LogLoss", "lower is better")
           + '<circle cx="300" cy="20" r="5" fill="#2563eb"/><text x="310" y="24">FM</text>'
           + '<circle cx="350" cy="20" r="5" fill="#16a34a"/><text x="360" y="24">WideDeep</text>'
           + '<circle cx="450" cy="20" r="5" fill="#ea580c"/><text x="460" y="24">DeepFM</text>'
           + '<circle cx="535" cy="20" r="5" fill="#7c3aed"/><text x="545" y="24">DCNV2</text></svg>')
    path.write_text(svg, encoding="utf-8")


def args_for_training(base, output_dir, num_features):
    run = copy.copy(base)
    run.output_dir = output_dir
    run.num_features = num_features
    return run


def main():
    project = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Nested train-size CTR model experiment with fixed validation")
    parser.add_argument("--data-path", type=Path, default=project / "train" / "train.csv")
    parser.add_argument("--output-dir", type=Path, default=project / "results" / "scale_fixed_val_20261026")
    parser.add_argument("--train-sizes", type=int, nargs="+", default=[100_000, 500_000, 1_000_000])
    parser.add_argument(
        "--pool-size",
        type=int,
        default=None,
        help="Fixed training-pool size before taking train-size prefixes; defaults to max(train-sizes).",
    )
    parser.add_argument("--val-size", type=int, default=200_000)
    parser.add_argument("--batch-size", type=int, default=2048)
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
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output directory is not empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(args.output_dir / "training.log", encoding="utf-8"), logging.StreamHandler()])
    logger = logging.getLogger("scale_experiment")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = time.perf_counter()
    pool_size = args.pool_size or max(args.train_sizes)
    if pool_size < max(args.train_sizes):
        raise ValueError("pool-size must be >= max(train-sizes)")
    train_pool, val_df = load_fixed_split(args.data_path, pool_size, args.val_size, args.seed)
    logger.info("device=%s pool=%d fixed_val=%d val_ctr=%.6f", device, len(train_pool), len(val_df), val_df[TARGET].mean())
    results, histories = [], []
    for size in args.train_sizes:
        train_df = train_pool.iloc[:size].copy().reset_index(drop=True)
        # Build once to record the vocabulary size; loaders are recreated for identical shuffling per model.
        _, _, num_features = make_loaders(train_df, val_df, args.batch_size, args.seed)
        logger.info("size=%d train_ctr=%.6f features=%d", size, train_df[TARGET].mean(), num_features)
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
        for model_name, builder in builders.items():
            set_seed(args.seed)
            train_loader, val_loader, _ = make_loaders(train_df, val_df, args.batch_size, args.seed)
            model_dir = args.output_dir / f"train_{size}"
            model_dir.mkdir(exist_ok=True)
            run_args = args_for_training(args, model_dir, num_features)
            history, best = train_model(model_name, builder().to(device), train_loader, val_loader,
                                        run_args, device, model_dir, logger)
            for row in history:
                row.update({"train_size": size, "val_size": args.val_size, "num_features": num_features})
            best.update({"train_size": size, "val_size": args.val_size, "num_features": num_features,
                         "train_ctr": float(train_df[TARGET].mean()), "val_ctr": float(val_df[TARGET].mean())})
            histories.extend(history); results.append(best)
    pd.DataFrame(results).to_csv(args.output_dir / "scale_comparison.csv", index=False)
    pd.DataFrame(histories).to_csv(args.output_dir / "scale_epoch_metrics.csv", index=False)
    svg_line(results, args.output_dir / "scale_auc_logloss.svg")
    config = vars(args).copy(); config.update({"device": str(device), "elapsed_seconds": time.perf_counter()-started,
                                               "data_path": str(args.data_path.resolve()), "output_dir": str(args.output_dir.resolve())})
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")
    logger.info("complete elapsed=%.2fs output=%s", config["elapsed_seconds"], args.output_dir.resolve())


if __name__ == "__main__":
    main()
