import argparse
import copy
import json
import logging
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from avazu_ctr.training import set_seed, train_model
from avazu_ctr.data import AvazuFMDataset, CAT_COLS, TARGET, UNK_TOKEN, build_feature_maps
from avazu_ctr.data import load_fixed_split
from avazu_ctr.models import WideDeep


# Pre-registered before running the experiment. The order defines the 1/3/5
# ablation groups and must not be changed after inspecting validation metrics.
CROSS_SPECS = [
    ("site_id", "device_type"),
    ("app_id", "device_type"),
    ("banner_pos", "site_category"),
    ("app_category", "device_conn_type"),
    ("C14", "device_type"),
]
GROUP_SIZES = [0, 1, 3, 5]


def cross_name(left, right):
    return f"cross__{left}__{right}"


def add_crosses(frame, specs):
    result = frame.copy()
    names = []
    for left, right in specs:
        name = cross_name(left, right)
        result[name] = result[left].astype(str) + "|" + result[right].astype(str)
        names.append(name)
    return result, names


def make_cross_loaders(train_df, val_df, specs, batch_size, seed):
    train_cross, cross_cols = add_crosses(train_df, specs)
    val_cross, _ = add_crosses(val_df, specs)
    all_cols = CAT_COLS + cross_cols

    # Original fields are mapped first, so their IDs are identical to a map
    # built without crosses. Cross IDs are appended and used only by Wide.
    feature_maps, num_wide_features = build_feature_maps(
        train_cross, all_cols, UNK_TOKEN
    )
    _, num_deep_features = build_feature_maps(
        train_cross, CAT_COLS, UNK_TOKEN
    )

    train_ds = AvazuFMDataset(
        train_cross, feature_maps, all_cols, TARGET, UNK_TOKEN
    )
    val_ds = AvazuFMDataset(
        val_cross, feature_maps, all_cols, TARGET, UNK_TOKEN
    )
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, generator=generator
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    return (
        train_loader,
        val_loader,
        num_deep_features,
        num_wide_features,
        all_cols,
    )


def model_parameter_count(model):
    return sum(parameter.numel() for parameter in model.parameters())


def write_ablation_svg(rows, path):
    width, height = 900, 360
    labels = [row["group"] for row in rows]
    aucs = [row["auc"] for row in rows]
    losses = [row["logloss"] for row in rows]

    def bars(values, x0, color, low, high):
        output = []
        for index, (label, value) in enumerate(zip(labels, values)):
            bar_height = max(2, 220 * (value - low) / (high - low))
            x = x0 + index * 90
            output.append(
                f'<rect x="{x}" y="{290-bar_height:.1f}" width="58" '
                f'height="{bar_height:.1f}" fill="{color}"/>'
            )
            output.append(
                f'<text x="{x+29}" y="310" text-anchor="middle">{label}</text>'
            )
            output.append(
                f'<text x="{x+29}" y="{280-bar_height:.1f}" '
                f'text-anchor="middle">{value:.4f}</text>'
            )
        return "".join(output)

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">'
        '<rect width="100%" height="100%" fill="white"/>'
        '<style>text{font:13px sans-serif;fill:#222}.t{font:20px sans-serif;font-weight:bold}</style>'
        '<text class="t" x="220" y="32" text-anchor="middle">Validation AUC</text>'
        '<text class="t" x="680" y="32" text-anchor="middle">Validation LogLoss</text>'
        '<line x1="45" y1="290" x2="405" y2="290" stroke="#555"/>'
        '<line x1="505" y1="290" x2="865" y2="290" stroke="#555"/>'
        + bars(aucs, 55, "#2563eb", min(aucs) - 0.001, max(aucs) + 0.001)
        + bars(losses, 515, "#ea580c", min(losses) - 0.001, max(losses) + 0.001)
        + '</svg>'
    )
    path.write_text(svg, encoding="utf-8")


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Wide-only hand-crafted cross feature ablation"
    )
    parser.add_argument(
        "--data-path", type=Path, default=project / "train" / "train.csv"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project / "results" / "wide_cross_ablation_100k_20261210",
    )
    parser.add_argument("--train-size", type=int, default=100_000)
    parser.add_argument("--pool-size", type=int, default=1_000_000)
    parser.add_argument("--val-size", type=int, default=200_000)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--embedding-dim", type=int, default=16)
    parser.add_argument("--hidden-dims", type=int, nargs="+", default=[128, 64])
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
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(args.output_dir / "training.log", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    logger = logging.getLogger("wide_cross_ablation")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = time.perf_counter()

    train_pool, val_df = load_fixed_split(
        args.data_path, args.pool_size, args.val_size, args.seed
    )
    train_df = train_pool.iloc[: args.train_size].copy().reset_index(drop=True)
    logger.info(
        "device=%s train=%d fixed_val=%d train_ctr=%.6f val_ctr=%.6f",
        device,
        len(train_df),
        len(val_df),
        train_df[TARGET].mean(),
        val_df[TARGET].mean(),
    )

    summaries = []
    histories = []
    for group_size in GROUP_SIZES:
        specs = CROSS_SPECS[:group_size]
        group_name = f"cross_{group_size}"
        set_seed(args.seed)
        (
            train_loader,
            val_loader,
            num_deep_features,
            num_wide_features,
            all_cols,
        ) = make_cross_loaders(
            train_df, val_df, specs, args.batch_size, args.seed
        )

        model = WideDeep(
            num_features=num_deep_features,
            num_fields=len(CAT_COLS),
            embedding_dim=args.embedding_dim,
            hidden_dims=tuple(args.hidden_dims),
            dropout=args.dropout,
            num_wide_features=num_wide_features,
            num_wide_fields=len(all_cols),
        ).to(device)
        parameters = model_parameter_count(model)
        run_dir = args.output_dir / group_name
        run_dir.mkdir(exist_ok=True)
        run_args = copy.copy(args)
        run_args.num_features = num_deep_features
        run_args.num_wide_features = num_wide_features
        run_args.num_fields = len(CAT_COLS)
        run_args.num_wide_fields = len(all_cols)
        run_args.cross_specs = [list(spec) for spec in specs]

        logger.info(
            "group=%s crosses=%s deep_features=%d wide_features=%d parameters=%d",
            group_name,
            specs,
            num_deep_features,
            num_wide_features,
            parameters,
        )
        history, best = train_model(
            group_name,
            model,
            train_loader,
            val_loader,
            run_args,
            device,
            run_dir,
            logger,
        )
        metadata = {
            "group": group_name,
            "cross_count": group_size,
            "cross_specs": " ; ".join(f"{a} x {b}" for a, b in specs),
            "deep_feature_count": num_deep_features,
            "wide_feature_count": num_wide_features,
            "parameter_count": parameters,
        }
        for row in history:
            row.update(metadata)
        best.update(metadata)
        histories.extend(history)
        summaries.append(best)

    pd.DataFrame(summaries).to_csv(
        args.output_dir / "cross_ablation_results.csv", index=False
    )
    pd.DataFrame(histories).to_csv(
        args.output_dir / "cross_ablation_epoch_metrics.csv", index=False
    )
    write_ablation_svg(summaries, args.output_dir / "cross_ablation_comparison.svg")
    config = vars(args).copy()
    config.update(
        {
            "device": str(device),
            "group_sizes": GROUP_SIZES,
            "registered_cross_specs": CROSS_SPECS,
            "selection_metric": "minimum validation logloss",
            "elapsed_seconds": time.perf_counter() - started,
            "data_path": str(args.data_path.resolve()),
            "output_dir": str(args.output_dir.resolve()),
        }
    )
    (args.output_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    logger.info(
        "complete elapsed=%.2fs output=%s",
        config["elapsed_seconds"],
        args.output_dir.resolve(),
    )


if __name__ == "__main__":
    main()
