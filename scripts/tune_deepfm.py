import argparse
import copy
import json
import logging
from pathlib import Path

import pandas as pd
import torch

from avazu_ctr.training import make_loaders, set_seed, train_model
from avazu_ctr.models import DeepFM
from avazu_ctr.data import CAT_COLS, TARGET
from avazu_ctr.data import load_fixed_split


CONFIGS = [
    {"name": "small", "embedding_dim": 8, "hidden_dims": [64, 32], "dropout": 0.2},
    {"name": "baseline", "embedding_dim": 16, "hidden_dims": [128, 64], "dropout": 0.2},
    {"name": "regularized", "embedding_dim": 16, "hidden_dims": [64, 32], "dropout": 0.5},
    {"name": "large", "embedding_dim": 32, "hidden_dims": [256, 128], "dropout": 0.2},
]


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="DeepFM capacity tuning on one fixed split")
    parser.add_argument("--data-path", type=Path, default=project / "train" / "train.csv")
    parser.add_argument("--output-dir", type=Path, default=project / "results" / "deepfm_tuning_100k_20261026")
    parser.add_argument("--train-size", type=int, default=100_000)
    parser.add_argument("--pool-size", type=int, default=1_000_000,
                        help="Build the identical fixed split used by the scale experiment")
    parser.add_argument("--val-size", type=int, default=200_000)
    parser.add_argument("--batch-size", type=int, default=2048)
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
                        handlers=[logging.FileHandler(args.output_dir / "tuning.log", encoding="utf-8"), logging.StreamHandler()])
    logger = logging.getLogger("deepfm_tuning")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_pool, val_df = load_fixed_split(args.data_path, args.pool_size, args.val_size, args.seed)
    train_df = train_pool.iloc[:args.train_size].copy().reset_index(drop=True)
    _, _, num_features = make_loaders(train_df, val_df, args.batch_size, args.seed)
    summaries, histories = [], []
    for config in CONFIGS:
        set_seed(args.seed)
        train_loader, val_loader, _ = make_loaders(train_df, val_df, args.batch_size, args.seed)
        run_dir = args.output_dir / config["name"]
        run_dir.mkdir(exist_ok=True)
        run_args = copy.copy(args)
        run_args.num_features = num_features
        run_args.embedding_dim = config["embedding_dim"]
        run_args.hidden_dims = config["hidden_dims"]
        run_args.dropout = config["dropout"]
        model = DeepFM(num_features, len(CAT_COLS), config["embedding_dim"],
                       tuple(config["hidden_dims"]), config["dropout"]).to(device)
        history, best = train_model("DeepFM", model, train_loader, val_loader, run_args, device, run_dir, logger)
        for row in history:
            row.update(config)
        best.update(config)
        histories.extend(history); summaries.append(best)
    summaries.sort(key=lambda row: row["logloss"])
    pd.DataFrame(summaries).to_csv(args.output_dir / "tuning_results.csv", index=False)
    pd.DataFrame(histories).to_csv(args.output_dir / "tuning_epoch_metrics.csv", index=False)
    metadata = {"selection_metric": "minimum validation logloss", "winner": summaries[0],
                "train_ctr": float(train_df[TARGET].mean()), "val_ctr": float(val_df[TARGET].mean()),
                "num_features": num_features, "device": str(device), "configs": CONFIGS, "args": vars(args)}
    (args.output_dir / "tuning_summary.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    logger.info("winner=%s auc=%.6f logloss=%.6f", summaries[0]["name"], summaries[0]["auc"], summaries[0]["logloss"])


if __name__ == "__main__":
    main()
