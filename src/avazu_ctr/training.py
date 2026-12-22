import random
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import log_loss, roc_auc_score
from torch.utils.data import DataLoader

from .data import (
    AvazuFMDataset,
    CAT_COLS,
    TARGET,
    UNK_TOKEN,
    build_feature_maps,
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loaders(train_df, val_df, batch_size, seed):
    feature_maps, num_features = build_feature_maps(
        train_df, CAT_COLS, UNK_TOKEN
    )
    train_ds = AvazuFMDataset(
        train_df, feature_maps, CAT_COLS, TARGET, UNK_TOKEN
    )
    val_ds = AvazuFMDataset(
        val_df, feature_maps, CAT_COLS, TARGET, UNK_TOKEN
    )

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
    )
    return train_loader, val_loader, num_features


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_count = 0
    labels = []
    probabilities = []

    with torch.no_grad():
        for features, target in loader:
            features = features.to(device)
            target = target.to(device)

            logits = model(features)
            loss = criterion(logits, target)

            probabilities.extend(
                torch.sigmoid(logits).cpu().numpy().tolist()
            )
            labels.extend(target.cpu().numpy().tolist())
            total_loss += loss.item() * len(target)
            total_count += len(target)

    return (
        total_loss / total_count,
        roc_auc_score(labels, probabilities),
        log_loss(labels, probabilities),
    )


def train_model(
    name,
    model,
    train_loader,
    val_loader,
    args,
    device,
    output_dir,
    logger,
):
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
    )

    history = []
    best_logloss = float("inf")
    best_epoch = 0
    stale = 0
    checkpoint = output_dir / f"best_{name.lower()}.pt"
    started = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        count = 0

        for features, target in train_loader:
            features = features.to(device)
            target = target.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = criterion(logits, target)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(target)
            count += len(target)

        val_loss, auc, val_logloss = evaluate(
            model,
            val_loader,
            criterion,
            device,
        )

        row = {
            "model": name,
            "epoch": epoch,
            "train_loss": train_loss / count,
            "val_loss": val_loss,
            "auc": auc,
            "logloss": val_logloss,
        }
        history.append(row)

        logger.info(
            "%s epoch=%d train_loss=%.6f val_loss=%.6f "
            "auc=%.6f logloss=%.6f",
            name,
            epoch,
            row["train_loss"],
            val_loss,
            auc,
            val_logloss,
        )

        if val_logloss < best_logloss - args.min_delta:
            best_logloss = val_logloss
            best_epoch = epoch
            stale = 0

            torch.save(
                {
                    "model": name,
                    "model_state_dict": model.state_dict(),
                    "num_features": getattr(
                        model,
                        "num_features",
                        args.num_features,
                    ),
                    "config": vars(args),
                    "best_epoch": best_epoch,
                },
                checkpoint,
            )
        else:
            stale += 1
            if stale >= args.patience:
                break

    best = next(
        item for item in history
        if item["epoch"] == best_epoch
    )
    best.update(
        {
            "seconds": time.perf_counter() - started,
            "checkpoint": str(checkpoint),
        }
    )
    return history, best