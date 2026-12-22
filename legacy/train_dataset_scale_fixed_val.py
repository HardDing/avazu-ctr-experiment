# ============================================================
# FM Data Size Sensitivity Experiment
# Fixed Validation Set + Different Training Set Sizes
# ============================================================

import random
import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, log_loss

from fm_new_model import FM
from fm_dataset import (
    CAT_COLS,
    TARGET,
    UNK_TOKEN,
    build_feature_maps,
    AvazuFMDataset,
)


# ============================================================
# 1. Experiment Configuration
# ============================================================

DATA_PATH = r"kaggle点击率预测-预测移动广告是否会被点击\train.gz"

TRAIN_SIZE_LIST = [
    100_000,
    500_000,
    1_000_000,
]

VAL_SIZE = 200_000

BATCH_SIZE = 1024
EMBEDDING_DIM = 32
LEARNING_RATE = 1e-3
EPOCHS = 10
PATIENCE = 2
SEED = 42


# ============================================================
# 2. Random Seed
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 3. Prepare One Fixed Validation Set
# ============================================================

def prepare_fixed_validation():
    total_rows = max(TRAIN_SIZE_LIST) + VAL_SIZE

    df = pd.read_csv(
        DATA_PATH,
        compression="gzip",
        nrows=total_rows,
    )

    df = df[CAT_COLS + [TARGET]].copy()
    df[CAT_COLS] = df[CAT_COLS].fillna("missing").astype(str)

    train_pool, val_df = train_test_split(
        df,
        test_size=VAL_SIZE,
        random_state=SEED,
        stratify=df[TARGET]
    )

    train_pool = (
        train_pool
        .sample(frac=1.0, random_state=SEED)
        .reset_index(drop=True)
    )

    val_df = val_df.reset_index(drop=True)

    return train_pool, val_df


# ============================================================
# 4. Prepare DataLoader for Current Training Size
# ============================================================

def prepare_scale_loaders(train_pool, val_df, train_size):
    train_df = (
        train_pool
        .iloc[:train_size]
        .copy()
        .reset_index(drop=True)
    )

    feature_maps, num_features = build_feature_maps(
        train_df,
        CAT_COLS,
        UNK_TOKEN,
    )

    train_dataset = AvazuFMDataset(
        train_df,
        feature_maps,
        CAT_COLS,
        TARGET,
        UNK_TOKEN,
    )

    val_dataset = AvazuFMDataset(
        val_df,
        feature_maps,
        CAT_COLS,
        TARGET,
        UNK_TOKEN,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    return train_loader, val_loader, num_features, train_df


# ============================================================
# 5. Train One Epoch
# ============================================================

def train_one_epoch(model, train_loader, criterion, optimizer, device):
    model.train()

    total_loss = 0.0
    total_samples = 0

    for batch_x, batch_y in train_loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        optimizer.zero_grad()

        logits = model(batch_x)
        loss = criterion(logits, batch_y)

        loss.backward()
        optimizer.step()

        batch_size = batch_x.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    average_loss = total_loss / total_samples
    return average_loss


# ============================================================
# 6. Validation
# ============================================================

def evaluate(model, val_loader, criterion, device):
    model.eval()

    total_loss = 0.0
    total_samples = 0

    all_labels = []
    all_probs = []

    with torch.no_grad():
        for batch_x, batch_y in val_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            probs = torch.sigmoid(logits)

            batch_size = batch_x.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            all_labels.extend(batch_y.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    average_loss = total_loss / total_samples
    auc = roc_auc_score(all_labels, all_probs)
    val_logloss = log_loss(all_labels, all_probs)

    return average_loss, auc, val_logloss


# ============================================================
# 7. Main Experiment
# ============================================================

def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    set_seed(SEED)

    train_pool, val_df = prepare_fixed_validation()

    print(f"Training Pool Size: {len(train_pool):,}")
    print(f"Fixed Validation Size: {len(val_df):,}")
    print(f"Fixed Validation CTR: {val_df[TARGET].mean():.4f}")

    data_size_results = []

    for train_size in TRAIN_SIZE_LIST:
        print("\n" + "=" * 80)
        print(
            f"Start Training Size Experiment: "
            f"TRAIN_SIZE = {train_size:,}"
        )
        print("=" * 80)

        set_seed(SEED)

        (
            train_loader,
            val_loader,
            num_features,
            train_df,
        ) = prepare_scale_loaders(
            train_pool=train_pool,
            val_df=val_df,
            train_size=train_size,
        )

        print(f"Training Size: {len(train_df):,}")
        print(f"Validation Size: {len(val_df):,}")
        print(f"Train CTR: {train_df[TARGET].mean():.4f}")
        print(f"Validation CTR: {val_df[TARGET].mean():.4f}")
        print("Number of features:", num_features)

        set_seed(SEED)

        model = FM(
            num_features=num_features,
            embedding_dim=EMBEDDING_DIM,
        ).to(device)

        criterion = nn.BCEWithLogitsLoss()

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=LEARNING_RATE,
        )

        best_auc = 0.0
        best_epoch = 0
        best_logloss = None
        best_val_loss = None

        min_logloss = float("inf")
        min_logloss_epoch = 0

        patience_counter = 0

        for epoch in range(EPOCHS):
            train_loss = train_one_epoch(
                model=model,
                train_loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                device=device,
            )

            val_loss, val_auc, val_logloss = evaluate(
                model=model,
                val_loader=val_loader,
                criterion=criterion,
                device=device,
            )

            print(
                f"Train Size:{train_size:,} | "
                f"Epoch {epoch + 1}/{EPOCHS} | "
                f"Train Loss:{train_loss:.4f} | "
                f"Val Loss:{val_loss:.4f} | "
                f"Val AUC:{val_auc:.4f} | "
                f"Val LogLoss:{val_logloss:.4f}"
            )

            if val_logloss < min_logloss:
                min_logloss = val_logloss
                min_logloss_epoch = epoch + 1

            if val_auc > best_auc:
                best_auc = val_auc
                best_epoch = epoch + 1
                best_logloss = val_logloss
                best_val_loss = val_loss
                patience_counter = 0

                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "num_features": num_features,
                        "embedding_dim": EMBEDDING_DIM,
                        "train_size": train_size,
                        "val_size": VAL_SIZE,
                        "batch_size": BATCH_SIZE,
                        "learning_rate": LEARNING_RATE,
                        "best_auc": best_auc,
                        "best_epoch": best_epoch,
                        "best_logloss": best_logloss,
                        "seed": SEED,
                    },
                    f"best_fm_fixed_val_train_{train_size}.pt",
                )

            else:
                patience_counter += 1

                print(
                    f"No Improvement. "
                    f"Early stopping counter: "
                    f"{patience_counter}/{PATIENCE}"
                )

                if patience_counter >= PATIENCE:
                    print(
                        f"Early stopping triggered at "
                        f"epoch {epoch + 1}"
                    )
                    break

        data_size_results.append(
            {
                "train_size": train_size,
                "val_size": VAL_SIZE,
                "num_features": num_features,
                "embedding_dim": EMBEDDING_DIM,
                "best_epoch": best_epoch,
                "best_auc": best_auc,
                "logloss_at_best_auc": best_logloss,
                "best_val_loss": best_val_loss,
                "min_logloss": min_logloss,
                "min_logloss_epoch": min_logloss_epoch,
            }
        )

        print("\n" + "-" * 80)
        print(f"Training Size = {train_size:,} Finished")
        print(f"Number of Features: {num_features}")
        print(f"Best AUC Epoch: {best_epoch}")
        print(f"Best Validation AUC: {best_auc:.4f}")
        print(f"LogLoss at Best-AUC Epoch: {best_logloss:.4f}")
        print(
            f"Minimum Validation LogLoss: "
            f"{min_logloss:.4f} "
            f"(Epoch {min_logloss_epoch})"
        )
        print("-" * 80)

    print("\n" + "=" * 100)
    print(
        "FM Fixed-Validation Training-Size Sensitivity Results"
    )
    print("=" * 100)

    for result in data_size_results:
        print(
            f"Train Size:{result['train_size']:>10,} | "
            f"Val Size:{result['val_size']:>8,} | "
            f"Features:{result['num_features']:>7} | "
            f"Best Epoch:{result['best_epoch']:>2} | "
            f"AUC:{result['best_auc']:.4f} | "
            f"LogLoss@BestAUC:{result['logloss_at_best_auc']:.4f} | "
            f"Min LogLoss:{result['min_logloss']:.4f}"
        )

    results_df = pd.DataFrame(data_size_results)

    results_df.to_csv(
        "fm_fixed_validation_scale_results.csv",
        index=False,
    )

    print(
        "\nExperiment results saved to: "
        "fm_fixed_validation_scale_results.csv"
    )


# ============================================================
# 8. Run
# ============================================================

if __name__ == "__main__":
    main()
