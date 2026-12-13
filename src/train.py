
import argparse
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    f1_score,
    roc_auc_score,
    average_precision_score
)

from tqdm import tqdm

from multimodal_dataset import create_loaders, CLASSES
from models import (
    ImageOnly,
    TextOnly,
    SimpleFusion,
    GMUFusion
)

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "results" / "training"
OUTPUT.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion,
              optimizer=None, max_batches=None):

    training = optimizer is not None
    model.train(training)

    total_loss = 0
    total_samples = 0

    all_labels = []
    all_probs = []

    progress = tqdm(loader, leave=False)

    for i, batch in enumerate(progress):

        if max_batches and i >= max_batches:
            break

        batch = {
            k: v.to(DEVICE)
            if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }

        labels = batch["labels"]

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):

            logits = model(batch)
            loss = criterion(logits, labels)

            if training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * len(labels)
        total_samples += len(labels)

        all_labels.append(
            labels.detach().cpu().numpy()
        )

        all_probs.append(
            torch.sigmoid(logits).detach().cpu().numpy()
        )

        progress.set_postfix(
            loss=f"{loss.item():.4f}"
        )

    y_true = np.concatenate(all_labels)
    y_prob = np.concatenate(all_probs)
    y_pred = (y_prob >= 0.5).astype(int)

    aucs = []
    aps = []

    for j in range(len(CLASSES)):
        if len(np.unique(y_true[:, j])) == 2:
            aucs.append(
                roc_auc_score(y_true[:, j], y_prob[:, j])
            )
            aps.append(
                average_precision_score(
                    y_true[:, j], y_prob[:, j]
                )
            )

    return {
        "loss": total_loss / total_samples,
        "f1_macro": f1_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ),
        "auroc_macro": np.mean(aucs) if aucs else float("nan"),
        "auprc_macro": np.mean(aps) if aps else float("nan"),
        "evaluated_classes": len(aucs)
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["image", "text", "simple", "gmu"],
        default="gmu"
    )

    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-batches", type=int, default=None)

    args = parser.parse_args()

    set_seed(args.seed)

    print("Device:", DEVICE)
    print("Model:", args.model)
    print("Seed:", args.seed)

    loaders, vocab = create_loaders(args.batch_size)

    factories = {
        "image": lambda: ImageOnly(),
        "text": lambda: TextOnly(len(vocab)),
        "simple": lambda: SimpleFusion(len(vocab)),
        "gmu": lambda: GMUFusion(len(vocab))
    }

    model = factories[args.model]().to(DEVICE)

    # Ponderation des classes minoritaires
    # Calculee uniquement sur TRAIN
    df = pd.read_csv(
        ROOT / "results" / "splits" / "train.csv"
    ).drop_duplicates("report_id")

    positives = df[CLASSES].sum().values
    negatives = len(df) - positives

    pos_weight = torch.tensor(
        negatives / np.maximum(positives, 1),
        dtype=torch.float32,
        device=DEVICE
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight
    )

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=0.001
    )

    history = []
    best_loss = float("inf")

    mode = (
        f"pilot_{args.max_batches}"
        if args.max_batches else "full"
    )

    name = f"{args.model}_seed{args.seed}_{mode}"

    start = time.time()

    for epoch in range(1, args.epochs + 1):

        print(f"\nEpoch {epoch}/{args.epochs}")

        train_metrics = run_epoch(
            model,
            loaders["train"],
            criterion,
            optimizer,
            args.max_batches
        )

        val_metrics = run_epoch(
            model,
            loaders["val"],
            criterion
        )

        print("TRAIN:", train_metrics)
        print("VAL:", val_metrics)

        row = {"epoch": epoch}

        row.update({
            f"train_{k}": v
            for k, v in train_metrics.items()
        })

        row.update({
            f"val_{k}": v
            for k, v in val_metrics.items()
        })

        history.append(row)

        if val_metrics["loss"] < best_loss:

            best_loss = val_metrics["loss"]

            torch.save({
                "model": model.state_dict(),
                "vocab": vocab,
                "args": vars(args),
                "classes": CLASSES
            }, OUTPUT / f"{name}.pt")

            print("Best checkpoint saved!")

        pd.DataFrame(history).to_csv(
            OUTPUT / f"{name}.csv",
            index=False
        )

    print("\nTraining completed!")
    print("Duration:", round(time.time() - start, 2), "seconds")
    print("Results:", OUTPUT)


if __name__ == "__main__":
    main()
