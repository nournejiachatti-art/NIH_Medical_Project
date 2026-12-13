
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    confusion_matrix
)

from multimodal_dataset import create_loaders, CLASSES
from models import ImageOnly, TextOnly, SimpleFusion, GMUFusion

ROOT = Path(__file__).resolve().parent.parent
TRAINING = ROOT / "results" / "training"
OUTPUT = ROOT / "results" / "evaluation"

OUTPUT.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def evaluate(path):

    checkpoint = torch.load(
        path, map_location=DEVICE, weights_only=True
    )

    args = checkpoint["args"]
    vocab = checkpoint["vocab"]
    name = args["model"]

    loaders, current_vocab = create_loaders(
        args["batch_size"]
    )

    assert vocab == current_vocab
    assert checkpoint["classes"] == CLASSES

    factories = {
        "image": lambda: ImageOnly(False),
        "text": lambda: TextOnly(len(vocab)),
        "simple": lambda: SimpleFusion(len(vocab), False),
        "gmu": lambda: GMUFusion(len(vocab), False)
    }

    model = factories[name]().to(DEVICE)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    all_labels = []
    all_probs = []

    with torch.inference_mode():

        for batch in loaders["test"]:

            batch = {
                k: v.to(DEVICE)
                if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }

            logits = model(batch)
            probs = torch.sigmoid(logits)

            all_labels.append(
                batch["labels"].cpu().numpy()
            )

            all_probs.append(
                probs.cpu().numpy()
            )

    y_true = np.concatenate(all_labels)
    y_prob = np.concatenate(all_probs)
    y_pred = (y_prob >= 0.5).astype(int)

    rows = []

    for j, label in enumerate(CLASSES):

        yt = y_true[:, j]
        yp = y_pred[:, j]
        prob = y_prob[:, j]

        tn, fp, fn, tp = confusion_matrix(
            yt, yp, labels=[0, 1]
        ).ravel()

        rows.append({
            "model": name,
            "seed": args["seed"],
            "pathology": label,
            "auroc": roc_auc_score(yt, prob),
            "auprc": average_precision_score(yt, prob),
            "f1": f1_score(yt, yp, zero_division=0),
            "precision": precision_score(
                yt, yp, zero_division=0
            ),
            "recall": recall_score(
                yt, yp, zero_division=0
            ),
            "TP": tp,
            "TN": tn,
            "FP": fp,
            "FN": fn
        })

    results = pd.DataFrame(rows)

    print("\n===", path.stem, "===")
    print(results.to_string(index=False))

    results.to_csv(
        OUTPUT / f"{path.stem}_test.csv",
        index=False
    )

    return {
        "model": name,
        "seed": args["seed"],
        "auroc_macro": results["auroc"].mean(),
        "auprc_macro": results["auprc"].mean(),
        "f1_macro": results["f1"].mean(),
        "precision_macro": results["precision"].mean(),
        "recall_macro": results["recall"].mean()
    }


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()

    if not args.final:
        parser.error(
            "Use --final only after training and model selection."
        )

    checkpoints = sorted(TRAINING.glob("*_full.pt"))

    if not checkpoints:
        raise RuntimeError("No full checkpoints found.")

    results = []

    for path in checkpoints:
        results.append(evaluate(path))

    summary = pd.DataFrame(results)

    summary.to_csv(
        OUTPUT / "test_comparison.csv",
        index=False
    )

    print("\n=== FINAL COMPARISON ===")
    print(summary.to_string(index=False))
