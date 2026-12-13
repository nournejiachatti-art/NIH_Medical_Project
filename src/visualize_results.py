
from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
TRAINING = ROOT / "results" / "training"
OUTPUT = ROOT / "results" / "figures"

OUTPUT.mkdir(parents=True, exist_ok=True)

NAMES = {
    "image": "Image Only",
    "text": "Text Only",
    "simple": "Simple Fusion",
    "gmu": "GMU Fusion"
}

plt.style.use("seaborn-v0_8-whitegrid")

for mode in ["pilot_50", "full"]:

    histories = {}
    best_results = []

    for model, label in NAMES.items():

        path = TRAINING / f"{model}_seed42_{mode}.csv"

        if not path.exists():
            continue

        df = pd.read_csv(path)

        histories[label] = df

        best = df.loc[df["val_loss"].idxmin()]

        best_results.append({
            "Model": label,
            "AUROC": best["val_auroc_macro"],
            "AUPRC": best["val_auprc_macro"],
            "F1": best["val_f1_macro"]
        })

        # Learning curves
        fig, ax = plt.subplots(figsize=(8, 5))

        ax.plot(
            df["epoch"], df["train_loss"],
            marker="o", label="Train"
        )

        ax.plot(
            df["epoch"], df["val_loss"],
            marker="o", label="Validation"
        )

        ax.set_title(f"{label} - Learning curves ({mode})")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend()

        fig.tight_layout()

        fig.savefig(
            OUTPUT / f"{model}_{mode}_loss.png",
            dpi=200
        )

        plt.close(fig)

    if not best_results:
        continue

    comparison = pd.DataFrame(best_results)

    comparison.to_csv(
        OUTPUT / f"comparison_{mode}.csv",
        index=False
    )

    ax = comparison.set_index("Model").plot(
        kind="bar",
        figsize=(10, 6),
        color=["#7955B5", "#B69CE0", "#4595A5"],
        rot=0
    )

    ax.set_title(f"Validation performance - {mode}")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)

    plt.tight_layout()

    plt.savefig(
        OUTPUT / f"comparison_{mode}.png",
        dpi=200
    )

    plt.close()

    print(f"\n=== {mode.upper()} ===")
    print(comparison.to_string(index=False))

print("\nFigures saved:", OUTPUT)

