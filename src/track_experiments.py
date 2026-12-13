
import re
from pathlib import Path

import mlflow
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TRAINING = ROOT / "results" / "training"

mlflow.set_tracking_uri("sqlite:///mlflow.db")

mlflow.set_experiment(
    "NIH_Multimodal_Classification"
)

client = mlflow.tracking.MlflowClient()

experiment = client.get_experiment_by_name(
    "NIH_Multimodal_Classification"
)

for path in sorted(TRAINING.glob("*.csv")):

    match = re.fullmatch(
        r"(image|text|simple|gmu)_seed(\d+)_(full|pilot_\d+)",
        path.stem
    )

    if not match:
        continue

    model, seed, mode = match.groups()

    df = pd.read_csv(path)

    if df.empty:
        continue

    # Eviter les doublons lors des imports
    run_name = f"{path.stem}_epochs{len(df)}"

    existing = client.search_runs(
        [experiment.experiment_id],
        filter_string=(
            f"tags.mlflow.runName = '{run_name}'"
        )
    )

    if existing:
        print("Already imported:", run_name)
        continue

    with mlflow.start_run(run_name=run_name):

        mlflow.log_params({
            "model": model,
            "seed": int(seed),
            "mode": mode,
            "epochs_recorded": len(df),
            "batch_size": 4,
            "learning_rate": 0.001,
            "optimizer": "Adam",
            "loss": "Weighted BCEWithLogitsLoss",
            "threshold": 0.5,
            "image_size": 224,
            "max_text_length": 64,
            "train_reports": 2678,
            "val_reports": 574,
            "test_reports": 574
        })

        for _, row in df.iterrows():

            epoch = int(row["epoch"])

            metrics = {
                col: float(row[col])
                for col in df.columns
                if col != "epoch"
                and pd.notna(row[col])
            }

            mlflow.log_metrics(
                metrics, step=epoch
            )

        best = df.loc[df["val_loss"].idxmin()]

        mlflow.log_metrics({
            "best_val_loss": float(best["val_loss"]),
            "best_val_auroc": float(best["val_auroc_macro"]),
            "best_val_auprc": float(best["val_auprc_macro"]),
            "best_val_f1": float(best["val_f1_macro"])
        })

        mlflow.log_artifact(str(path))

        # Importer uniquement les checkpoints
        # des experiences terminees
        completed = mode.startswith("pilot") or len(df) >= 5

        checkpoint = path.with_suffix(".pt")

        if completed and checkpoint.exists():
            mlflow.log_artifact(
                str(checkpoint),
                artifact_path="checkpoints"
            )

        print("Imported:", run_name)

print("\nMLflow tracking completed!")
