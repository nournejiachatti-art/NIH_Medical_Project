
from pathlib import Path
import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "results/multimodal_validated.csv"
OUTPUT = ROOT / "results/splits"
OUTPUT.mkdir(parents=True, exist_ok=True)

SEED = 42

CLASSES = [
    "cardiomegaly",
    "atelectasis",
    "pleural_effusion"
]

# 1. Charger le dataset valide
df = pd.read_csv(INPUT)

# 2. Verifier la coherence des labels par rapport
assert df.groupby("report_id")[CLASSES].nunique().le(1).all().all()

# 3. Une ligne par rapport medical
reports = df.drop_duplicates("report_id").copy()
reports = reports.sort_values("report_id").reset_index(drop=True)

X = reports[["report_id"]].values
y = reports[CLASSES].values

# 4. Separation Train (70%) / Temp (30%)
splitter = MultilabelStratifiedShuffleSplit(
    n_splits=1,
    test_size=0.30,
    random_state=SEED
)

train_idx, temp_idx = next(splitter.split(X, y))

train_reports = reports.iloc[train_idx]
temp_reports = reports.iloc[temp_idx].reset_index(drop=True)

# 5. Separation Validation (15%) / Test (15%)
splitter_temp = MultilabelStratifiedShuffleSplit(
    n_splits=1,
    test_size=0.50,
    random_state=SEED
)

val_idx, test_idx = next(
    splitter_temp.split(
        temp_reports[["report_id"]].values,
        temp_reports[CLASSES].values
    )
)

val_reports = temp_reports.iloc[val_idx]
test_reports = temp_reports.iloc[test_idx]

# 6. Recuperer les identifiants
train_ids = set(train_reports["report_id"])
val_ids = set(val_reports["report_id"])
test_ids = set(test_reports["report_id"])

# 7. Verification anti-data leakage
assert train_ids.isdisjoint(val_ids)
assert train_ids.isdisjoint(test_ids)
assert val_ids.isdisjoint(test_ids)

assert train_ids | val_ids | test_ids == set(reports["report_id"])

print("Data Leakage Check: PASSED")

# 8. Recuperer toutes les images de chaque rapport
splits = {
    "train": df[df["report_id"].isin(train_ids)],
    "val": df[df["report_id"].isin(val_ids)],
    "test": df[df["report_id"].isin(test_ids)]
}

assert sum(len(data) for data in splits.values()) == len(df)

# 9. Sauvegarder et afficher les statistiques
for name, data in splits.items():

    data.to_csv(OUTPUT / f"{name}.csv", index=False)

    unique_reports = data.drop_duplicates("report_id")

    print(f"\n=== {name.upper()} SET ===")
    print("Reports:", len(unique_reports))
    print("Images:", len(data))

    print("\nPositive reports:")

    for label in CLASSES:
        count = int(unique_reports[label].sum())
        percentage = 100 * count / len(unique_reports)

        print(f"{label}: {count} ({percentage:.2f}%)")

    print(
        "Missing indications:",
        unique_reports["indication"].fillna("").str.strip().eq("").sum()
    )

print("\nSplitting completed successfully!")
print("Output:", OUTPUT)
