
from pathlib import Path
from collections import Counter
from PIL import Image
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

IMAGE_DIR = ROOT / "data/iu_xray/raw/images"
CSV_FILE = ROOT / "results/multimodal_candidates.csv"
OUTPUT = ROOT / "results/multimodal_validated.csv"

df = pd.read_csv(CSV_FILE)

files = list(IMAGE_DIR.rglob("*.png"))
counts = Counter(p.name for p in files)

duplicates = [
    name for name, count in counts.items()
    if count > 1
]

images = {
    p.name: p for p in files
    if counts[p.name] == 1
}

valid_images = set()
corrupted = []

print("Validation des images en cours...")

for i, (name, path) in enumerate(images.items(), 1):
    try:
        with Image.open(path) as img:
            img.verify()

        with Image.open(path) as img:
            img.load()

        valid_images.add(name)

    except Exception:
        corrupted.append(name)

    if i % 1000 == 0:
        print(f"Images inspectees : {i}/{len(images)}")

expected = set(df["image_filename"])
missing = expected - set(counts)

validated = df[
    df["image_filename"].isin(valid_images)
].copy()

validated["image_path"] = validated["image_filename"].map(
    lambda name: images[name].relative_to(ROOT).as_posix()
)

validated.to_csv(OUTPUT, index=False)

print("\n=== IMAGE VALIDATION ===")
print("Total PNG:", len(files))
print("Valid images:", len(valid_images))
print("Corrupted images:", len(corrupted))
print("Duplicate filenames:", len(duplicates))
print("Missing candidate images:", len(missing))
print("Validated pairs:", len(validated))
print("Validated reports:", validated["report_id"].nunique())

print("\nOutput:", OUTPUT)
