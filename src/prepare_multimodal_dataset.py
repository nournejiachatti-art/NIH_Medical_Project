
import csv
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent

REPORTS_DIR = (
    ROOT / "data" / "iu_xray" / "raw"
    / "reports" / "ecgen-radiology"
)

RESULTS_DIR = ROOT / "results"

TEXT_FILE = RESULTS_DIR / "iu_reports_preprocessed.csv"
PAIRS_FILE = RESULTS_DIR / "iu_image_report_pairs.csv"

OUTPUT_FILE = RESULTS_DIR / "multimodal_candidates.csv"

CLASSES = {
    "cardiomegaly": "cardiomegaly",
    "atelectasis": "pulmonary atelectasis",
    "pleural_effusion": "pleural effusion"
}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def extract_annotations():
    annotations = {}

    for path in REPORTS_DIR.glob("*.xml"):

        root = ET.parse(path).getroot()

        uid = root.find("uId")

        if uid is None:
            continue

        report_id = uid.get("id")

        terms = set()

        for element in root.findall(".//MeSH/major"):
            text = "".join(element.itertext())
            term = text.strip().lower().split("/")[0].strip()
            terms.add(term)

        annotations[report_id] = {
            name: int(mesh_term in terms)
            for name, mesh_term in CLASSES.items()
        }

    return annotations


def main():

    reports = {
        row["report_id"]: row
        for row in read_csv(TEXT_FILE)
    }

    pairs = read_csv(PAIRS_FILE)

    annotations = extract_annotations()

    rows = []

    for pair in pairs:

        report_id = pair["report_id"]

        if report_id not in reports:
            continue

        if report_id not in annotations:
            continue

        report = reports[report_id]

        rows.append({
            "report_id": report_id,
            "image_id": pair["image_id"],
            "image_filename": pair["image_filename"],
            "indication": report["indication"].strip(),
            **annotations[report_id]
        })

    columns = [
        "report_id",
        "image_id",
        "image_filename",
        "indication",
        *CLASSES.keys()
    ]

    with OUTPUT_FILE.open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:

        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    unique_reports = {
        row["report_id"]: row
        for row in rows
    }

    counts = Counter()

    for row in unique_reports.values():
        for name in CLASSES:
            counts[name] += row[name]

    print("\n=== MULTIMODAL DATASET ===")
    print("XML annotations:", len(annotations))
    print("Preprocessed reports:", len(reports))
    print("Candidate reports:", len(unique_reports))
    print("Image-report pairs:", len(rows))

    print("\n=== POSITIVE REPORTS ===")

    for name in CLASSES:
        print(name, ":", counts[name])

    missing_text = sum(
        not row["indication"]
        for row in unique_reports.values()
    )

    print("\nMissing indications:", missing_text)

    print("\nOutput:", OUTPUT_FILE)

    print("\n=== EXAMPLE ===")

    if rows:
        print(rows[0])


if __name__ == "__main__":
    main()
