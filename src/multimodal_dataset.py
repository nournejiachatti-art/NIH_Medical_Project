
import re
from pathlib import Path
from collections import Counter

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ROOT / "results" / "splits"

CLASSES = ["cardiomegaly", "atelectasis", "pleural_effusion"]
MAX_LENGTH = 64


# 1. Tokenisation du texte
def tokenize(text):
    return re.findall(r"\b\w+\b", str(text).lower())


# 2. Vocabulaire construit uniquement sur TRAIN
def build_vocab():
    df = pd.read_csv(SPLITS / "train.csv")
    df = df.drop_duplicates("report_id")

    counter = Counter()

    for text in df["indication"].fillna(""):
        counter.update(tokenize(text))

    vocab = {
        "<PAD>": 0,
        "<UNK>": 1,
        "<MISSING>": 2
    }

    for word, count in counter.items():
        if count >= 2:
            vocab[word] = len(vocab)

    return vocab


# 3. Encodage du texte
def encode_text(text, vocab):
    tokens = tokenize(text)

    if not tokens:
        ids = [vocab["<MISSING>"]]
    else:
        ids = [vocab.get(t, 1) for t in tokens]

    ids = ids[:MAX_LENGTH]
    ids += [0] * (MAX_LENGTH - len(ids))

    return torch.tensor(ids, dtype=torch.long)


# 4. Transformation des images
image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# 5. Dataset multimodal
class MultimodalDataset(Dataset):

    def __init__(self, split, vocab):
        self.df = pd.read_csv(SPLITS / f"{split}.csv")
        self.df["indication"] = (
            self.df["indication"].fillna("")
        )
        self.groups = list(self.df.groupby("report_id"))
        self.vocab = vocab

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, index):

        report_id, group = self.groups[index]
        row = group.iloc[0]

        images = []

        for path in group["image_path"]:
            with Image.open(ROOT / path) as img:
                images.append(
                    image_transform(img.convert("RGB"))
                )

        images = torch.stack(images)

        text = row["indication"].strip()

        labels = torch.tensor(
            row[CLASSES].astype(float).values,
            dtype=torch.float32
        )

        return {
            "report_id": report_id,
            "images": images,
            "text": encode_text(text, self.vocab),
            "labels": labels,
            "text_mask": torch.tensor(
                bool(text), dtype=torch.bool
            )
        }


# 6. Regroupement des examens dans un batch
def collate_fn(batch):

    batch_size = len(batch)
    max_views = max(len(x["images"]) for x in batch)

    images = torch.zeros(
        batch_size, max_views, 3, 224, 224
    )

    image_mask = torch.zeros(
        batch_size, max_views, dtype=torch.bool
    )

    for i, sample in enumerate(batch):
        n = len(sample["images"])
        images[i, :n] = sample["images"]
        image_mask[i, :n] = True

    return {
        "report_id": [x["report_id"] for x in batch],
        "images": images,
        "image_mask": image_mask,
        "text": torch.stack([x["text"] for x in batch]),
        "text_mask": torch.stack(
            [x["text_mask"] for x in batch]
        ),
        "labels": torch.stack([x["labels"] for x in batch])
    }


# 7. Construction des DataLoaders
def create_loaders(batch_size=4):

    vocab = build_vocab()
    loaders = {}

    for split in ["train", "val", "test"]:

        dataset = MultimodalDataset(split, vocab)

        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=0,
            collate_fn=collate_fn
        )

    return loaders, vocab


# 8. Test du Dataset
if __name__ == "__main__":

    loaders, vocab = create_loaders()

    print("Vocabulary size:", len(vocab))

    for name, loader in loaders.items():
        print(name, "reports:", len(loader.dataset))

    batch = next(iter(loaders["train"]))

    print("\n=== FIRST MULTIMODAL BATCH ===")

    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            print(key, ":", value.shape)
        else:
            print(key, ":", value)

    print("\nLabels:")
    print(batch["labels"])

    print("\nDataset test: PASSED")
