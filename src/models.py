
import torch
import torch.nn as nn

from torchvision.models import resnet18, ResNet18_Weights
from torch.nn.utils.rnn import pack_padded_sequence


# Encodeur image
class ImageEncoder(nn.Module):

    def __init__(self, pretrained=True):
        super().__init__()

        weights = (
            ResNet18_Weights.DEFAULT if pretrained else None
        )

        self.cnn = resnet18(weights=weights)
        self.cnn.fc = nn.Identity()

        if pretrained:
            for param in self.cnn.parameters():
                param.requires_grad = False

        self.projection = nn.Linear(512, 128)

    def forward(self, images, mask):

        b, v, c, h, w = images.shape

        if not any(p.requires_grad for p in self.cnn.parameters()):
            self.cnn.eval()

        features = self.cnn(images.reshape(b*v, c, h, w))
        features = features.reshape(b, v, 512)

        mask = mask.unsqueeze(-1).float()

        pooled = (
            (features * mask).sum(dim=1)
            / mask.sum(dim=1).clamp(min=1)
        )

        return self.projection(pooled)


# Encodeur texte
class TextEncoder(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size, 64, padding_idx=0
        )

        self.lstm = nn.LSTM(
            64, 64,
            batch_first=True,
            bidirectional=True
        )

    def forward(self, text):

        lengths = text.ne(0).sum(dim=1).clamp(min=1)

        embedded = self.embedding(text)

        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        _, (hidden, _) = self.lstm(packed)

        return torch.cat(
            [hidden[-2], hidden[-1]], dim=1
        )


# M1 : Image uniquement
class ImageOnly(nn.Module):

    def __init__(self, pretrained=True):
        super().__init__()
        self.encoder = ImageEncoder(pretrained)
        self.classifier = nn.Linear(128, 3)

    def forward(self, batch):

        x = self.encoder(
            batch["images"],
            batch["image_mask"]
        )

        return self.classifier(x)


# M2 : Texte uniquement
class TextOnly(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()
        self.encoder = TextEncoder(vocab_size)
        self.classifier = nn.Linear(128, 3)

    def forward(self, batch):

        x = self.encoder(batch["text"])

        return self.classifier(x)


# M3 : Fusion simple
class SimpleFusion(nn.Module):

    def __init__(self, vocab_size, pretrained=True):
        super().__init__()

        self.image = ImageEncoder(pretrained)
        self.text = TextEncoder(vocab_size)

        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 3)
        )

    def forward(self, batch):

        vi = self.image(
            batch["images"],
            batch["image_mask"]
        )

        vt = self.text(batch["text"])
        vt = vt * batch["text_mask"].unsqueeze(1)

        return self.classifier(
            torch.cat([vi, vt], dim=1)
        )


# M4 : Fusion avancee GMU
class GMUFusion(nn.Module):

    def __init__(self, vocab_size, pretrained=True):
        super().__init__()

        self.image = ImageEncoder(pretrained)
        self.text = TextEncoder(vocab_size)

        self.gate = nn.Linear(256, 128)
        self.classifier = nn.Linear(128, 3)

    def forward(self, batch):

        vi = torch.tanh(self.image(
            batch["images"],
            batch["image_mask"]
        ))

        vt = torch.tanh(self.text(batch["text"]))

        z = torch.sigmoid(
            self.gate(torch.cat([vi, vt], dim=1))
        )

        # Si le texte est absent, utiliser l'image
        z = torch.where(
            batch["text_mask"].unsqueeze(1),
            z,
            torch.ones_like(z)
        )

        fused = z * vi + (1 - z) * vt

        return self.classifier(fused)
