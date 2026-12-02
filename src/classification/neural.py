"""Custom neural network architectures trained from scratch for CivicLens (PyTorch MPS/CPU)."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.preprocessing.pipeline import tokenize_multilingual


class Vocab:
    """Reproducible token-to-id vocabulary with <PAD> and <UNK>."""

    def __init__(self, max_size: int = 20000, min_freq: int = 2) -> None:
        self.max_size = max_size
        self.min_freq = min_freq
        self.stoi: dict[str, int] = {"<PAD>": 0, "<UNK>": 1}
        self.itos: list[str] = ["<PAD>", "<UNK>"]

    def fit(self, texts: list[str]) -> "Vocab":
        counts: Counter[str] = Counter()
        for t in texts:
            counts.update(tok.lower() for tok in tokenize_multilingual(t))
        for tok, freq in counts.most_common(self.max_size - 2):
            if freq >= self.min_freq and tok not in self.stoi:
                self.stoi[tok] = len(self.itos)
                self.itos.append(tok)
        return self

    def encode(self, text: str, max_len: int = 64) -> list[int]:
        ids = [self.stoi.get(tok.lower(), 1) for tok in tokenize_multilingual(text)[:max_len]]
        if len(ids) < max_len:
            ids.extend([0] * (max_len - len(ids)))
        return ids

    def batch_encode(self, texts: list[str], max_len: int = 64) -> torch.Tensor:
        return torch.tensor([self.encode(t, max_len=max_len) for t in texts], dtype=torch.long)

    def __len__(self) -> int:
        return len(self.itos)


class TextCNN(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, num_classes: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(embed_dim, 64, kernel_size=k, padding=k // 2) for k in (2, 3, 4)])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(64 * 3, num_classes)

    def forward_from_embeddings(self, emb: torch.Tensor) -> torch.Tensor:
        x = emb.transpose(1, 2)  # (B, E, L)
        pooled = [torch.relu(conv(x)).max(dim=2).values for conv in self.convs]
        cat = self.dropout(torch.cat(pooled, dim=1))
        return self.fc(cat)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_from_embeddings(self.embedding(x))


class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int, num_classes: int, bidirectional: bool = False, dropout: float = 0.3) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=bidirectional)
        out_dim = hidden_dim * (2 if bidirectional else 1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(out_dim, num_classes)

    def forward_from_embeddings(self, emb: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(emb)
        pooled = out.mean(dim=1)
        return self.fc(self.dropout(pooled))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_from_embeddings(self.embedding(x))


class BiLSTMAttentionClassifier(nn.Module):
    """BiLSTM with additive Bahdanau-style self-attention and IG embedding support."""

    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int, num_classes: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.bilstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.attn_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.attn_v = nn.Linear(hidden_dim, 1, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward_from_embeddings(self, emb: torch.Tensor, return_attn: bool = False):
        h, _ = self.bilstm(emb)  # (B, L, 2H)
        scores = self.attn_v(torch.tanh(self.attn_proj(h))).squeeze(-1)  # (B, L)
        alpha = torch.softmax(scores, dim=1)
        context = torch.bmm(alpha.unsqueeze(1), h).squeeze(1)  # (B, 2H)
        logits = self.fc(self.dropout(context))
        if return_attn:
            return logits, alpha
        return logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_from_embeddings(self.embedding(x))


def train_neural_classifier(
    model: nn.Module,
    X_train: torch.Tensor,
    y_train: np.ndarray,
    X_val: torch.Tensor,
    y_val: np.ndarray,
    device: torch.device,
    epochs: int = 8,
    batch_size: int = 64,
    lr: float = 1e-3,
    class_weights: np.ndarray | None = None,
    patience: int = 3,
) -> dict[str, Any]:
    """Train a PyTorch sequence classifier with early stopping on validation loss."""
    model.to(device)
    weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device) if class_weights is not None else None
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    train_ds = TensorDataset(X_train, torch.tensor(y_train, dtype=torch.long))
    val_ds = TensorDataset(X_val, torch.tensor(y_val, dtype=torch.long))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    best_val_loss = float("inf")
    best_state = None
    no_improve = 0
    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(by)
        train_loss = total_loss / max(len(train_ds), 1)

        model.eval()
        val_loss_sum = 0.0
        correct = 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                logits = model(bx)
                val_loss_sum += float(criterion(logits, by).item()) * len(by)
                correct += int((logits.argmax(dim=1) == by).sum().item())
        val_loss = val_loss_sum / max(len(val_ds), 1)
        val_acc = correct / max(len(val_ds), 1)

        history["train_loss"].append(round(train_loss, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["val_acc"].append(round(val_acc, 4))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)
    return history


def predict_neural_logits(model: nn.Module, X: torch.Tensor, device: torch.device, batch_size: int = 128) -> np.ndarray:
    model.eval()
    loader = DataLoader(TensorDataset(X), batch_size=batch_size, shuffle=False)
    outs = []
    with torch.no_grad():
        for (bx,) in loader:
            bx = bx.to(device)
            outs.append(model(bx).detach().cpu().numpy())
    return np.vstack(outs)
