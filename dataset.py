"""
dataset.py - Data loading, preprocessing, vocabulary building, and PyTorch Dataset/DataLoader
for the IMDB Movie Review Sentiment Analysis project.
"""

import re
import os
import json
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.model_selection import train_test_split

import torch
from torch.utils.data import Dataset, DataLoader


# ---------------------------------------------------------------------------
# Text Cleaning
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """Remove HTML tags, URLs, and non-alphabetic characters; lowercase."""
    text = re.sub(r"<.*?>", " ", text)           # strip HTML tags
    text = re.sub(r"http\S+", " ", text)          # strip URLs
    text = re.sub(r"[^a-zA-Z\s]", " ", text)      # keep only letters
    text = re.sub(r"\s+", " ", text).strip()       # collapse whitespace
    return text.lower()


# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

class Vocabulary:
    """Word-level vocabulary with special tokens for padding and unknowns."""

    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"

    def __init__(self, max_size: int = 25_000):
        self.max_size = max_size
        self.word2idx: dict[str, int] = {}
        self.idx2word: dict[int, str] = {}

    def build(self, texts: list[str]) -> "Vocabulary":
        """Build vocabulary from a list of *already-cleaned* text strings."""
        counter = Counter()
        for text in texts:
            counter.update(text.split())

        # Reserve index 0 for PAD and 1 for UNK
        self.word2idx = {self.PAD_TOKEN: 0, self.UNK_TOKEN: 1}
        for word, _ in counter.most_common(self.max_size - 2):
            self.word2idx[word] = len(self.word2idx)

        self.idx2word = {i: w for w, i in self.word2idx.items()}
        return self

    def encode(self, text: str) -> list[int]:
        """Convert a cleaned text string to a list of integer indices."""
        unk = self.word2idx[self.UNK_TOKEN]
        return [self.word2idx.get(w, unk) for w in text.split()]

    def save(self, path: str) -> None:
        """Persist vocabulary to a JSON file."""
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.word2idx, f)

    def load(self, path: str) -> "Vocabulary":
        """Load vocabulary from a JSON file."""
        with open(path, "r", encoding="utf-8") as f:
            self.word2idx = json.load(f)
        self.idx2word = {i: w for w, i in self.word2idx.items()}
        return self

    def __len__(self) -> int:
        return len(self.word2idx)


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------

class IMDBDataset(Dataset):
    """PyTorch Dataset that yields (sequence_tensor, label) pairs."""

    def __init__(self, sequences: np.ndarray, labels: np.ndarray):
        self.sequences = torch.tensor(sequences, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return self.sequences[idx], self.labels[idx]


# ---------------------------------------------------------------------------
# Pad / Truncate
# ---------------------------------------------------------------------------

def pad_sequences(sequences: list[list[int]], max_len: int = 256) -> np.ndarray:
    """Pad (with 0) or truncate each sequence to *max_len*."""
    result = np.zeros((len(sequences), max_len), dtype=np.int64)
    for i, seq in enumerate(sequences):
        length = min(len(seq), max_len)
        result[i, :length] = seq[:length]
    return result


# ---------------------------------------------------------------------------
# Public API — prepare everything
# ---------------------------------------------------------------------------

def prepare_data(
    data_dir: str = "data",
    max_vocab: int = 25_000,
    max_len: int = 256,
    batch_size: int = 64,
    random_state: int = 42,
):
    """
    Load the Kaggle IMDB CSV, preprocess, build vocab, and return
    DataLoaders for train / val / test splits (80 / 10 / 10).

    Returns
    -------
    train_loader, val_loader, test_loader, vocab
    """
    # --- locate CSV ---
    csv_path = os.path.join(data_dir, "IMDB Dataset.csv")
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(
            f"Dataset not found at '{csv_path}'.\n"
            "Please download 'IMDB Dataset.csv' from Kaggle and place it in "
            f"the '{data_dir}/' folder.  See readme.txt for instructions."
        )

    print(f"[dataset] Loading {csv_path} ...")
    df = pd.read_csv(csv_path)

    # --- clean text ---
    print("[dataset] Cleaning reviews ...")
    df["clean"] = df["review"].apply(clean_text)

    # --- encode labels ---
    df["label"] = (df["sentiment"] == "positive").astype(int)

    # --- train / val / test split ---
    texts = df["clean"].tolist()
    labels = df["label"].values

    X_train, X_temp, y_train, y_temp = train_test_split(
        texts, labels, test_size=0.2, random_state=random_state, stratify=labels
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=random_state, stratify=y_temp
    )

    print(f"[dataset] Splits -> train: {len(X_train)}, val: {len(X_val)}, test: {len(X_test)}")

    # --- build vocabulary on training data only ---
    vocab = Vocabulary(max_size=max_vocab)
    vocab.build(X_train)
    print(f"[dataset] Vocabulary size: {len(vocab)}")

    # --- encode & pad ---
    train_seq = pad_sequences([vocab.encode(t) for t in X_train], max_len)
    val_seq   = pad_sequences([vocab.encode(t) for t in X_val],   max_len)
    test_seq  = pad_sequences([vocab.encode(t) for t in X_test],  max_len)

    # --- DataLoaders ---
    train_loader = DataLoader(
        IMDBDataset(train_seq, y_train), batch_size=batch_size, shuffle=True
    )
    val_loader = DataLoader(
        IMDBDataset(val_seq, y_val), batch_size=batch_size
    )
    test_loader = DataLoader(
        IMDBDataset(test_seq, y_test), batch_size=batch_size
    )

    return train_loader, val_loader, test_loader, vocab
