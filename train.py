"""
train.py - Training loop with validation, early stopping, and model checkpointing.
"""

import os
import torch
import torch.nn as nn
from model import SentimentLSTM


def train_model(
    train_loader,
    val_loader,
    vocab_size: int,
    embed_dim: int = 128,
    hidden_dim: int = 128,
    num_layers: int = 2,
    dropout: float = 0.3,
    lr: float = 1e-3,
    epochs: int = 5,
    patience: int = 3,
    save_dir: str = "models",
    device: str | None = None,
):
    """
    Train the SentimentLSTM model.

    Parameters
    ----------
    train_loader : DataLoader for training set
    val_loader   : DataLoader for validation set
    vocab_size   : size of the vocabulary (including PAD & UNK)
    epochs       : maximum number of training epochs
    patience     : early-stopping patience (epochs without improvement)
    save_dir     : directory to save the best checkpoint
    device       : 'cuda', 'cpu', or None (auto-detect)

    Returns
    -------
    model : the trained SentimentLSTM (loaded from best checkpoint)
    history : dict with lists of train_loss, val_loss, val_acc per epoch
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[train] Using device: {device}")

    # --- model, loss, optimiser ---
    model = SentimentLSTM(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)

    criterion = nn.BCELoss()
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"[train] Model parameters: {total_params:,}")

    os.makedirs(save_dir, exist_ok=True)
    best_path = os.path.join(save_dir, "best_model.pt")

    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_val_loss = float("inf")
    epochs_no_improve = 0

    # --- training loop ---
    for epoch in range(1, epochs + 1):
        # ---- train phase ----
        model.train()
        running_loss = 0.0
        for sequences, labels in train_loader:
            sequences, labels = sequences.to(device), labels.to(device)

            optimiser.zero_grad()
            preds = model(sequences)
            loss = criterion(preds, labels)
            loss.backward()
            optimiser.step()

            running_loss += loss.item() * sequences.size(0)

        train_loss = running_loss / len(train_loader.dataset)

        # ---- validation phase ----
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"  Epoch {epoch}/{epochs}  |  "
            f"Train Loss: {train_loss:.4f}  |  "
            f"Val Loss: {val_loss:.4f}  |  "
            f"Val Acc: {val_acc:.2%}"
        )

        # ---- checkpoint / early stopping ----
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), best_path)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"[train] Early stopping at epoch {epoch} (no improvement for {patience} epochs)")
                break

    # Load best weights
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    print(f"[train] Best model loaded from {best_path}")
    return model, history


# ---------------------------------------------------------------------------
# Evaluation helper
# ---------------------------------------------------------------------------

def evaluate(model, loader, criterion, device):
    """Return (loss, accuracy) on the given DataLoader."""
    model.eval()
    running_loss = 0.0
    correct = 0

    with torch.no_grad():
        for sequences, labels in loader:
            sequences, labels = sequences.to(device), labels.to(device)
            preds = model(sequences)
            loss = criterion(preds, labels)
            running_loss += loss.item() * sequences.size(0)
            correct += ((preds >= 0.5).float() == labels).sum().item()

    avg_loss = running_loss / len(loader.dataset)
    accuracy = correct / len(loader.dataset)
    return avg_loss, accuracy
