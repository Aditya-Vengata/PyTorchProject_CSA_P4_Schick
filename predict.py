"""
predict.py - Load a trained SentimentLSTM model and classify custom movie reviews.
"""

import os
import torch
import numpy as np

from dataset import Vocabulary, clean_text, pad_sequences
from model import SentimentLSTM


# ---------------------------------------------------------------------------
# Configuration (must match training settings)
# ---------------------------------------------------------------------------
VOCAB_PATH  = os.path.join("models", "vocab.json")
MODEL_PATH  = os.path.join("models", "best_model.pt")
MAX_LEN     = 256
EMBED_DIM   = 128
HIDDEN_DIM  = 128
NUM_LAYERS  = 2
DROPOUT     = 0.3


def load_model(device: str = "cpu"):
    """Load vocabulary + model from disk and return (model, vocab)."""
    # Vocabulary
    vocab = Vocabulary()
    vocab.load(VOCAB_PATH)

    # Model
    model = SentimentLSTM(
        vocab_size=len(vocab),
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
    )
    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=device, weights_only=True)
    )
    model.to(device)
    model.eval()
    return model, vocab


def predict_sentiment(review_text: str, model, vocab, device: str = "cpu"):
    """
    Predict sentiment for a single review string.

    Returns
    -------
    label : str   ("Positive" or "Negative")
    confidence : float  (probability of the predicted class)
    """
    cleaned = clean_text(review_text)
    encoded = vocab.encode(cleaned)
    padded  = pad_sequences([encoded], max_len=MAX_LEN)
    tensor  = torch.tensor(padded, dtype=torch.long).to(device)

    with torch.no_grad():
        prob = model(tensor).item()

    if prob >= 0.5:
        return "Positive", prob
    else:
        return "Negative", 1.0 - prob


# ---------------------------------------------------------------------------
# Interactive mode
# ---------------------------------------------------------------------------

def interactive_mode():
    """Continuously prompt the user for reviews and display predictions."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[predict] Loading model on {device} ...")
    model, vocab = load_model(device)
    print("[predict] Model loaded.  Type a movie review (or 'quit' to exit).\n")

    while True:
        review = input("Review > ").strip()
        if not review or review.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        label, confidence = predict_sentiment(review, model, vocab, device)
        print(f"  => {label}  (confidence: {confidence:.2%})\n")


if __name__ == "__main__":
    interactive_mode()
