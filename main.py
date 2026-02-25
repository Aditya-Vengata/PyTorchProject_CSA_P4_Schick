"""
main.py - Entry point for the IMDB Movie Review Sentiment Analysis project.

Usage
-----
    python main.py              # Train from scratch, evaluate, and demo
    python main.py --skip-train # Load existing model and evaluate + demo only
"""

import argparse
import os
import torch

from dataset import prepare_data, Vocabulary
from train import train_model, evaluate
from predict import predict_sentiment, load_model
from model import SentimentLSTM

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATA_DIR    = "data"
SAVE_DIR    = "models"
VOCAB_PATH  = os.path.join(SAVE_DIR, "vocab.json")
MODEL_PATH  = os.path.join(SAVE_DIR, "best_model.pt")

MAX_VOCAB   = 25_000
MAX_LEN     = 256
BATCH_SIZE  = 64
EMBED_DIM   = 128
HIDDEN_DIM  = 128
NUM_LAYERS  = 2
DROPOUT     = 0.3
LR          = 1e-3
EPOCHS      = 5
PATIENCE    = 3


def main():
    parser = argparse.ArgumentParser(description="IMDB Sentiment Analysis with LSTM")
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Skip training and load an existing model for evaluation / inference.",
    )
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ------------------------------------------------------------------
    # 1. Data
    # ------------------------------------------------------------------
    print("=" * 60)
    print("  IMDB Movie Review Sentiment Analysis")
    print("=" * 60)
    print()

    train_loader, val_loader, test_loader, vocab = prepare_data(
        data_dir=DATA_DIR,
        max_vocab=MAX_VOCAB,
        max_len=MAX_LEN,
        batch_size=BATCH_SIZE,
    )

    # Save vocabulary for later inference
    os.makedirs(SAVE_DIR, exist_ok=True)
    vocab.save(VOCAB_PATH)
    print(f"[main] Vocabulary saved to {VOCAB_PATH}")
    print()

    # ------------------------------------------------------------------
    # 2. Train (or load)
    # ------------------------------------------------------------------
    if args.skip_train:
        print("[main] --skip-train flag set. Loading existing model ...")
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
        print(f"[main] Model loaded from {MODEL_PATH}")
    else:
        print("[main] Starting training ...")
        print("-" * 60)
        model, history = train_model(
            train_loader=train_loader,
            val_loader=val_loader,
            vocab_size=len(vocab),
            embed_dim=EMBED_DIM,
            hidden_dim=HIDDEN_DIM,
            num_layers=NUM_LAYERS,
            dropout=DROPOUT,
            lr=LR,
            epochs=EPOCHS,
            patience=PATIENCE,
            save_dir=SAVE_DIR,
            device=device,
        )
        print("-" * 60)
        print()

    # ------------------------------------------------------------------
    # 3. Test-set evaluation
    # ------------------------------------------------------------------
    import torch.nn as nn
    criterion = nn.BCELoss()
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"[main] Test Loss: {test_loss:.4f}  |  Test Accuracy: {test_acc:.2%}")
    print()

    # ------------------------------------------------------------------
    # 4. Demo predictions
    # ------------------------------------------------------------------
    print("-" * 60)
    print("  Demo Predictions")
    print("-" * 60)

    sample_reviews = [
        "This movie was absolutely fantastic! The acting was superb and the story kept me on the edge of my seat.",
        "Terrible film. The plot was boring, the dialogue was awful, and I almost fell asleep.",
        "A decent movie with some good moments, but overall it felt average and forgettable.",
        "One of the best movies I have ever seen! A true masterpiece of cinema.",
        "I hated every minute of this disaster. Complete waste of time and money.",
    ]

    for review in sample_reviews:
        label, conf = predict_sentiment(review, model, vocab, device)
        short = review[:80] + ("..." if len(review) > 80 else "")
        print(f"  \"{short}\"")
        print(f"    => {label}  (confidence: {conf:.2%})")
        print()

    print("=" * 60)
    print("  Done!  Run  python predict.py  for interactive mode.")
    print("=" * 60)


if __name__ == "__main__":
    main()
