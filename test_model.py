"""Quick test script to verify the trained model works correctly."""

from predict import load_model, predict_sentiment

model, vocab = load_model()
print("Model and vocabulary loaded successfully!")
print(f"Vocabulary size: {len(vocab)}")
print()

tests = [
    ("This movie was absolutely incredible! The acting was phenomenal and the plot was gripping from start to finish.", "Positive"),
    ("Worst movie I have ever seen. Terrible acting, boring plot, and a complete waste of my time.", "Negative"),
    ("The film was okay, nothing special but not terrible either. Just an average experience overall.", "Neutral-ish"),
    ("A masterpiece of filmmaking. Every scene was beautifully crafted and the soundtrack was amazing.", "Positive"),
    ("I walked out of the theater halfway through. Absolutely dreadful and painful to watch.", "Negative"),
    ("The special effects were good but the story made no sense and the characters were flat.", "Mixed/Negative"),
]

print("=" * 70)
print("  TEST PREDICTIONS")
print("=" * 70)
correct = 0
clear_total = 0
for review, expected in tests:
    label, conf = predict_sentiment(review, model, vocab)
    short = review[:65] + ("..." if len(review) > 65 else "")
    is_ambiguous = "Neutral" in expected or "Mixed" in expected
    if not is_ambiguous:
        clear_total += 1
        if label in expected:
            correct += 1
            status = "PASS"
        else:
            status = "FAIL"
    else:
        status = "OK  "
    print(f"  [{status}] \"{short}\"")
    print(f"         Predicted: {label} ({conf:.2%})  |  Expected: {expected}")
    print()

print(f"  Clear-cut predictions: {correct}/{clear_total} correct")
print("=" * 70)
