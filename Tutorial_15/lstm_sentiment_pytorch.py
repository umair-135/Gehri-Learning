import random
from collections import Counter

import torch
import torch.nn as nn

import matplotlib.pyplot as plt
import nltk
from nltk.corpus import sentence_polarity


MAX_LEN = 40
MIN_COUNT = 2
EMBED_DIM = 100
UNITS = 128
DROPOUT = 0.2
EPOCHS = 20
LR = 1e-4
BATCH_SIZE = 64
SEED = 0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

PAD, UNK = 0, 1


def load_sentences():
    nltk.download("sentence_polarity", quiet=True)
    data = [(list(s), 1) for s in sentence_polarity.sents(categories="pos")]
    data += [(list(s), 0) for s in sentence_polarity.sents(categories="neg")]
    return data


def tokenize(text):
    return text.lower().replace("n't", " n't").replace(",", " , ").replace(".", " . ").split()


def build_vocab(sentences):
    counts = Counter(w.lower() for words, _ in sentences for w in words)
    vocab = {"<pad>": PAD, "<unk>": UNK}
    for word, n in counts.items():
        if n >= MIN_COUNT:
            vocab[word] = len(vocab)
    return vocab


def encode(sentences, vocab):
    X = torch.zeros(len(sentences), MAX_LEN, dtype=torch.long)
    for i, (words, _) in enumerate(sentences):
        ids = [vocab.get(w.lower(), UNK) for w in words][:MAX_LEN]
        X[i, MAX_LEN - len(ids):] = torch.tensor(ids)
    y = torch.tensor([label for _, label in sentences], dtype=torch.float32)
    return X, y


class SentimentLSTM(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, EMBED_DIM, padding_idx=PAD)
        self.lstm = nn.LSTM(EMBED_DIM, UNITS, batch_first=True)
        self.dropout = nn.Dropout(DROPOUT)
        self.fc = nn.Linear(UNITS, 1)

    def forward(self, x):
        out, _ = self.lstm(self.embedding(x))
        return self.fc(self.dropout(out[:, -1])).squeeze(-1)


def run_epoch(model, X, y, loss_fn, optimizer=None):
    model.train(optimizer is not None)
    order = torch.randperm(len(X)) if optimizer is not None else torch.arange(len(X))
    total_loss, correct = 0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for i in range(0, len(X), BATCH_SIZE):
            idx = order[i:i + BATCH_SIZE]
            xb, yb = X[idx].to(DEVICE), y[idx].to(DEVICE)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(idx)
            correct += ((logits > 0).float() == yb).sum().item()
    return total_loss / len(X), correct / len(X)


@torch.no_grad()
def predict(model, vocab, text):
    model.eval()
    words = tokenize(text)
    ids = [vocab.get(w, UNK) for w in words][:MAX_LEN]
    x = torch.zeros(1, MAX_LEN, dtype=torch.long)
    x[0, MAX_LEN - len(ids):] = torch.tensor(ids)
    return torch.sigmoid(model(x.to(DEVICE))).item()


def show_curves(hist):
    epochs = range(1, len(hist["train_loss"]) + 1)
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(11, 4))
    ax_loss.plot(epochs, hist["train_loss"], label="Train loss")
    ax_loss.plot(epochs, hist["val_loss"], label="Validation loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.set_title("Loss")
    ax_loss.legend()
    ax_acc.plot(epochs, hist["train_acc"], label="Train accuracy")
    ax_acc.plot(epochs, hist["val_acc"], label="Validation accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.set_title("Accuracy")
    ax_acc.legend()
    plt.tight_layout()
    plt.show()


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)

    data = load_sentences()
    random.shuffle(data)
    n_val = n_test = len(data) // 10
    test_data, val_data, train_data = data[:n_test], data[n_test:n_test + n_val], data[n_test + n_val:]
    vocab = build_vocab(train_data)
    print(f"sentences={len(data)}  train={len(train_data)}  validation={len(val_data)}  test={len(test_data)}")
    print(f"vocabulary size: {len(vocab)}")

    X_train, y_train = encode(train_data, vocab)
    X_val, y_val = encode(val_data, vocab)
    X_test, y_test = encode(test_data, vocab)

    model = SentimentLSTM(len(vocab)).to(DEVICE)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    hist = {k: [] for k in ["train_loss", "val_loss", "train_acc", "val_acc"]}
    for epoch in range(1, EPOCHS + 1):
        tl, ta = run_epoch(model, X_train, y_train, loss_fn, optimizer)
        vl, va = run_epoch(model, X_val, y_val, loss_fn)
        for k, v in zip(hist, (tl, vl, ta, va)):
            hist[k].append(v)
        print(f"Epoch {epoch:2d} | train loss {tl:.3f} acc {ta:.3f} | val loss {vl:.3f} acc {va:.3f}")

    show_curves(hist)

    _, test_acc = run_epoch(model, X_test, y_test, loss_fn)
    print(f"\nTest accuracy: {test_acc:.3f}")

    print("\nPredictions on new sentences")
    for text in ["this movie was wonderful and the acting was brilliant",
                 "a boring and predictable film , i wanted to leave",
                 "the story is touching and beautifully told",
                 "the plot was a complete mess and the dialogue was terrible",
                 "it was not good at all"]:
        p = predict(model, vocab, text)
        print(f"  {'positive' if p > 0.5 else 'negative'} ({p:.2f})  {text}")


if __name__ == "__main__":
    main()
