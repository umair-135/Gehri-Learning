import random

import torch
import torch.nn as nn

import matplotlib.pyplot as plt

NAMES_FILE = "/home/umair/Deep_Learning/Tutorial_14B/baby_names.txt"
EMBED_DIM = 32
UNITS = 128
EPOCHS = 20
LR = 3e-3
BATCH_SIZE = 128
VAL_FRACTION = 0.1
TEMPERATURE = 0.8
N_GENERATED = 10
SEED = 0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

LETTERS = "abcdefghijklmnopqrstuvwxyz"
PAD, END, BOY, GIRL = 0, 1, 2, 3
CHAR_TO_ID = {c: i + 4 for i, c in enumerate(LETTERS)}
ID_TO_CHAR = {i: c for c, i in CHAR_TO_ID.items()}
START = {"M": BOY, "F": GIRL}
MAX_LEN = 15


def load_names(path):
    rows = []
    with open(path) as f:
        for line in f:
            name, gender = line.strip().split(",")
            rows.append((name, gender))
    return rows


def encode(rows):
    max_len = max(len(n) for n, _ in rows) + 1
    inputs = torch.full((len(rows), max_len), PAD, dtype=torch.long)
    targets = torch.full((len(rows), max_len), PAD, dtype=torch.long)
    for i, (name, gender) in enumerate(rows):
        chars = [CHAR_TO_ID[c] for c in name]
        seq_in = [START[gender]] + chars
        seq_out = chars + [END]
        inputs[i, :len(seq_in)] = torch.tensor(seq_in)
        targets[i, :len(seq_out)] = torch.tensor(seq_out)
    return inputs, targets


class NameGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(len(CHAR_TO_ID) + 4, EMBED_DIM, padding_idx=PAD)
        self.rnn = nn.RNN(EMBED_DIM, UNITS, batch_first=True)
        self.fc = nn.Linear(UNITS, len(CHAR_TO_ID) + 4)

    def forward(self, x, h=None):
        out, h = self.rnn(self.embedding(x), h)
        return self.fc(out), h

    @torch.no_grad()
    def generate(self, gender, temperature=TEMPERATURE):
        self.eval()
        token = torch.tensor([[START[gender]]], device=DEVICE)
        h, name = None, ""
        for _ in range(MAX_LEN):
            logits, h = self(token, h)
            logits = logits[0, -1] / temperature
            logits[[PAD, BOY, GIRL]] = float("-inf")
            token_id = torch.multinomial(torch.softmax(logits, dim=-1), 1).item()
            if token_id == END:
                break
            name += ID_TO_CHAR[token_id]
            token = torch.tensor([[token_id]], device=DEVICE)
        return name


def run_epoch(model, data, loss_fn, optimizer=None):
    inputs, targets = data
    model.train(optimizer is not None)
    order = torch.randperm(len(inputs)) if optimizer is not None else torch.arange(len(inputs))
    total_loss, correct, count = 0, 0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for i in range(0, len(inputs), BATCH_SIZE):
            idx = order[i:i + BATCH_SIZE]
            x, y = inputs[idx].to(DEVICE), targets[idx].to(DEVICE)
            logits, _ = model(x)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            real = y != PAD
            total_loss += loss.item() * len(idx)
            correct += (logits.argmax(-1)[real] == y[real]).sum().item()
            count += real.sum().item()
    return total_loss / len(inputs), correct / count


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
    ax_acc.set_ylabel("Next-letter accuracy")
    ax_acc.set_title("Next-letter accuracy")
    ax_acc.legend()
    plt.tight_layout()
    plt.show()


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)

    rows = load_names(NAMES_FILE)
    random.shuffle(rows)
    n_val = int(VAL_FRACTION * len(rows))
    val_rows, train_rows = rows[:n_val], rows[n_val:]
    known = {n for n, _ in rows}
    print(f"names={len(rows)}  train={len(train_rows)}  validation={len(val_rows)}")

    train, val = encode(train_rows), encode(val_rows)
    model = NameGenerator().to(DEVICE)
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    hist = {k: [] for k in ["train_loss", "val_loss", "train_acc", "val_acc"]}
    for epoch in range(1, EPOCHS + 1):
        tl, ta = run_epoch(model, train, loss_fn, optimizer)
        vl, va = run_epoch(model, val, loss_fn)
        for k, v in zip(hist, (tl, vl, ta, va)):
            hist[k].append(v)
        print(f"Epoch {epoch:2d} | train loss {tl:.3f} acc {ta:.3f} | val loss {vl:.3f} acc {va:.3f}")

    show_curves(hist)

    for gender, label in [("M", "boy"), ("F", "girl")]:
        generated = [model.generate(gender) for _ in range(200)]
        new = [n for n in generated if n and n not in known]
        print(f"\nGenerated {label} names ({len(new)} of 200 are new names that are not in the dataset)")
        print("  " + ", ".join(n.capitalize() for n in generated[:N_GENERATED]))


if __name__ == "__main__":
    main()
