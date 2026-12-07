import random

import torch
import torch.nn as nn

import matplotlib.pyplot as plt


EMBED_DIM = 50
UNITS = 50
EPOCHS = 30
LR = 1e-3
BATCH_SIZE = 8
DROPOUT = 0.1
SEED = 0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

LABELS = ["O", "PERSON", "LOCATION", "ORGANIZATION"]
PAD, UNK = 0, 1
IGNORE = -100


PEOPLE = ["Barack Obama", "Angela Merkel", "Elon Musk", "Marie Curie", "Albert Einstein",
          "Serena Williams", "Tim Cook", "Malala Yousafzai", "Lionel Messi", "Ada Lovelace"]
PLACES = ["Hawaii", "Paris", "Mountain View", "Berlin", "New York", "Tokyo", "Lahore",
          "Cape Town", "London", "San Francisco"]
ORGS = ["Google", "Microsoft", "Tesla", "Apple", "Amazon", "NASA", "Siemens", "Toyota",
        "Netflix", "Oxford University"]

TEMPLATES = [
    "P was born in L",
    "P works at O",
    "O is based in L",
    "P moved to L last year",
    "O hired P in L",
    "P visited L and met P",
    "P founded O in L",
    "O opened a new office in L",
    "P went to L",
    "P joined O yesterday",
    "The head of O lives in L",
]
KIND = {"P": "PERSON", "L": "LOCATION", "O": "ORGANIZATION"}


def make_dataset(names, n_sentences):
    data = []
    for _ in range(n_sentences):
        words, tags = [], []
        for token in random.choice(TEMPLATES).split():
            if token in KIND:
                entity = random.choice(names[token]).split()
                words += entity
                tags += [KIND[token]] * len(entity)
            else:
                words.append(token)
                tags.append("O")
        data.append((words, tags))
    return data


def build_vocab(sentences):
    vocab = {"<pad>": PAD, "<unk>": UNK}
    for words, _ in sentences:
        for w in words:
            vocab.setdefault(w.lower(), len(vocab))
    return vocab


def encode(sentences, vocab, unk_prob=0.0):
    max_len = max(len(w) for w, _ in sentences)
    X = torch.full((len(sentences), max_len), PAD, dtype=torch.long)
    y = torch.full((len(sentences), max_len), IGNORE, dtype=torch.long)
    for i, (words, tags) in enumerate(sentences):
        X[i, :len(words)] = torch.tensor([UNK if random.random() < unk_prob else vocab.get(w.lower(), UNK)
                                          for w in words])
        y[i, :len(tags)] = torch.tensor([LABELS.index(t) for t in tags])
    return X, y


class RNNTagger(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, EMBED_DIM, padding_idx=PAD)
        self.rnn = nn.RNN(EMBED_DIM, UNITS, batch_first=True)
        self.dropout = nn.Dropout(DROPOUT)
        self.fc = nn.Linear(UNITS, len(LABELS))

    def forward(self, x):
        out, _ = self.rnn(self.embedding(x))
        return self.fc(self.dropout(out))


def run_epoch(model, X, y, loss_fn, optimizer=None):
    model.train(optimizer is not None)
    order = torch.randperm(len(X)) if optimizer is not None else torch.arange(len(X))
    total_loss, correct, count = 0, 0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for i in range(0, len(X), BATCH_SIZE):
            idx = order[i:i + BATCH_SIZE]
            xb, yb = X[idx].to(DEVICE), y[idx].to(DEVICE)
            logits = model(xb)
            loss = loss_fn(logits.reshape(-1, len(LABELS)), yb.reshape(-1))
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            real = yb != IGNORE
            total_loss += loss.item() * len(idx)
            correct += (logits.argmax(-1)[real] == yb[real]).sum().item()
            count += real.sum().item()
    return total_loss / len(X), correct / count


def train_model(vocab, train, test):
    X_train, y_train = train
    X_test, y_test = test
    model = RNNTagger(len(vocab)).to(DEVICE)
    loss_fn = nn.CrossEntropyLoss(ignore_index=IGNORE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    hist = {"train_loss": [], "test_loss": [], "train_acc": [], "test_acc": []}
    for epoch in range(1, EPOCHS + 1):
        tl, ta = run_epoch(model, X_train, y_train, loss_fn, optimizer)
        vl, va = run_epoch(model, X_test, y_test, loss_fn)
        for k, v in zip(hist, (tl, vl, ta, va)):
            hist[k].append(v)
        print(f"Epoch {epoch:2d} | train loss {tl:.3f} acc {ta:.3f} | test loss {vl:.3f} acc {va:.3f}")
    return model, hist


@torch.no_grad()
def predict(model, vocab, sentence):
    model.eval()
    words = sentence.split()
    x = torch.tensor([[vocab.get(w.lower(), UNK) for w in words]], device=DEVICE)
    return list(zip(words, [LABELS[i] for i in model(x).argmax(-1)[0].tolist()]))


def show_curves(hist):
    epochs = range(1, len(hist["train_loss"]) + 1)
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(11, 4))
    ax_loss.plot(epochs, hist["train_loss"], label="Train loss")
    ax_loss.plot(epochs, hist["test_loss"], label="Test loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.set_title("Loss")
    ax_loss.legend()
    ax_acc.plot(epochs, hist["train_acc"], label="Train accuracy")
    ax_acc.plot(epochs, hist["test_acc"], label="Test accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Word-level accuracy")
    ax_acc.set_title("Accuracy")
    ax_acc.legend()
    plt.tight_layout()
    plt.show()


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)

    lists = {"P": PEOPLE, "L": PLACES, "O": ORGS}
    train_names = {k: v[:7] for k, v in lists.items()}
    test_names = {k: v[7:] for k, v in lists.items()}
    train_sents = [("Barack Obama was born in Hawaii".split(), ["PERSON", "PERSON", "O", "O", "O", "LOCATION"]),
                   ("Google is based in Mountain View".split(), ["ORGANIZATION", "O", "O", "O", "LOCATION", "LOCATION"])]
    train_sents += make_dataset(train_names, 300)
    test_sents = make_dataset(test_names, 100)
    vocab = build_vocab(train_sents)
    train = encode(train_sents, vocab, unk_prob=0.1)
    test = encode(test_sents, vocab)
    print(f"train={len(train_sents)} sentences  test={len(test_sents)}  vocabulary={len(vocab)} words")

    model, hist = train_model(vocab, train, test)
    show_curves(hist)

    print("\nPredictions on new sentences")
    for s in ["Barack Obama went to Hawaii", "Tim Cook visited Tokyo and met Elon Musk",
              "Tesla opened a new office in Berlin", "Lionel Messi joined Netflix in London"]:
        print(" ", "  ".join(f"{w}/{t}" for w, t in predict(model, vocab, s)))


if __name__ == "__main__":
    main()