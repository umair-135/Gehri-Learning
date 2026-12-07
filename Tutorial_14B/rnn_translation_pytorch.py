import random

import torch
import torch.nn as nn

import matplotlib.pyplot as plt


EMBED_DIM = 128
UNITS = 256
EPOCHS = 40
LR = 1e-3
BATCH_SIZE = 32
TEST_FRACTION = 0.15
SEED = 0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

PAD, UNK, SOS, EOS = 0, 1, 2, 3
MAX_DECODE_LEN = 15


SUBJECTS = [
    ("i", "میں", "ہوں", "تا", "am", ""),
    ("you", "آپ", "ہیں", "تے", "are", ""),
    ("we", "ہم", "ہیں", "تے", "are", ""),
    ("they", "وہ", "ہیں", "تے", "are", ""),
    ("he", "وہ", "ہے", "تا", "is", "s"),
    ("she", "وہ", "ہے", "تی", "is", "s"),
    ("ali", "علی", "ہے", "تا", "is", "s"),
    ("ahmed", "احمد", "ہے", "تا", "is", "s"),
    ("hassan", "حسن", "ہے", "تا", "is", "s"),
    ("bilal", "بلال", "ہے", "تا", "is", "s"),
    ("sara", "سارہ", "ہے", "تی", "is", "s"),
    ("fatima", "فاطمہ", "ہے", "تی", "is", "s"),
    ("zainab", "زینب", "ہے", "تی", "is", "s"),
    ("ayesha", "عائشہ", "ہے", "تی", "is", "s"),
    ("my brother", "میرا بھائی", "ہے", "تا", "is", "s"),
    ("my sister", "میری بہن", "ہے", "تی", "is", "s"),
    ("the boy", "لڑکا", "ہے", "تا", "is", "s"),
    ("the girl", "لڑکی", "ہے", "تی", "is", "s"),
    ("the man", "آدمی", "ہے", "تا", "is", "s"),
    ("the woman", "عورت", "ہے", "تی", "is", "s"),
]

VERBS = [
    ("eat", "کھا", ["apples|سیب", "bread|روٹی", "rice|چاول", "mangoes|آم", "fruit|پھل"]),
    ("drink", "پی", ["tea|چائے", "water|پانی", "milk|دودھ", "juice|جوس"]),
    ("read", "پڑھ", ["books|کتابیں", "the newspaper|اخبار", "letters|خط", "stories|کہانیاں"]),
    ("write", "لکھ", ["letters|خط", "stories|کہانیاں", "poems|نظمیں"]),
    ("buy", "خرید", ["books|کتابیں", "bread|روٹی", "apples|سیب", "milk|دودھ", "a car|گاڑی"]),
    ("see", "دیکھ", ["the moon|چاند", "birds|پرندے", "the garden|باغ", "mountains|پہاڑ"]),
]

PLACES = [("house", "گھر"), ("school", "اسکول"), ("garden", "باغ"), ("market", "بازار"),
          ("office", "دفتر"), ("mosque", "مسجد"), ("park", "پارک"), ("hospital", "ہسپتال")]

NAMES = [("ali", "علی"), ("ahmed", "احمد"), ("hassan", "حسن"), ("bilal", "بلال"),
         ("sara", "سارہ"), ("fatima", "فاطمہ"), ("zainab", "زینب"), ("ayesha", "عائشہ")]

FIXED = [
    ("hello", "ہیلو"),
    ("good morning", "صبح بخیر"),
    ("good night", "شب بخیر"),
    ("thank you", "شکریہ"),
    ("welcome", "خوش آمدید"),
    ("how are you ?", "آپ کیسے ہیں ؟"),
    ("where are you ?", "آپ کہاں ہیں ؟"),
    ("what is your name ?", "آپ کا نام کیا ہے ؟"),
    ("i am fine", "میں ٹھیک ہوں"),
    ("i am fine thank you", "میں ٹھیک ہوں شکریہ"),
    ("i love programming", "مجھے پروگرامنگ پسند ہے"),
    ("i like tea", "مجھے چائے پسند ہے"),
    ("i like water", "مجھے پانی پسند ہے"),
    ("i like bread", "مجھے روٹی پسند ہے"),
    ("i like milk", "مجھے دودھ پسند ہے"),
    ("i like apples", "مجھے سیب پسند ہیں"),
    ("i like mangoes", "مجھے آم پسند ہیں"),
    ("i like books", "مجھے کتابیں پسند ہیں"),
]


def make_pairs():
    pairs = set(FIXED)
    for en_s, ur_s, aux, ending, be, s in SUBJECTS:
        for verb, stem, objects in VERBS:
            for obj in objects:
                en_obj, ur_obj = obj.split("|")
                pairs.add((f"{en_s} {verb}{s} {en_obj}", f"{ur_s} {ur_obj} {stem}{ending} {aux}"))
        for place, ur_place in PLACES:
            pairs.add((f"{en_s} {be} in the {place}", f"{ur_s} {ur_place} میں {aux}"))
            go = "goes" if s else "go"
            pairs.add((f"{en_s} {go} to the {place}", f"{ur_s} {ur_place} جا{ending} {aux}"))
    for place, ur_place in PLACES:
        pairs.add((f"where is the {place} ?", f"{ur_place} کہاں ہے ؟"))
    for en_n, ur_n in NAMES:
        pairs.add((f"my name is {en_n}", f"میرا نام {ur_n} ہے"))
    return sorted(pairs)


def tokenize(sentence):
    return sentence.lower().replace("?", " ?").replace("؟", " ؟").split()


def build_vocab(sentences):
    vocab = {"<pad>": PAD, "<unk>": UNK, "<sos>": SOS, "<eos>": EOS}
    for s in sentences:
        for w in tokenize(s):
            vocab.setdefault(w, len(vocab))
    return vocab


def pad_left(seqs):
    max_len = max(len(s) for s in seqs)
    return torch.tensor([[PAD] * (max_len - len(s)) + s for s in seqs])


def pad_right(seqs):
    max_len = max(len(s) for s in seqs)
    return torch.tensor([s + [PAD] * (max_len - len(s)) for s in seqs])


def encode(pairs, src_vocab, tgt_vocab):
    src = [[src_vocab.get(w, UNK) for w in tokenize(en)] for en, _ in pairs]
    tgt = [[tgt_vocab.get(w, UNK) for w in tokenize(ur)] for _, ur in pairs]
    X = pad_left(src)
    dec_in = pad_right([[SOS] + t for t in tgt])
    dec_out = pad_right([t + [EOS] for t in tgt])
    return X, dec_in, dec_out


class Seq2Seq(nn.Module):
    def __init__(self, src_size, tgt_size):
        super().__init__()
        self.enc_embedding = nn.Embedding(src_size, EMBED_DIM, padding_idx=PAD)
        self.encoder = nn.RNN(EMBED_DIM, UNITS, batch_first=True)
        self.dec_embedding = nn.Embedding(tgt_size, EMBED_DIM, padding_idx=PAD)
        self.decoder = nn.RNN(EMBED_DIM, UNITS, batch_first=True)
        self.fc = nn.Linear(UNITS, tgt_size)

    def encode(self, src):
        _, h = self.encoder(self.enc_embedding(src))
        return h

    def forward(self, src, dec_in):
        out, _ = self.decoder(self.dec_embedding(dec_in), self.encode(src))
        return self.fc(out)

    @torch.no_grad()
    def translate_batch(self, src):
        self.eval()
        h = self.encode(src)
        token = torch.full((len(src), 1), SOS, device=src.device)
        result = []
        for _ in range(MAX_DECODE_LEN):
            out, h = self.decoder(self.dec_embedding(token), h)
            token = self.fc(out).argmax(-1)
            result.append(token)
        return torch.cat(result, dim=1).tolist()


def to_words(ids, inv_vocab):
    words = []
    for i in ids:
        if i == EOS:
            break
        words.append(inv_vocab[i])
    return words


def run_epoch(model, data, loss_fn, optimizer=None):
    X, dec_in, dec_out = data
    model.train(optimizer is not None)
    order = torch.randperm(len(X)) if optimizer is not None else torch.arange(len(X))
    total_loss, correct, count = 0, 0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for i in range(0, len(X), BATCH_SIZE):
            idx = order[i:i + BATCH_SIZE]
            xb, db, ob = X[idx].to(DEVICE), dec_in[idx].to(DEVICE), dec_out[idx].to(DEVICE)
            logits = model(xb, db)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), ob.reshape(-1))
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            real = ob != PAD
            total_loss += loss.item() * len(idx)
            correct += (logits.argmax(-1)[real] == ob[real]).sum().item()
            count += real.sum().item()
    return total_loss / len(X), correct / count


def exact_match(model, data, tgt_inv):
    X, _, dec_out = data
    predictions = model.translate_batch(X.to(DEVICE))
    hits = 0
    for pred, target in zip(predictions, dec_out.tolist()):
        hits += to_words(pred, tgt_inv) == to_words(target, tgt_inv)
    return hits / len(X)


def translate(model, sentence, src_vocab, tgt_inv):
    src = torch.tensor([[src_vocab.get(w, UNK) for w in tokenize(sentence)]], device=DEVICE)
    return " ".join(to_words(model.translate_batch(src)[0], tgt_inv))


def show_curves(hist):
    epochs = range(1, len(hist["train_loss"]) + 1)
    fig, (ax_loss, ax_acc, ax_em) = plt.subplots(1, 3, figsize=(16, 4))
    ax_loss.plot(epochs, hist["train_loss"], label="Train loss")
    ax_loss.plot(epochs, hist["val_loss"], label="Validation loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.set_title("Loss")
    ax_loss.legend()
    ax_acc.plot(epochs, hist["train_acc"], label="Train accuracy")
    ax_acc.plot(epochs, hist["val_acc"], label="Validation accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Word accuracy")
    ax_acc.set_title("Word accuracy")
    ax_acc.legend()
    ax_em.plot(epochs, hist["train_em"], label="Train sentences")
    ax_em.plot(epochs, hist["val_em"], label="Validation sentences")
    ax_em.set_xlabel("Epoch")
    ax_em.set_ylabel("Fully correct translations")
    ax_em.set_title("Exact-match accuracy")
    ax_em.legend()
    plt.tight_layout()
    plt.show()


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)

    pairs = make_pairs()
    random.shuffle(pairs)
    n_test = int(TEST_FRACTION * len(pairs))
    test_pairs, train_pairs = pairs[:n_test], pairs[n_test:]

    src_vocab = build_vocab(en for en, _ in train_pairs)
    tgt_vocab = build_vocab(ur for _, ur in train_pairs)
    tgt_inv = {i: w for w, i in tgt_vocab.items()}
    print(f"sentence pairs={len(pairs)}  train={len(train_pairs)}  test={len(test_pairs)}")
    print(f"English vocabulary: {len(src_vocab)}  Urdu vocabulary: {len(tgt_vocab)}")

    train = encode(train_pairs, src_vocab, tgt_vocab)
    val = encode(test_pairs, src_vocab, tgt_vocab)

    model = Seq2Seq(len(src_vocab), len(tgt_vocab)).to(DEVICE)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    hist = {k: [] for k in ["train_loss", "val_loss", "train_acc", "val_acc", "train_em", "val_em"]}
    for epoch in range(1, EPOCHS + 1):
        tl, ta = run_epoch(model, train, loss_fn, optimizer)
        vl, va = run_epoch(model, val, loss_fn)
        te, ve = exact_match(model, train, tgt_inv), exact_match(model, val, tgt_inv)
        for k, v in zip(hist, (tl, vl, ta, va, te, ve)):
            hist[k].append(v)
        print(f"Epoch {epoch:2d} | train loss {tl:.3f} acc {ta:.3f} exact {te:.3f} "
              f"| val loss {vl:.3f} acc {va:.3f} exact {ve:.3f}")

    show_curves(hist)

    print("\nTranslations of held-out sentences")
    for en, ur in test_pairs[:8]:
        print(f"  {en}\n    expected: {ur}\n    model:    {translate(model, en, src_vocab, tgt_inv)}")

    print("\nTranslations of new sentences")
    for s in ["hello", "i love programming", "what is your name ?", "ali drinks tea", "sara goes to the school"]:
        print(f"  {s}  ->  {translate(model, s, src_vocab, tgt_inv)}")


if __name__ == "__main__":
    main()
