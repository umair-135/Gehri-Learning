import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yfinance as yf

TICKER = "GOOGL"
START = "2010-01-01"
END = "2024-12-01"
SEQ_LEN = 60
UNITS = 50
EPOCHS = 10
LR = 1e-3
BATCH_SIZE = 32
TRAIN_FRACTION = 0.8
SEED = 0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CACHE_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), f"{TICKER}_{START}_{END}.csv"
)

def download_close():
    """Download adjusted close prices from Yahoo Finance as a pandas Series."""
    df = yf.download(TICKER, start=START, end=END, progress=False, auto_adjust=True)
    if df.empty:  
        df = yf.Ticker(TICKER).history(start=START, end=END, auto_adjust=True)
    if df.empty:
        raise RuntimeError(
            f"No data returned for {TICKER}"
        )
    close = df["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    return close.dropna()

def load_prices():
    if os.path.exists(CACHE_FILE):
        print(f"Loading cached prices from {CACHE_FILE}")
        close = pd.read_csv(CACHE_FILE, index_col=0, parse_dates=True)["Close"].dropna()
    else:
        close = download_close()
        close.to_frame("Close").to_csv(CACHE_FILE)
        print(f"Saved prices to {CACHE_FILE}")
    print(close.head())
    return close.to_numpy(dtype=np.float32)

def create_sequences(data, seq_len):
    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i:i + seq_len])
        y.append(data[i + seq_len])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

class StockModel(nn.Module):
    def __init__(self, kind):
        super().__init__()
        layer = {"LSTM": nn.LSTM, "Simple RNN": nn.RNN}[kind]
        self.rnn = layer(1, UNITS, num_layers=2, batch_first=True)
        self.fc1 = nn.Linear(UNITS, 25)
        self.fc2 = nn.Linear(25, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc2(self.fc1(out[:, -1])).squeeze(-1)

def run_epoch(model, X, y, loss_fn, optimizer=None):
    model.train(optimizer is not None)
    order = torch.randperm(len(X)) if optimizer is not None else torch.arange(len(X))
    total = 0
    with torch.set_grad_enabled(optimizer is not None):
        for i in range(0, len(X), BATCH_SIZE):
            idx = order[i:i + BATCH_SIZE]
            xb, yb = X[idx].to(DEVICE), y[idx].to(DEVICE)
            loss = loss_fn(model(xb), yb)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item() * len(idx)
    return total / len(X)

def train_model(kind, X_train, y_train, X_test, y_test):
    torch.manual_seed(SEED)
    model = StockModel(kind).to(DEVICE)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    print(f"\n=== {kind} | parameters: {sum(p.numel() for p in model.parameters()):,} ===")

    train_losses, val_losses = [], []
    for epoch in range(1, EPOCHS + 1):
        train_losses.append(run_epoch(model, X_train, y_train, loss_fn, optimizer))
        val_losses.append(run_epoch(model, X_test, y_test, loss_fn))
        print(f"Epoch {epoch:2d} | train loss {train_losses[-1]:.5f} | val loss {val_losses[-1]:.5f}")
    return model, train_losses, val_losses

@torch.no_grad()
def predict(model, X):
    model.eval()
    return model(X.to(DEVICE)).cpu().numpy()

def show_loss_curves(histories):
    fig, axes = plt.subplots(1, len(histories), figsize=(6 * len(histories), 4), squeeze=False)
    for ax, (kind, (train_losses, val_losses)) in zip(axes[0], histories.items()):
        epochs = range(1, len(train_losses) + 1)
        ax.plot(epochs, train_losses, label="Train loss")
        ax.plot(epochs, val_losses, label="Validation loss")
        ax.set_title(f"{kind}: loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE (scaled prices)")
        ax.legend()
    plt.tight_layout()
    plt.show()

def show_predictions(actual, predictions, naive):
    plt.figure(figsize=(12, 6))
    plt.plot(actual, label="Actual Price", color="blue")
    plt.plot(naive, label="Yesterday's price (naive)", color="gray", linestyle="--", alpha=0.7)
    for (kind, pred), color in zip(predictions.items(), ["red", "green"]):
        plt.plot(pred, label=f"{kind} prediction", color=color)
    plt.title(f"{TICKER} Stock Price Prediction (test period)")
    plt.xlabel("Days")
    plt.ylabel("Price")
    plt.legend()
    plt.show()

def main():
    np.random.seed(SEED)
    prices = load_prices()
    print(f"{len(prices)} daily prices")
    if len(prices) < SEQ_LEN * 3:
        raise RuntimeError("Not enough price data to build train/test sequences.")

    n_train_days = int(len(prices) * TRAIN_FRACTION)
    low, high = prices[:n_train_days].min(), prices[:n_train_days].max()
    scaled = ((prices - low) / (high - low)).astype(np.float32)

    X, y = create_sequences(scaled, SEQ_LEN)
    n_train = n_train_days - SEQ_LEN
    X = torch.tensor(X).unsqueeze(-1)
    y = torch.tensor(y)
    X_train, y_train, X_test, y_test = X[:n_train], y[:n_train], X[n_train:], y[n_train:]
    print(f"X_train shape: {tuple(X_train.shape)}  y_train shape: {tuple(y_train.shape)}")
    print(f"X_test shape: {tuple(X_test.shape)}  y_test shape: {tuple(y_test.shape)}")

    unscale = lambda v: v * (high - low) + low
    actual = unscale(y_test.numpy())
    naive = unscale(X_test[:, -1, 0].numpy())

    models, histories, predictions = {}, {}, {}
    for kind in ["LSTM", "Simple RNN"]:
        models[kind], *hist = train_model(kind, X_train, y_train, X_test, y_test)
        histories[kind] = tuple(hist)
        predictions[kind] = unscale(predict(models[kind], X_test))

    show_loss_curves(histories)
    show_predictions(actual, predictions, naive)

    print("\nTest set error in dollars (lower is better)")
    print(f"{'model':<26}{'RMSE':>10}{'MAE':>10}")
    rows = {"Yesterday's price (naive)": naive, **predictions}
    for name, pred in rows.items():
        rmse = np.sqrt(np.mean((pred - actual) ** 2))
        mae = np.mean(np.abs(pred - actual))
        print(f"{name:<26}{rmse:>10.2f}{mae:>10.2f}")

    last_sequence = torch.tensor(scaled[-SEQ_LEN:]).reshape(1, SEQ_LEN, 1)
    print()
    for kind, model in models.items():
        price = unscale(predict(model, last_sequence)[0])
        print(f"{kind} predicted next day's price for {TICKER}: ${price:.2f}")

if __name__ == "__main__":
    main()