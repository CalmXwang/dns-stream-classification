"""Compare a frozen forest and an incremental classifier on labelled DNS features."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

FEATURES = ["FQDN_count", "subdomain_length", "upper", "lower", "numeric",
            "entropy", "special", "labels", "labels_max", "labels_average", "len", "subdomain"]
TARGET = "Target Attack"
COLUMNS = FEATURES + [TARGET]


def synthetic(n, seed=42):
    """Create an artificial shift in a decision boundary, without network data."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, len(FEATURES)))
    weight = np.where(np.arange(n) < n // 2, 1.0, -1.0)
    y = weight * x[:, 0] + x[:, 1] + rng.normal(0, 0.25, n) > 0
    frame = pd.DataFrame(x, columns=FEATURES)
    frame[TARGET] = y.astype(int)
    return frame


def split(frame):
    x = frame[FEATURES].to_numpy(dtype=float)
    y = frame[TARGET].to_numpy()
    if not np.isfinite(x).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected finite numeric features and binary labels")
    return x, y.astype(int)


def replay(initial, windows, threshold):
    x, y = split(initial)
    scale = StandardScaler().fit(x)
    frozen = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    frozen.fit(x, y)
    online = SGDClassifier(loss="log_loss", random_state=42)
    online.fit(scale.transform(x), y)
    for i, batch in enumerate(windows, start=1):
        x, y = split(batch)
        z = scale.transform(x)
        frozen_acc = frozen.score(x, y)
        online_acc = online.score(z, y)
        update = online_acc < threshold
        if update:
            online.partial_fit(z, y)
        yield dict(window=i, rows=len(y), frozen=frozen_acc, online=online_acc, updated=update)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--stream", type=Path)
    parser.add_argument("--window", type=int, default=1000)
    parser.add_argument("--threshold", type=float, default=0.85)
    args = parser.parse_args()
    if bool(args.initial) != bool(args.stream):
        parser.error("Pass both CSV paths or neither")
    if args.window < 1 or not 0 <= args.threshold <= 1:
        parser.error("Use a positive window and a threshold between zero and one")
    if args.initial:
        initial = pd.read_csv(args.initial, usecols=COLUMNS)
        batches = pd.read_csv(args.stream, usecols=COLUMNS, chunksize=args.window)
    else:
        print("Synthetic demo: standardized mock features, no DNS traffic")
        sample = synthetic(60000)
        initial, stream = sample.iloc[:10000], sample.iloc[10000:]
        batches = (stream.iloc[i:i+args.window] for i in range(0, len(stream), args.window))
    results = pd.DataFrame(replay(initial, batches, args.threshold))
    if results.empty:
        raise ValueError("The stream contained no rows")
    Path("results").mkdir(exist_ok=True)
    results.to_csv("results/windows.csv", index=False)
    print(f"{results.rows.sum()} rows, {len(results)} windows, {results.updated.sum()} updates")
    print(results[["frozen", "online"]].mean().rename("Mean window accuracy"))


if __name__ == "__main__":
    main()
