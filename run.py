"""Forecast next-day rentals from completed days and calendar information."""
import csv
import hashlib
import io
import sys
import urllib.request
import zipfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
SHA = "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401"


def load():
    raw = Path(sys.argv[1]).read_bytes() if len(sys.argv) > 1 else urllib.request.urlopen(URL, timeout=90).read()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Dataset changed. Verify the UCI archive before use.")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        rows = list(csv.DictReader(archive.read("day.csv").decode().splitlines()))
    days = [date.fromisoformat(row["dteday"]) for row in rows]
    assert all(b - a == timedelta(days=1) for a, b in zip(days, days[1:]))
    return days, np.array([int(row["cnt"]) for row in rows])


def features(day, past):
    return [day.weekday(), day.month, past[-1], past[-7], past[-14],
            past[-7:].mean(), past[-28:].mean(), past[-7:].std()]


def main():
    days, y = load()
    x = np.array([features(days[i], y[:i]) for i in range(28, len(y))])
    y = y[28:]
    errors = []
    print("Window end | Days | Last week MAE | Boosting MAE")
    for start in range(len(y) - 180, len(y), 30):
        stop = start + 30
        model = HistGradientBoostingRegressor(max_leaf_nodes=9, max_iter=90, random_state=42)
        model.fit(x[:start], y[:start])
        block = x[start:stop]
        predictions = np.column_stack((block[:, 3], model.predict(block)))
        error = abs(predictions - y[start:stop, None])
        errors.append(error)
        print(days[stop + 27], 30, *error.mean(axis=0).round(1), sep=" | ")
    baseline, fitted = np.vstack(errors).mean(axis=0)
    print(f"Overall | 180 | {baseline:.1f} | {fitted:.1f}")
    print(f"MAE reduction = {100 * (1 - fitted / baseline):.1f}%")


if __name__ == "__main__":
    main()
