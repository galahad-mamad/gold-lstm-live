#!/usr/bin/env python3
"""Live prediction for gold M5: fetch the newest candles, predict the direction of the next 10.

Run once:
    python3 predict_live.py
Run continuously (one prediction after every closed 5-minute candle):
    python3 predict_live.py --loop

Sources:
    --source yahoo   --symbol GC=F       COMEX gold futures, 5-minute bars
    --source binance --symbol PAXGUSDT   gold-backed token, 24/7, 5-minute klines

The model was trained on XAUUSD spot M5 (Dukascopy 2004-2007 + HistData 2009-2025)
with features log(open/high/low/close / prev_close).
Test accuracy 2023-2025: 51.7% overall (53.7% when it says UP, 50.1% DOWN).
"""
import argparse
import datetime as dt
import json
import time
import urllib.request

import numpy as np
import torch
import torch.nn as nn

W, H = 100, 10
TEHRAN = dt.timezone(dt.timedelta(hours=3, minutes=30))


class Net(nn.Module):
    def __init__(self, hidden=48, dropout=0.15):
        super().__init__()
        self.lstm = nn.LSTM(4, hidden, batch_first=True, num_layers=1)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(self.drop(out[:, -1, :])).squeeze(-1)


def fetch_yahoo(symbol):
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?interval=5m&range=5d"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        d = json.loads(r.read())
    res = d["chart"]["result"][0]
    ts = np.array(res["timestamp"], dtype=np.int64)
    q = res["indicators"]["quote"][0]
    arr = np.stack([q["open"], q["high"], q["low"], q["close"]], axis=1).astype(np.float64)
    ok = ~np.isnan(arr).any(1)
    return ts[ok], arr[ok]


def fetch_binance(symbol):
    url = f"https://api.binance.com/api/v3/klines?symbol={symbol}&interval=5m&limit=500"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        k = json.loads(r.read())
    ts = np.array([int(x[0]) // 1000 for x in k], dtype=np.int64)
    arr = np.array([[float(x[1]), float(x[2]), float(x[3]), float(x[4])] for x in k])
    return ts, arr


def fetch_spot():
    """Live spot XAU price (USD/oz) from gold-api.com; (None, '') on failure."""
    try:
        req = urllib.request.Request("https://api.gold-api.com/price/XAU",
                                     headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as r:
            d = json.loads(r.read())
        return float(d["price"]), str(d.get("updatedAt", ""))
    except Exception:
        return None, ""


def clean(ts, arr):
    """Drop duplicate timestamps (Yahoo repeats the forming bar) and unfinished bars."""
    now = time.time()
    keep = np.ones(len(ts), dtype=bool)
    keep[1:] = ts[1:] != ts[:-1]
    ts, arr = ts[keep], arr[keep]
    keep = ts + 300 <= now
    return ts[keep], arr[keep]


def build_features(ts, arr):
    prev = np.r_[arr[0, 3], arr[:-1, 3]]
    gap = np.r_[999, np.diff(ts) // 60]
    prev[gap > 60] = arr[gap > 60, 0]  # new session: reference = own open
    f = np.stack([np.log(arr[:, 0] / prev), np.log(arr[:, 1] / prev),
                  np.log(arr[:, 2] / prev), np.log(arr[:, 3] / prev)], axis=1)
    return f.astype(np.float32)


def predict(model, scale, ts, arr):
    f = build_features(ts, arr)[-W:]
    x = torch.from_numpy(f / scale)[None, :, :]
    with torch.no_grad():
        return float(torch.sigmoid(model(x))[0])


def fmt(t):
    return dt.datetime.fromtimestamp(int(t), TEHRAN).strftime("%m-%d %H:%M")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="yahoo", choices=["yahoo", "binance"])
    ap.add_argument("--symbol", default="GC=F")
    ap.add_argument("--model", default="model_final.pt")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--no-spot", action="store_true")
    a = ap.parse_args()

    ck = torch.load(a.model, map_location="cpu", weights_only=False)
    model = Net(hidden=ck.get("hidden", 48))
    model.load_state_dict(ck["state"])
    model.eval()
    scale = np.array(ck["scale"], dtype=np.float32)

    while True:
        try:
            if a.source == "yahoo":
                ts, arr = fetch_yahoo(a.symbol)
            else:
                ts, arr = fetch_binance(a.symbol)
            ts, arr = clean(ts, arr)
            if len(ts) < W:
                raise RuntimeError(f"only {len(ts)} complete bars")
            p = predict(model, scale, ts, arr)

            now = dt.datetime.now(TEHRAN)
            o, h, l, c = arr[-1]
            out = ["=" * 72]
            out.append(f" now Tehran {now:%Y-%m-%d %H:%M}   "
                       f"(UTC {now.astimezone(dt.timezone.utc):%H:%M})")
            if not a.no_spot:
                spot, upd = fetch_spot()
                if spot:
                    out.append(f" spot XAU/USD : {spot:,.2f}   (gold-api.com, {upd})")
                    out.append(f" feed {a.symbol} last close : {c:,.2f}   "
                               f"basis {c - spot:+.2f}")
                else:
                    out.append(f" spot XAU/USD : n/a    feed {a.symbol} last close : {c:,.2f}")
            out.append(f" last closed 5m candle : {fmt(ts[-1])} Tehran   "
                       f"O {o:.2f}  H {h:.2f}  L {l:.2f}  C {c:.2f}   "
                       f"[feed lag {max(0, (time.time() - (ts[-1] + 300)) / 60):.1f} min]")
            out.append(f" model window (100)    : {fmt(ts[-W])} -> {fmt(ts[-1])} Tehran   "
                       f"[{len(ts)} bars fetched]")
            out.append(f" PREDICTION : {'UP  ' if p > 0.5 else 'DOWN'}   "
                       f"p(up next {H} candles) = {p:.3f}")
            out.append(f" horizon    : next {H} candles (until {fmt(ts[-1] + (H + 1) * 300)} Tehran)")
            out.append("=" * 72)
            print("\n".join(out), flush=True)
        except Exception as e:
            print("error:", e, flush=True)

        if not a.loop:
            break
        now = time.time()
        nxt = (now // 300 + 1) * 300 + 8
        time.sleep(max(5, nxt - now))


if __name__ == "__main__":
    main()
