# Gold M5 direction model — live predictor

A small LSTM (48 units, 10,417 parameters) that reads the last **100** five-minute
candles of gold and predicts whether the close **10 candles later** (50 minutes)
will be higher or lower.

Trained on XAUUSD spot M5 (Dukascopy 2004–2007 + HistData 2009–2025), no time
features, no volume: each candle is 4 numbers `log(open/high/low/close / prev_close)`.

## Quick start (one command)

```bash
git clone https://github.com/galahad-mamad/gold-lstm-live.git && cd gold-lstm-live && pip install -r requirements.txt && python predict_live.py --source binance --symbol PAXGUSDT
```

Requirements: Python 3.9+ and ~2 GB disk for PyTorch (CPU build is enough).
On a machine without a GPU:

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -r requirements.txt
```

Run continuously (one prediction after every closed 5-minute candle, real-time feed):

```bash
python predict_live.py --loop --source binance --symbol PAXGUSDT
```

or with the helper script:

```bash
bash run.sh
```

## Sample output

```
========================================================================
 now Tehran 2026-12-28 20:45   (UTC 17:15)
 spot XAU/USD : 3,590.34   (gold-api.com, 2026-12-28T17:15:22Z)
 feed PAXGUSDT last close : 3,570.56   basis -19.78
 last closed 5m candle : 12-28 20:40 Tehran   O 3569.87  H 3571.79  L 3569.87  C 3570.56   [feed lag 0.8 min]
 model window (100)    : 12-28 12:25 -> 12-28 20:40 Tehran   [499 bars fetched]
 PREDICTION : UP     p(up next 10 candles) = 0.529
 horizon    : next 10 candles (until 12-28 21:35 Tehran)
========================================================================
```

## Options

```
--source yahoo|binance     yahoo = GC=F gold futures (10-minute feed delay)
                           binance = PAXGUSDT gold token (real time, 24/7)
--symbol SYMBOL            GC=F  or  PAXGUSDT
--loop                     keep running, predict after every closed 5-min bar
--no-spot                  skip the spot-price lookup (api.gold-api.com)
--model PATH               model file (default model_final.pt)
```

## Files

```
predict_live.py   fetch candles -> features -> LSTM -> p(up) + direction
model_final.pt    trained weights + input scale (hidden=48, window=100, horizon=10)
requirements.txt  numpy, torch
run.sh            pip install + loop with the real-time feed
```

## Honest performance

On the chronological test period 2023–2025:

| | |
|---|---|
| direction accuracy (all signals) | 51.7 % |
| accuracy when model says UP | 53.7 % |
| accuracy when model says DOWN | 50.1 % |
| AUC | 0.52 |

This is a weak signal, not a trading system. Fees/spread (~0.02 % round trip)
erase what little edge exists. Use it for research/observation only.
