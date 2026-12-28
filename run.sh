#!/usr/bin/env bash
# One-command setup + live loop.
set -e
cd "$(dirname "$0")"
python3 -m pip install -q -r requirements.txt
exec python3 predict_live.py --loop --source binance --symbol PAXGUSDT "$@"
