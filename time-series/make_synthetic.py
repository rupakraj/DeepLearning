"""Create a synthetic multi-stock dataset with a KNOWN pattern, for practising with time-series models.

The file has the same columns as data/nepse/CommercialBanks.tsv, but every number is invented.
The symbols (SYN01, SYN02, ...) are not real companies.

The hidden rule. Each stock switches between two moods that last for weeks:

    trending : moves CONTINUE  (it rose recently -> it tends to rise further)
    choppy   : moves REVERSE   (it rose recently -> it tends to fall back)

The random noise is equally large in both moods. The mood is not written in the file. A model has to notice
from the recent sequence (long runs, or zigzag) which mood the stock is in, and then read the direction
accordingly. That needs a combination of the two, which a linear model cannot express.

Usage, from the repository root:

    python time-series/make_synthetic.py                 # writes data/synthetic/stocks.tsv
    python time-series/make_synthetic.py --signal 0 --out data/synthetic/stocks_no_signal.tsv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

NOISE = 0.012                               # daily noise (standard deviation) of a single stock
MARKET_NOISE = 0.003                        # daily move shared by all stocks
MOOD_CHANGE = 1 / 40                        # chance per day to switch mood: a mood lasts about 40 days
LIMIT = 0.10                                # largest allowed daily move, as on NEPSE


def trading_days(n_days, start, rng):
    """Sunday to Thursday, with about 5% of the days removed as holidays."""
    days = pd.date_range(start, periods=2 * n_days, freq="D")
    days = days[~days.day_name().isin(["Friday", "Saturday"])]
    return days[rng.random(len(days)) > 0.05][:n_days]


def simulate_returns(market, signal, rng):
    """Daily returns and moods of one stock. `signal` is the strength of the hidden rule (0 = pure noise)."""
    n = len(market)
    returns, moods = np.zeros(n), np.empty(n, dtype=object)
    choppy = rng.random() < 0.5
    for t in range(n):
        if rng.random() < MOOD_CHANGE:
            choppy = not choppy
        recent = returns[max(0, t - 3):t].mean() if t else 0.0      # average move of the last 3 days
        direction = -1 if choppy else 1                             # reverse or continue
        noise = rng.normal(0, NOISE)
        returns[t] = np.clip(signal * direction * recent + market[t] + noise, -LIMIT, LIMIT)
        moods[t] = "choppy" if choppy else "trending"
    return returns, moods


def make_stock(symbol, dates, market, signal, rng):
    returns, moods = simulate_returns(market, signal, rng)
    exact = rng.uniform(150, 700) * np.cumprod(1 + returns)
    close = exact.round(1)
    previous = np.r_[close[0], close[:-1]]
    open_ = (previous * (1 + rng.normal(0, 0.003, len(dates)))).round(1)
    spread = np.abs(rng.normal(0, 0.005, (2, len(dates))))
    high = (np.maximum(open_, close) * (1 + spread[0])).round(1)
    low = (np.minimum(open_, close) * (1 - spread[1])).round(1)
    # more shares are traded on days with a large move
    volume = np.exp(rng.normal(11, 0.5, len(dates)) + 20 * np.abs(returns)).astype(int)
    return pd.DataFrame({"date": dates, "symbol": symbol, "stock_sector": "Synthetic", "open": open_,
                         "high": high, "low": low, "close": close, "volume": volume, "mood": moods})


def make_dataset(n_stocks=19, n_days=700, signal=0.9, seed=0, start="2023-08-15", with_mood=False):
    """with_mood=True adds the hidden mood as a column. Use it only to CHECK a model, never as an input."""
    rng = np.random.default_rng(seed)
    dates = trading_days(n_days, start, rng)
    market = rng.normal(0, MARKET_NOISE, len(dates))
    stocks = [make_stock(f"SYN{i + 1:02d}", dates, market, signal, rng) for i in range(n_stocks)]
    df = pd.concat(stocks).sort_values(["date", "symbol"]).reset_index(drop=True)
    return df if with_mood else df.drop(columns="mood")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Create a synthetic multi-stock dataset.")
    p.add_argument("--stocks", type=int, default=19)
    p.add_argument("--days", type=int, default=700)
    p.add_argument("--signal", type=float, default=0.9, help="strength of the hidden rule, 0 = none, below 1")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=ROOT / "data" / "synthetic" / "stocks.tsv")
    args = p.parse_args()

    df = make_dataset(args.stocks, args.days, args.signal, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, sep="\t", index=False)
    print(f"wrote {args.out}: {len(df)} rows, {df['symbol'].nunique()} stocks, "
          f"{df['date'].min().date()} to {df['date'].max().date()}")
