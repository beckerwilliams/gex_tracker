#!/usr/bin/env python3
"""
Dealer Gamma Exposure (GEX) tracker
===================================

Pulls end-of-day options chains from CBOE's free delayed-quote feed for the
major equity indices, computes dealer gamma exposure per strike, aggregates to a
net GEX per index, locates the gamma-flip level, and prints/saves a daily report.

Convention
----------
Dealer gamma per option = gamma * open_interest * multiplier * spot^2 * 0.01
Calls add positive dealer gamma, puts subtract (standard "dealers long calls /
short puts" assumption). Units: dollars of delta the dealer must hedge per 1%
move in the index. We report in $ billions per 1%.

  Net GEX > 0  -> dealers hedge AGAINST the move (sell highs / buy lows):
                  volatility suppressed, mean-reverting tape.
  Net GEX < 0  -> dealers hedge WITH the move (buy highs / sell lows):
                  volatility amplified, momentum / trend risk.
  Gamma flip   -> the spot level where net GEX crosses zero (key pivot).

Data source: https://cdn.cboe.com  (free, ~15-min delayed, end-of-day OI).
No API key required. Run after the OCC open-interest update (pre-market) for a
clean prior-session snapshot.

Usage
-----
    python3 gex_tracker.py                  # all default indices, text report
    python3 gex_tracker.py --tickers SPX QQQ
    python3 gex_tracker.py --csv out.csv    # also write a per-strike CSV
    python3 gex_tracker.py --json out.json  # machine-readable summary
    python3 gex_tracker.py --dte-max 60     # only expirations within 60 days
"""

import argparse
import csv
import datetime as dt
import json
import math
import sys
import urllib.request

# --- index -> (CBOE symbol path, contract multiplier) ------------------------
# CBOE prefixes cash indices with an underscore; ETFs use the bare ticker.
INDEX_MAP = {
    "SPX": ("_SPX", 100),
    "SPY": ("SPY", 100),
    "NDX": ("_NDX", 100),
    "QQQ": ("QQQ", 100),
    "RUT": ("_RUT", 100),
    "IWM": ("IWM", 100),
}
DEFAULT_TICKERS = ["SPX", "SPY", "NDX", "QQQ", "RUT", "IWM"]

CBOE_URL = "https://cdn.cboe.com/api/global/delayed_quotes/options/{symbol}.json"
RISK_FREE = 0.043          # annualized; minor effect on gamma
HEADERS = {"User-Agent": "Mozilla/5.0 (gex-tracker)"}


# --------------------------------------------------------------------------- #
#  Black-Scholes gamma (used to build the gamma-flip profile, and as a
#  fallback if the feed ever omits a gamma value)
# --------------------------------------------------------------------------- #
def _norm_pdf(x):
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def bs_gamma(spot, strike, t_years, iv, r=RISK_FREE):
    """Black-Scholes gamma. Returns 0 for degenerate inputs."""
    if spot <= 0 or strike <= 0 or t_years <= 0 or iv <= 0:
        return 0.0
    sqrt_t = math.sqrt(t_years)
    d1 = (math.log(spot / strike) + (r + 0.5 * iv * iv) * t_years) / (iv * sqrt_t)
    return _norm_pdf(d1) / (spot * iv * sqrt_t)


# --------------------------------------------------------------------------- #
#  CBOE feed
# --------------------------------------------------------------------------- #
def fetch_chain(symbol):
    url = CBOE_URL.format(symbol=symbol)
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.load(resp)


def parse_option_symbol(opt_sym):
    """
    CBOE option symbol -> (expiry_date, right, strike).
    Example: 'SPXW260619C05000000'
      root  = leading letters
      YYMMDD= 260619
      right = C / P
      strike= 05000000 -> last 3 digits are the decimal -> 5000.000
    """
    i = 0
    while i < len(opt_sym) and opt_sym[i].isalpha():
        i += 1
    body = opt_sym[i:]
    yy, mm, dd = int(body[0:2]), int(body[2:4]), int(body[4:6])
    expiry = dt.date(2000 + yy, mm, dd)
    right = body[6]
    strike = int(body[7:]) / 1000.0
    return expiry, right, strike


def spot_from_data(data):
    for key in ("current_price", "close", "prev_day_close"):
        v = data.get(key)
        if v:
            return float(v)
    raise ValueError("no spot price in feed")


# --------------------------------------------------------------------------- #
#  Core GEX computation
# --------------------------------------------------------------------------- #
def compute_gex(ticker, raw, dte_max=None, today=None):
    symbol, mult = INDEX_MAP[ticker]
    data = raw["data"]
    spot = spot_from_data(data)
    today = today or dt.date.today()

    rows = []          # per-option detail
    for o in data["options"]:
        oi = o.get("open_interest") or 0
        if oi <= 0:
            continue
        expiry, right, strike = parse_option_symbol(o["option"])
        dte = (expiry - today).days
        if dte < 0:
            continue
        if dte_max is not None and dte > dte_max:
            continue
        t_years = max(dte, 0) / 365.0

        gamma = o.get("gamma")
        iv = o.get("iv") or 0.0
        if not gamma:                       # fallback if feed lacks greeks
            gamma = bs_gamma(spot, strike, t_years, iv)

        sign = 1.0 if right == "C" else -1.0
        # dollar gamma per 1% move
        dollar_gamma = sign * gamma * oi * mult * spot * spot * 0.01
        rows.append({
            "ticker": ticker, "expiry": expiry.isoformat(), "dte": dte,
            "right": right, "strike": strike, "oi": oi, "iv": iv,
            "gamma": gamma, "gex": dollar_gamma, "t_years": t_years,
        })

    net_gex = sum(r["gex"] for r in rows)

    # --- gamma profile / flip: recompute BS gamma as we shift spot --------- #
    flip, profile = gamma_flip(rows, spot, mult)

    # --- call/put walls: strikes with the largest absolute gamma ----------- #
    by_strike = {}
    for r in rows:
        by_strike[r["strike"]] = by_strike.get(r["strike"], 0.0) + r["gex"]
    call_wall = max(by_strike, key=by_strike.get) if by_strike else None      # most +gamma
    put_wall = min(by_strike, key=by_strike.get) if by_strike else None       # most -gamma

    return {
        "ticker": ticker, "spot": spot, "net_gex": net_gex,
        "net_gex_bn": net_gex / 1e9, "gamma_flip": flip,
        "call_wall": call_wall, "put_wall": put_wall,
        "n_contracts": len(rows), "rows": rows, "profile": profile,
    }


def gamma_flip(rows, spot, mult, span=0.12, steps=49):
    """
    Build net dollar-gamma across spot levels +/- `span` and find the lowest
    zero-crossing. Recomputes each option's BS gamma at the shifted spot so the
    profile reflects how dealer gamma changes with price.
    """
    if not rows:
        return None, []
    lo, hi = spot * (1 - span), spot * (1 + span)
    profile = []
    for k in range(steps):
        s = lo + (hi - lo) * k / (steps - 1)
        total = 0.0
        for r in rows:
            g = bs_gamma(s, r["strike"], r["t_years"], r["iv"])
            sign = 1.0 if r["right"] == "C" else -1.0
            total += sign * g * r["oi"] * mult * s * s * 0.01
        profile.append((s, total))

    flip = None
    for (s0, g0), (s1, g1) in zip(profile, profile[1:]):
        if g0 == 0:
            flip = s0
            break
        if g0 * g1 < 0:                      # sign change -> linear interpolate
            flip = s0 + (s1 - s0) * (-g0) / (g1 - g0)
            break
    return flip, profile


# --------------------------------------------------------------------------- #
#  Reporting
# --------------------------------------------------------------------------- #
def print_report(results):
    stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    print("=" * 64)
    print(f"  DEALER GAMMA EXPOSURE  |  {stamp}")
    print("=" * 64)
    hdr = f"{'IDX':<5}{'Spot':>10}{'Net GEX ($bn/1%)':>18}{'Regime':>10}{'Gamma Flip':>13}"
    print(hdr)
    print("-" * 64)
    for r in results:
        if r is None:
            continue
        regime = "POS" if r["net_gex"] >= 0 else "NEG"
        flip = f"{r['gamma_flip']:.0f}" if r["gamma_flip"] else "n/a"
        print(f"{r['ticker']:<5}{r['spot']:>10.2f}{r['net_gex_bn']:>18.3f}"
              f"{regime:>10}{flip:>13}")
    print("-" * 64)
    for r in results:
        if r is None:
            continue
        cw = f"{r['call_wall']:.0f}" if r['call_wall'] else "n/a"
        pw = f"{r['put_wall']:.0f}" if r['put_wall'] else "n/a"
        d = "above" if (r['gamma_flip'] and r['spot'] >= r['gamma_flip']) else "below"
        print(f"  {r['ticker']}: spot is {d} flip | call wall {cw} "
              f"(resistance) | put wall {pw} (support) | "
              f"{r['n_contracts']} strikes")
    print("=" * 64)
    print("  POS gamma -> vol suppressed / mean-reverting.")
    print("  NEG gamma -> vol amplified / momentum & trend risk.")
    print("=" * 64)


def write_csv(results, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ticker", "expiry", "dte", "right", "strike",
                    "open_interest", "iv", "gamma", "gex_dollars_per_1pct"])
        for r in results:
            if r is None:
                continue
            for row in r["rows"]:
                w.writerow([row["ticker"], row["expiry"], row["dte"],
                            row["right"], row["strike"], row["oi"],
                            f"{row['iv']:.4f}", f"{row['gamma']:.6e}",
                            f"{row['gex']:.2f}"])


def write_json(results, path):
    summary = []
    for r in results:
        if r is None:
            continue
        summary.append({k: r[k] for k in (
            "ticker", "spot", "net_gex", "net_gex_bn", "gamma_flip",
            "call_wall", "put_wall", "n_contracts")})
    with open(path, "w") as f:
        json.dump({"as_of": dt.datetime.now().isoformat(),
                   "indices": summary}, f, indent=2)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Daily dealer GEX across indices.")
    ap.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS,
                    help=f"subset of {list(INDEX_MAP)}")
    ap.add_argument("--dte-max", type=int, default=None,
                    help="ignore expirations beyond N days (e.g. 60)")
    ap.add_argument("--csv", help="write per-strike detail to this path")
    ap.add_argument("--json", help="write summary JSON to this path")
    args = ap.parse_args()

    results = []
    for t in args.tickers:
        t = t.upper()
        if t not in INDEX_MAP:
            print(f"!! unknown ticker {t}, skipping", file=sys.stderr)
            continue
        symbol = INDEX_MAP[t][0]
        try:
            raw = fetch_chain(symbol)
            results.append(compute_gex(t, raw, dte_max=args.dte_max))
        except Exception as e:
            print(f"!! {t}: {e}", file=sys.stderr)
            results.append(None)

    print_report(results)
    if args.csv:
        write_csv(results, args.csv)
        print(f"per-strike CSV -> {args.csv}")
    if args.json:
        write_json(results, args.json)
        print(f"summary JSON  -> {args.json}")


if __name__ == "__main__":
    main()