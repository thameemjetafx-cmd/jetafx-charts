"""JetaFX automated key-level charts.

Fetches daily candles from Yahoo Finance, computes pivot levels and renders
weekly and daily charts (v2 dark trading-terminal style) into ./charts.
Also writes charts/levels.json with the numbers shown on each chart, so posts
and charts always agree. Run by GitHub Actions (see .github/workflows/charts.yml).
"""
import json
import os
import sys
import datetime as dt
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image

# key: (display name, Yahoo symbol, label shown on chart, decimals)
INSTRUMENTS = {
    "gold": ("GOLD", "GC=F", "XAU/USD", 2),
    "eurusd": ("EUR/USD", "EURUSD=X", "EURUSD", 4),
    "gbpusd": ("GBP/USD", "GBPUSD=X", "GBPUSD", 4),
    "us30": ("US30", "^DJI", "Dow Jones", 0),
}

BG = "#0D1117"
GRID = "#1F2633"
TEXT = "#E6EAF2"
MUTED = "#8B94A7"
UP = "#26A69A"
DOWN = "#EF5350"
RES = "#EF5350"
SUP = "#26A69A"
PIV = "#C9D1E0"
BRAND = "#F7CF12"

plt.rcParams["font.family"] = ["Fira Sans", "DejaVu Sans"]
HERE = os.path.dirname(os.path.abspath(__file__))
LOGO = os.path.join(HERE, "logo.png")
OUT = os.path.join(HERE, "charts")


def fetch(symbol):
    """Daily OHLC from Yahoo Finance as a DataFrame (date, open, high, low, close)."""
    test_csv = os.environ.get("JETA_TEST_CSV")
    if test_csv:
        df = pd.read_csv(test_csv, parse_dates=["date"])
        return df.sort_values("date").reset_index(drop=True)
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{requests.utils.quote(symbol, safe='')}"
    r = requests.get(url, params={"range": "3mo", "interval": "1d"},
                     headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    r.raise_for_status()
    res = r.json()["chart"]["result"][0]
    off = res["meta"].get("gmtoffset", 0)
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame({
        "date": [pd.Timestamp(t + off, unit="s").normalize() for t in res["timestamp"]],
        "open": q["open"], "high": q["high"], "low": q["low"], "close": q["close"],
    }).dropna()
    # one row per date (keep the last), oldest first
    df = df.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    return df


def pivots(H, L, C):
    P = (H + L + C) / 3
    return {"P": P, "R1": 2 * P - L, "S1": 2 * P - H, "R2": P + (H - L), "S2": P - (H - L),
            "H": H, "L": L, "C": C}


def logo_dark(path):
    im = Image.open(path).convert("RGBA")
    a = np.array(im).astype(np.int16)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    out = np.zeros_like(a)
    out[(r > 180) & (g > 150) & (b < 120)] = [255, 255, 255, 255]
    out[(r < 90) & (g < 90) & (b < 90)] = [247, 207, 18, 255]
    im2 = Image.fromarray(out.astype(np.uint8), "RGBA")
    return im2.crop(im2.getbbox())


def f(v, d):
    return f"{v:,.{d}f}"


def chip(fig, x, y, text, fc, tc, size=15, weight="bold", ha="left"):
    return fig.text(x, y, text, fontsize=size, fontweight=weight, color=tc, ha=ha, va="center",
                    bbox=dict(boxstyle="round,pad=0.45,rounding_size=0.35", fc=fc, ec="none"))


def render(df, lv, name, symbol, out, subtitle, tag, footer, d):
    P, R1, S1, R2, S2, C = lv["P"], lv["R1"], lv["S1"], lv["R2"], lv["S2"], lv["C"]
    k = df.tail(18).reset_index(drop=True)
    n = len(k)
    rng = R1 - S1
    zone = rng * 0.06

    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor=BG)
    ax = fig.add_axes([0.05, 0.13, 0.80, 0.63], facecolor=BG)
    x_proj = n + 4.5

    ax.axhspan(R1 - zone, R1 + zone, color=RES, alpha=0.13, lw=0, zorder=1)
    ax.axhspan(S1 - zone, S1 + zone, color=SUP, alpha=0.13, lw=0, zorder=1)
    ax.axhline(R1, color=RES, lw=1.6, zorder=2)
    ax.axhline(S1, color=SUP, lw=1.6, zorder=2)
    ax.axhline(P, color=PIV, lw=1.2, ls=(0, (5, 5)), alpha=0.8, zorder=2)

    for i, row in k.iterrows():
        col = UP if row.close >= row.open else DOWN
        ax.vlines(i, row.low, row.high, color=col, lw=1.5, zorder=3)
        lo, hi = sorted([row.open, row.close])
        ax.add_patch(FancyBboxPatch((i - 0.3, lo), 0.6, max(hi - lo, rng * 0.004),
                                    boxstyle="round,pad=0,rounding_size=0.06",
                                    fc=col, ec=col, lw=0, zorder=4, mutation_aspect=rng / 40))

    xl = n - 1
    ax.hlines(C, xl, x_proj, colors=TEXT, lw=1, ls=(0, (1, 3)), alpha=0.6, zorder=2)

    xs = xl + 0.9
    for tgt, rad, colr in ((R2 - rng * 0.05, -0.18, UP), (S2 + rng * 0.05, 0.18, DOWN)):
        start = C + rng * 0.03 if colr == UP else C - rng * 0.03
        ax.add_patch(FancyArrowPatch((xs, start), (x_proj - 0.6, tgt),
                                     connectionstyle=f"arc3,rad={rad}",
                                     arrowstyle="-|>,head_width=7,head_length=11",
                                     color=colr, lw=2.4, ls=(0, (4, 3)), zorder=6, mutation_scale=1))
    ax.text(x_proj - 0.4, R2 + rng * 0.02, f"Break above R1  \u2192  {f(R2, d)}", ha="right", va="bottom",
            fontsize=13, color=UP, fontweight="bold", zorder=7)
    ax.text(x_proj - 0.4, S2 - rng * 0.02, f"Break below S1  \u2192  {f(S2, d)}", ha="right", va="top",
            fontsize=13, color=DOWN, fontweight="bold", zorder=7)

    pad = rng * 0.22
    ax.set_ylim(min(k.low.min(), S2) - pad, max(k.high.max(), R2) + pad)
    ax.set_xlim(-0.8, x_proj)
    ax.yaxis.tick_right()
    ax.tick_params(colors=MUTED, labelsize=11, length=0, pad=10)
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(6))
    ticks = list(range(1, n, 4))
    ax.set_xticks(ticks)
    ax.set_xticklabels([k.date[i].strftime("%d %b") for i in ticks])
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    for s in ax.spines.values():
        s.set_visible(False)

    tr = ax.transData
    tags = [("R1", R1, RES, "#FFFFFF"), ("PIVOT", P, PIV, BG), ("LAST", C, TEXT, BG), ("S1", S1, SUP, "#FFFFFF")]
    ys = [fig.transFigure.inverted().transform(tr.transform((0, t[1])))[1] for t in tags]
    order = sorted(range(len(tags)), key=lambda i: -ys[i])
    gap = 0.048
    for a_, b_ in zip(order, order[1:]):
        if ys[a_] - ys[b_] < gap:
            mid = (ys[a_] + ys[b_]) / 2
            ys[a_], ys[b_] = mid + gap / 2, mid - gap / 2
    for (lab, v, fc, tc), y in zip(tags, ys):
        chip(fig, 0.868, y, f"{lab}  {f(v, d)}", fc, tc, size=12.5)
    ax.set_yticklabels([])

    rend = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    t1 = fig.text(0.05, 0.905, name, fontsize=40, fontweight="bold", color=TEXT, va="center")
    x1 = inv.transform((t1.get_window_extent(rend).x1, 0))[0] + 0.012
    t2 = fig.text(x1, 0.895, symbol, fontsize=20, color=MUTED, va="center")
    x2 = inv.transform((t2.get_window_extent(rend).x1, 0))[0] + 0.015
    fig.text(0.05, 0.835, subtitle, fontsize=17, color=MUTED, va="center")
    chip(fig, x2, 0.897, tag, "#1F2633", BRAND, size=12)
    fig.text(0.05, 0.055, footer, fontsize=10.5, color=MUTED, va="center")
    fig.text(0.95, 0.055, "jetafx.com", fontsize=12, fontweight="bold", color=TEXT, ha="right", va="center")

    fig.savefig(out, facecolor=BG)
    plt.close(fig)

    base = Image.open(out).convert("RGBA")
    lg = logo_dark(LOGO)
    h = 64
    lg = lg.resize((int(lg.width * h / lg.height), h), Image.LANCZOS)
    base.alpha_composite(lg, (base.width - lg.width - 96, int(base.height * 0.095) - h // 2))
    base.convert("RGB").save(out)


def main():
    os.makedirs(OUT, exist_ok=True)
    ist_today = dt.datetime.now(ZoneInfo("Asia/Kolkata")).date()
    today = pd.Timestamp(dt.datetime.now(dt.timezone.utc).date())
    result = {"generated_at_ist": dt.datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%d %H:%M"),
              "instruments": {}}
    failed = []

    for key, (name, ysym, label, d) in INSTRUMENTS.items():
        try:
            full = fetch(ysym)
            df = full[full["date"] < today].reset_index(drop=True)  # completed days only
            last_price = float(full["close"].iloc[-1])

            # weekly: last fully completed Mon-Sun week
            wk = df["date"].dt.to_period("W-SUN")
            cur = pd.Timestamp(ist_today).to_period("W-SUN")
            wdf = df[wk < cur]
            lw = wdf[wdf["date"].dt.to_period("W-SUN") == wdf["date"].dt.to_period("W-SUN").iloc[-1]]
            wl = pivots(lw["high"].max(), lw["low"].min(), lw["close"].iloc[-1])
            wl["C"] = last_price
            nxt = (pd.Timestamp(lw["date"].iloc[-1]).to_period("W-SUN").end_time.normalize()
                   + pd.Timedelta(days=1))
            week = f"{nxt.strftime('%d')}\u2013{(nxt + pd.Timedelta(days=4)).strftime('%d %b %Y')}"
            render(wdf, wl, name, label, os.path.join(OUT, f"weekly_{key}.png"),
                   f"Key levels to watch  \u00b7  {week}", "WEEKLY OUTLOOK",
                   "Pivot points from last week's high, low & close. For information only, not investment advice. "
                   "CFDs carry a high risk of losing money rapidly due to leverage.", d)

            # daily: from the last completed trading day
            ld = df.iloc[-1]
            dl = pivots(ld["high"], ld["low"], ld["close"])
            dl["C"] = last_price
            render(df, dl, name, label, os.path.join(OUT, f"daily_{key}.png"),
                   f"Key levels to watch  \u00b7  {ist_today.strftime('%a %d %b %Y')}", "DAILY LEVELS",
                   "Pivot points from the previous session's high, low & close. For information only, not investment advice. "
                   "CFDs carry a high risk of losing money rapidly due to leverage.", d)

            def rd(x):
                return {kk: round(float(vv), d) for kk, vv in x.items()}
            result["instruments"][key] = {"name": name, "decimals": d, "last": round(last_price, d),
                                          "weekly": rd(wl), "weekly_label": week,
                                          "daily": rd(dl), "daily_session": str(ld["date"].date())}
            print(key, "ok", result["instruments"][key]["daily"])
        except Exception as e:  # keep going with the other instruments
            print(key, "FAILED:", repr(e), file=sys.stderr)
            failed.append(key)

    with open(os.path.join(OUT, "levels.json"), "w") as fh:
        json.dump(result, fh, indent=2)
    if failed and len(failed) == len(INSTRUMENTS):
        sys.exit(1)


if __name__ == "__main__":
    main()
