"""
Gas price vs temperature: a small learning project.

Question: does cold weather move European gas prices, and can a very simple
rule make money from it?

Data (downloaded when you run the script, nothing is stored in this repo):
  - TTF front-month gas futures (Yahoo Finance, ticker TTF=F)
  - Daily mean temperature in Amsterdam and wind speed over the North Sea
    (Open-Meteo archive, free, no key)

Run:
    pip install -r requirements.txt
    python gas_weather.py --start 2022-01-01
    python gas_weather.py --demo      # synthetic data, only to test the code
"""
import argparse
import datetime as dt

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TICKER = "TTF=F"
LAT, LON = 52.37, 4.90          # Amsterdam, close to the TTF hub
BASE_TEMP = 18.0                # degrees C: below this, people heat their homes
COST = 0.0005                   # assumed 0.05% cost each time the position changes
WINTER = [11, 12, 1, 2, 3]


# ---------- data ----------
def load_prices(start, end):
    import yfinance as yf

    df = yf.download(TICKER, start=start, end=end, auto_adjust=True, progress=False)
    s = df["Close"]
    if isinstance(s, pd.DataFrame):
        s = s.iloc[:, 0]
    s = s.rename("price")
    s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
    return s.dropna()


def _open_meteo(var, lat, lon, start, end, name):
    import requests

    r = requests.get(
        "https://archive-api.open-meteo.com/v1/archive",
        params={
            "latitude": lat,
            "longitude": lon,
            "start_date": start,
            "end_date": end,
            "daily": var,
            "timezone": "UTC",
        },
        timeout=30,
    )
    r.raise_for_status()
    d = r.json()["daily"]
    return pd.Series(d[var], index=pd.to_datetime(d["time"]), name=name).dropna()


def load_temperature(start, end):
    return _open_meteo("temperature_2m_mean", LAT, LON, start, end, "temp")


def load_wind(start, end):
    # Wind speed over the German Bight (North Sea), where a lot of offshore wind sits.
    return _open_meteo("wind_speed_10m_mean", 54.0, 7.5, start, end, "wind")


def synthetic_data(start, end, seed=0):
    """Fake data, only to test that the code runs. NOT real prices."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, end)
    day = idx.dayofyear.values
    temp = 10 - 9 * np.cos(2 * np.pi * (day - 15) / 365) + rng.normal(0, 3, len(idx))
    price = 30 * np.exp(np.cumsum(rng.normal(0, 0.03, len(idx))))
    wind = np.abs(rng.normal(25, 10, len(idx)))
    return (pd.Series(price, idx, name="price"), pd.Series(temp, idx, name="temp"),
            pd.Series(wind, idx, name="wind"))


# ---------- features ----------
def build_dataset(prices, temp, wind):
    df = pd.concat([prices, temp, wind], axis=1, join="inner").dropna()
    # Heating degree days: the colder it is, the more gas people burn.
    df["hdd"] = (BASE_TEMP - df["temp"]).clip(lower=0)
    df["ret"] = np.log(df["price"]).diff()
    # "Cold surprise": today's HDD compared with the average of the previous 5 days.
    df["cold_surprise"] = df["hdd"] - df["hdd"].rolling(5).mean().shift(1)
    # "Low wind surprise": less wind than the last 5 days means less wind power,
    # so gas plants have to run more.
    df["lowwind_surprise"] = -(df["wind"] - df["wind"].rolling(5).mean().shift(1))
    return df.dropna()


# ---------- analysis ----------
def price_vs_hdd(df):
    """Winter only: how much does the price level move per extra heating degree day?"""
    w = df[df.index.month.isin(WINTER)]
    slope, intercept = np.polyfit(w["hdd"], w["price"], 1)
    r2 = np.corrcoef(w["hdd"], w["price"])[0, 1] ** 2
    return w, slope, intercept, r2


def lag_correlations(df, col, max_lag=4):
    """Correlation between daily return and a surprise signal, same day and later days."""
    return {lag: df["ret"].corr(df[col].shift(lag)) for lag in range(0, max_lag + 1)}


def backtest(df, lag=2):
    """
    Rule: if it was colder than the last 5 days, go long. If warmer, go short.
    The signal is lagged by `lag` days, so we never use weather we could not know yet.
    No tuning of any parameter, on purpose (tuning on past data leads to overfitting).
    """
    pos = np.sign(df["cold_surprise"]).shift(lag).fillna(0)
    gross = pos * df["ret"]
    costs = pos.diff().abs().fillna(0) * COST
    net = gross - costs
    return pos, net


def stats(r):
    r = r.dropna()
    if len(r) < 2 or r.std() == 0:
        return {"days": len(r)}
    return {
        "days": int(len(r)),
        "total_return_%": float(round((np.exp(r.sum()) - 1) * 100, 1)),
        "sharpe": float(round(r.mean() / r.std() * np.sqrt(252), 2)),
        "hit_rate_%": float(round((r[r != 0] > 0).mean() * 100, 1)),
    }


def run(df, demo):
    tag = "SYNTHETIC DATA, NOT REAL\n" if demo else ""
    lines = [tag + f"Period: {df.index[0].date()} to {df.index[-1].date()}  ({len(df)} days)"]

    w, slope, intercept, r2 = price_vs_hdd(df)
    lines.append(
        f"\n1) Winter months, price level vs heating degree days\n"
        f"   +1 HDD is linked to {slope:+.2f} EUR/MWh, R-squared = {r2:.2f}\n"
        f"   (a link in LEVELS can come from the season itself, so do not read it as cause)"
    )

    lines.append("\n2) Daily return vs weather surprises, same day and later days")
    for col, label in [("cold_surprise", "colder than last 5 days"),
                       ("lowwind_surprise", "less wind than last 5 days")]:
        lc = lag_correlations(df, col)
        lines.append(f"   {label}")
        for lag, c in lc.items():
            lines.append(f"     lag {lag}: correlation {c:+.3f}")
    lines.append("   If the market reacts fast, only lag 0 should be clearly non zero.")

    pos, net = backtest(df)
    half = len(df) // 2
    lines.append("\n3) Simple rule backtest (long if colder than last 5 days, else short)")
    lines.append(f"   whole period : {stats(net)}")
    lines.append(f"   first half   : {stats(net.iloc[:half])}")
    lines.append(f"   second half  : {stats(net.iloc[half:])}")
    lines.append(f"   buy and hold : {stats(df['ret'])}")
    lines.append(f"   trades (position changes): {int(pos.diff().abs().fillna(0).gt(0).sum())}")
    lines.append(
        "\nRead this with care: one rule, one market, a few years of data. "
        "A good number here is a reason to ask more questions, not a trading edge."
    )
    text = "\n".join(lines)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].scatter(w["hdd"], w["price"], s=8, alpha=0.5)
    xs = np.linspace(w["hdd"].min(), w["hdd"].max(), 50)
    ax[0].plot(xs, slope * xs + intercept, color="black")
    ax[0].set_xlabel("Heating degree days (base 18C)")
    ax[0].set_ylabel("TTF price")
    ax[0].set_title(tag.strip() + " Winter: price vs cold" if demo else "Winter: price vs cold")
    ax[1].plot(np.exp(net.cumsum()), label="Rule (after costs)")
    ax[1].plot(np.exp(df["ret"].cumsum()), label="Buy and hold", alpha=0.6)
    ax[1].legend()
    ax[1].set_title(tag.strip() + " Cumulative growth of 1" if demo else "Cumulative growth of 1")
    fig.tight_layout()
    fig.savefig("results_demo.png" if demo else "results.png", dpi=130)
    return text


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2022-01-01")
    p.add_argument("--end", default=dt.date.today().isoformat())
    p.add_argument("--demo", action="store_true", help="use synthetic data to test the code")
    a = p.parse_args()

    if a.demo:
        prices, temp, wind = synthetic_data(a.start, a.end)
    else:
        prices = load_prices(a.start, a.end)
        temp = load_temperature(a.start, a.end)
        wind = load_wind(a.start, a.end)
    df = build_dataset(prices, temp, wind)
    text = run(df, a.demo)
    print(text)
    with open("results_demo.txt" if a.demo else "results.txt", "w") as f:
        f.write(text)


if __name__ == "__main__":
    main()
