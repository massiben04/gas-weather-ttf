# Gas prices and weather

Small learning project on how fast TTF gas prices react to weather surprises
(cold, low wind), 2022-2026.

When it gets cold, people heat more. When the wind drops, gas power plants
have to cover the gap. Both should push gas prices up. I wanted to check this with real data and see if a very simple rule could use it.

## What it does
1. Downloads TTF gas futures prices, daily temperature in Amsterdam and wind
   speed over the North Sea.
2. Looks at the link between winter prices and heating degree days.
3. Checks how fast the market reacts to a weather surprise (colder or less
   windy than the last 5 days), using correlations at different lags.
4. Backtests one simple rule (long after a cold surprise, short after a warm
   one) with trading costs, and compares it to buy and hold.

## Run it
    pip install -r requirements.txt
    python gas_weather.py --start 2022-01-01

## What I found
On daily returns, the link has the right sign on the same day (about +0.055
for cold and +0.045 for low wind), but it is small and disappears from the
next day. This suggests the market prices weather news very quickly.
My simple rule (long after a cold surprise, short after a warm one) lost
money, with a Sharpe ratio of -0.68, and did worse than buy and hold
(-94% against -21% over 2022-2026). This is what I would expect if weather
information is already in the price.

![Results](results.png)

## Limits
- It's only one market, with one rule, and only a few years of data. This is of course not a trading strategy.
- I used realised weather, while traders use forecasts.
- The Yahoo continuous futures contract may have roll gaps.
- Weather data comes from a single location.

## What I would do next
- Use weather forecast changes instead of realised weather
- Add gas storage levels and LNG arrivals
- Look at day-ahead power prices
