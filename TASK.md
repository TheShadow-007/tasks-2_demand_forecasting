# Task 2: Demand forecast

**Time:** 2 days
**Use:** Python 3.11 and pandas for the logic. Any simple page to show the results (Streamlit is fine). The logic matters most, so keep the page basic.
**Method:** ML (LightGBM or scikit-learn). No AI/LLM calls inside the app.

You have about 18 months of daily sales for 40 products in 5 warehouses. Treat **21 Dec 2026** as today. All quantities are in cases.

## Build
A forecast of how many cases of each product each warehouse will need in the **next 4 weeks** (22 Dec 2026 to 18 Jan 2027).

## Steps
1. **Forecast `ordered_qty`, not `sold_qty`.** When stock runs out, sales drop but demand does not.
2. **Make a simple forecast first:** the next 4 weeks = the last 4 weeks. This is the number to beat.
3. **Train an ML model.** Useful inputs: recent sales, product, warehouse, category, time of year, days to the next festival, and offers.
4. **Test it fairly.** Hide the last 4 weeks (24 Nov to 21 Dec), train on what came before, forecast them, then compare. Repeat for at least 3 earlier 4-week periods.
5. **Never let the model see the future.** Anything after the forecast start date is off limits, except festival dates and planned offers.
6. **Then train on all the data** and forecast the next 4 weeks.

**Error % to report** = total of |forecast − actual| ÷ total actual × 100, using the 4-week total of each product in each warehouse.

## Target
Beat the simple forecast on average across your test periods. On the last 4 weeks the simple forecast is about 27% wrong. Aim for **under 20%**.

## Show on the page
- Pick a product and warehouse: past weekly demand and the 4-week forecast on one chart, with a likely low and high
- Error % of the simple forecast and of your model, side by side, for each test period
- Products whose demand is rising or falling most
- Unusual jumps, such as a one-time bulk order

## Data (`data/` folder)
| File | What it is |
|---|---|
| `daily_sales.csv` | 1 Jul 2025 to 21 Dec 2026: cases ordered and cases sold |
| `products.csv` | Product, category, price, margin |
| `locations.csv` | Warehouses, with city and state |
| `festivals_holidays.csv` | Dates, and which region each applies to |
| `promotions.csv` | Past and planned offers, by product and warehouse |

## How to write `model.py`
We will reuse this file in our own product, so:
- Write plain functions that take pandas tables and return pandas tables. Read the CSV files in `app.py`, not inside these functions.
- Keep the column names exactly as they are in the data.
- Put every setting (today's date, number of days, limits, rates) in one place at the top.
- Add a one-line comment above each function saying what it works out.

## Hand in
- `model.py`: all the calculations, with no page code in it
- `app.py`: the page, which only calls `model.py`
- `forecast.csv` with `item_code, location, forecast_4_weeks, low, high` (200 rows)
- A short README: how to run it, your error table, and which inputs mattered most

**Be careful:** if your error is under 5%, the model is probably seeing the future. Check step 5.
