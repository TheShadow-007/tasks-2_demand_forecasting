"""Run once: tests and trains the model, then saves model.pkl, forecast.csv, backtest.csv, README.md."""
import pickle
from pathlib import Path

import pandas as pd

import model

ROOT = Path(__file__).parent
CODES = {"item_code": str, "location": str}


# Reads the five CSV files from data/.
def read_data() -> dict:
    names = ["daily_sales", "products", "locations", "festivals_holidays", "promotions"]
    return model.prepare_data(*[pd.read_csv(ROOT / "data" / f"{n}.csv", dtype=CODES) for n in names])


# Turns a table into Markdown text.
def markdown_table(table: pd.DataFrame) -> str:
    lines = [list(table.columns), ["---"] * len(table.columns)] + table.astype(str).values.tolist()
    return "\n".join("| " + " | ".join(map(str, line)) + " |" for line in lines)


# Trains the model and writes every output file.
def main() -> None:
    data = read_data()
    for note in model.data_warnings(data)["warning"]:
        print("NOTE:", note)

    print("Testing and training...")
    bundle, metrics, importance = model.train_model(data)
    forecast = model.make_forecast(data, bundle)

    with open(ROOT / "model.pkl", "wb") as file:
        pickle.dump(bundle, file)
    forecast.to_csv(ROOT / "forecast.csv", index=False)
    metrics.to_csv(ROOT / "backtest.csv", index=False)

    simple = metrics["simple_error_pct"].mean()
    ml = metrics["model_error_pct"].mean()
    latest = metrics["model_error_pct"].iloc[-1]
    verdict = (f"Average error: simple {simple:.2f}%, model {ml:.2f}%. "
               f"The model {'beats' if ml < simple else 'does NOT beat'} the simple forecast. "
               f"Latest 4 weeks: {latest:.2f}% (target under 20%: {'met' if latest < 20 else 'not met'}).")
    if latest < 5:
        verdict += " Error under 5%: check for future data leaking into the model."

    readme = f"""# Demand forecast

## Run
Python 3.11. Put the five CSV files in `data/`.

    pip install -r requirements.txt
    python train.py
    streamlit run app.py

## Error table
Error % = total |forecast - actual| / total actual x 100, on 4-week totals.

{markdown_table(metrics)}

{verdict}

## Inputs that mattered most
The model predicts the change from the recent 28 days (`sales_28d`). Share of total gain:

{markdown_table(importance.head(8))}

## Assumptions
- A day with no row in daily_sales means zero cases ordered.
- Low/high is the 10th to 90th percentile of test errors. The chart splits it evenly by week.
- Model settings are chosen on two periods older than the ones in the table.
"""
    (ROOT / "README.md").write_text(readme, encoding="utf-8")
    print(metrics.to_string(index=False))
    print(verdict)
    print(f"Saved model.pkl, forecast.csv ({len(forecast)} rows), backtest.csv, README.md")


if __name__ == "__main__":
    main()