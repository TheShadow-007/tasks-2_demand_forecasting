"""Sanity checks. Run after train.py: python check.py"""
import pandas as pd

import model
from train import ROOT, read_data

data = read_data()
forecast = pd.read_csv(ROOT / "forecast.csv")


# Prints PASS or FAIL for one check.
def check(name: str, ok: bool) -> None:
    print("PASS" if ok else "FAIL", "-", name)


check("200 forecast rows", len(forecast) == 200)
check("no empty values", not forecast.isna().any().any())
check("one row per product and warehouse", not forecast.duplicated(["item_code", "location"]).any())
check("0 <= low <= forecast <= high",
      ((forecast["low"] >= 0) & (forecast["low"] <= forecast["forecast_4_weeks"])
       & (forecast["forecast_4_weeks"] <= forecast["high"])).all())

# Change every sale after a past date: the model inputs for that date must stay the same.
anchor = model.TODAY - pd.Timedelta(days=28)
changed = dict(data, sales=data["sales"].copy())
changed["sales"].loc[changed["sales"]["date"] > anchor, "ordered_qty"] *= 10
before = model.build_features(model.prepare_inputs(data), anchor)
after = model.build_features(model.prepare_inputs(changed), anchor)
check("model inputs do not use future sales", before.equals(after))

last = model.demand_matrix(data).tail(28).to_numpy().sum()
ahead = forecast["forecast_4_weeks"].sum()
print(f"Last 4 weeks: {last:,.0f} cases | Next 4 weeks forecast: {ahead:,.0f} cases ({(ahead / last - 1) * 100:+.1f}%)")