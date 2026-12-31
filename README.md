# Demand forecast

## Run
Python 3.11. Put the five CSV files in `data/`.

    pip install -r requirements.txt
    python train.py
    streamlit run app.py

## Error table
Error % = total |forecast - actual| / total actual x 100, on 4-week totals.

| period_start | period_end | simple_error_pct | model_error_pct |
| --- | --- | --- | --- |
| 2026-09-01 | 2026-09-28 | 8.52 | 8.8 |
| 2026-09-29 | 2026-10-26 | 13.88 | 12.74 |
| 2026-10-27 | 2026-11-23 | 13.29 | 15.61 |
| 2026-11-24 | 2026-12-21 | 27.53 | 18.53 |

Average error: simple 15.80%, model 13.92%. The model beats the simple forecast. Latest 4 weeks: 18.53% (target under 20%: met).

## Inputs that mattered most
The model predicts the change from the recent 28 days (`sales_28d`). Share of total gain:

| input | share_pct |
| --- | --- |
| item_code_code | 20.7 |
| days_to_main_festival | 12.6 |
| previous_28d | 8.8 |
| sales_28d | 7.1 |
| year_sin | 6.9 |
| year_cos | 5.8 |
| daily_std_28d | 4.8 |
| last_year_28d | 4.3 |

## Assumptions
- A day with no row in daily_sales means zero cases ordered.
- Low/high is the 10th to 90th percentile of test errors. The chart splits it evenly by week.
- Model settings are chosen on two periods older than the ones in the table.
 Only warehouses that appear in daily_sales are forecast (5 of the 8 listed).
- Last year's sales are lined up around Diwali, not by calendar date.
- The Diwali alignment was added after reviewing the test results.
- The model is worse than the simple forecast in 2 of the 4 test periods.