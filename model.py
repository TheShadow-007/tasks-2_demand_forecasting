"""Demand forecasting logic: pandas tables in, pandas tables out. No file or page code."""
import lightgbm as lgb
import numpy as np
import pandas as pd

# ------------------------------- SETTINGS ------------------------------------
TODAY = pd.Timestamp("2026-12-21")
HORIZON_DAYS = 28
MIN_HISTORY_DAYS = 56          # history needed before a training example is made
TRAIN_STEP_DAYS = 7
TEST_PERIODS = 4               # reported 4-week tests (latest one plus 3 earlier)
TUNE_PERIODS = 2               # older 4-week periods used only to pick model settings
HISTORY_WEEKS = 16
TOP_N = 10
TREND_MIN_CASES = 20           # ignore very small series in rising/falling lists
JUMP_MULTIPLIER = 3.0          # a day this many times the usual day is a jump
JUMP_MIN_CASES = 10
LOW_QUANTILE = 0.10
HIGH_QUANTILE = 0.90
SEED = 42
MAIN_FESTIVAL = "diwali|deepavali"   # event names of the festival that moves demand most
CANCELLED_STATUSES = {"cancelled", "canceled", "rejected", "void"}
NATIONAL_REGIONS = {"all", "india", "national", "all india", "pan india", "pan-india"}
BASE_PARAMS = {"objective": "regression_l1", "learning_rate": 0.03, "feature_fraction": 0.85,
               "bagging_fraction": 0.85, "bagging_freq": 1, "lambda_l2": 2.0,
               "seed": SEED, "deterministic": True, "force_row_wise": True, "verbosity": -1}
CANDIDATES = [
    {"num_leaves": 7, "min_data_in_leaf": 100, "rounds": 300},
    {"num_leaves": 15, "min_data_in_leaf": 60, "rounds": 500},
    {"num_leaves": 31, "min_data_in_leaf": 40, "rounds": 700},
]

KEYS = ["item_code", "location"]
CATEGORICAL = ["item_code", "location", "category", "factory", "city", "state", "type"]
NUMERIC_META = ["cost_per_case", "price_per_case", "margin_per_case",
                "shelf_life_days", "cases_per_pallet"]
REQUIRED = {
    "daily_sales": ["date", "location", "item_code", "ordered_qty", "sold_qty"],
    "products": ["item_code", "product", "category", "cost_per_case", "price_per_case",
                 "margin_per_case", "shelf_life_days", "cases_per_pallet", "factory"],
    "locations": ["location", "city", "state", "type"],
    "festivals_holidays": ["date", "event", "type", "region"],
    "promotions": ["promo_id", "location", "item_code", "start_date", "end_date",
                   "promo_type", "cost_pct", "status"],
}


# ------------------------------- PREPARATION ---------------------------------

# Converts a column to dates and stops if any value cannot be read.
def _to_dates(column: pd.Series, name: str) -> pd.Series:
    dates = pd.to_datetime(column, errors="coerce")
    if dates.isna().any():
        raise ValueError(f"{name} has unreadable dates, e.g. {column[dates.isna()].iloc[0]!r}")
    return dates.dt.normalize()


# Checks the five input tables and returns cleaned copies.
def prepare_data(daily_sales, products, locations, festivals_holidays, promotions) -> dict:
    tables = {"daily_sales": daily_sales, "products": products, "locations": locations,
              "festivals_holidays": festivals_holidays, "promotions": promotions}
    for name, table in tables.items():
        missing = [c for c in REQUIRED[name] if c not in table.columns]
        if missing:
            raise ValueError(f"{name}.csv is missing columns: {missing}")
    tables = {name: table.copy() for name, table in tables.items()}
    for table in tables.values():
        for col in KEYS:
            if col in table.columns:
                table[col] = table[col].astype(str).str.strip()

    sales = tables["daily_sales"]
    prod, loc = tables["products"], tables["locations"]
    if prod["item_code"].duplicated().any() or loc["location"].duplicated().any():
        raise ValueError("products.csv and locations.csv need one row per code.")

    sales["date"] = _to_dates(sales["date"], "daily_sales.date")
    sales["ordered_qty"] = pd.to_numeric(sales["ordered_qty"], errors="coerce")
    if sales["ordered_qty"].isna().any() or (sales["ordered_qty"] < 0).any():
        raise ValueError("ordered_qty must be a number of zero or more in every row.")
    unknown = ~sales["item_code"].isin(prod["item_code"]) | ~sales["location"].isin(loc["location"])
    if unknown.any():
        raise ValueError(f"daily_sales has unknown codes: {sales.loc[unknown, KEYS].head(5).to_dict('records')}")
    sales = sales[sales["date"] <= TODAY]
    if sales.empty or sales["date"].max() < TODAY:
        raise ValueError(f"daily_sales must contain data up to {TODAY.date()}.")

    loc = loc[loc["location"].isin(sales["location"])]  # only warehouses that have sales
    fest = tables["festivals_holidays"]
    fest["date"] = _to_dates(fest["date"], "festivals_holidays.date")
    promo = tables["promotions"]
    promo["start_date"] = _to_dates(promo["start_date"], "promotions.start_date")
    promo["end_date"] = _to_dates(promo["end_date"], "promotions.end_date")
    promo["cost_pct"] = pd.to_numeric(promo["cost_pct"], errors="coerce").fillna(0.0)

    return {"sales": sales, "products": prod, "locations": loc,
            "festivals": fest, "promotions": promo}


# Lists data points that would silently weaken the forecast.
def data_warnings(data: dict) -> pd.DataFrame:
    fest, promo, loc = data["festivals"], data["promotions"], data["locations"]
    places = set(loc["state"].astype(str).str.strip().str.lower())
    places |= set(loc["city"].astype(str).str.strip().str.lower())
    regions = set(fest["region"].astype(str).str.strip().str.lower())
    notes = []
    if not fest["event"].astype(str).str.lower().str.contains(MAIN_FESTIVAL).any():
        notes.append(f"No festival event matches '{MAIN_FESTIVAL}'. Set MAIN_FESTIVAL in model.py.")
    unmatched = sorted(regions - places - NATIONAL_REGIONS)
    if unmatched:
        notes.append(f"Festival regions matching no warehouse (ignored): {unmatched}")
    bad = ~promo["item_code"].isin(data["products"]["item_code"]) | ~promo["location"].isin(loc["location"])
    if bad.any():
        notes.append(f"{int(bad.sum())} promotion rows have an unknown item_code or location (ignored).")
    future = (promo["end_date"] > TODAY) & (promo["start_date"] <= TODAY + pd.Timedelta(days=HORIZON_DAYS))
    if not future.any():
        notes.append("No promotions are planned in the forecast period.")
    notes.append(f"Promotion status values found: {sorted(promo['status'].astype(str).unique())}; "
                 f"excluded: {sorted(CANCELLED_STATUSES)}")
    return pd.DataFrame({"warning": notes})


# Builds a day x (product, warehouse) table of ordered cases; missing days count as zero.
def demand_matrix(data: dict) -> pd.DataFrame:
    sales = data["sales"]
    columns = pd.MultiIndex.from_product(
        [sorted(data["products"]["item_code"]), sorted(data["locations"]["location"])], names=KEYS)
    dates = pd.date_range(sales["date"].min(), TODAY, freq="D")
    wide = sales.pivot_table(index="date", columns=KEYS, values="ordered_qty", aggfunc="sum")
    return wide.reindex(index=dates, columns=columns).fillna(0.0).astype(float)


# Replaces one-off spikes with the usual daily level, using only earlier days.
def remove_spikes(demand: pd.DataFrame) -> pd.DataFrame:
    usual = demand.shift(1).rolling(28, min_periods=14).median()
    spike = (usual > 0) & (demand > usual * JUMP_MULTIPLIER) & (demand >= JUMP_MIN_CASES)
    return demand.mask(spike, usual)


# Builds daily tables of planned offers and festivals, including the forecast period.
def calendar_matrices(data: dict, columns: pd.MultiIndex, first_date) -> tuple:
    dates = pd.date_range(first_date, TODAY + pd.Timedelta(days=HORIZON_DAYS), freq="D")
    offer = pd.DataFrame(0.0, index=dates, columns=columns)
    cost = offer.copy()
    festival = offer.copy()

    promo = data["promotions"]
    active = ~promo["status"].astype(str).str.strip().str.lower().isin(CANCELLED_STATUSES)
    for row in promo[active].itertuples():
        key = (row.item_code, row.location)
        if key in offer.columns:
            offer.loc[row.start_date:row.end_date, key] = 1.0
            cost.loc[row.start_date:row.end_date, key] = row.cost_pct

    fest = data["festivals"]
    region = fest["region"].astype(str).str.strip().str.lower()
    for row in data["locations"].itertuples():
        own = {str(row.state).strip().lower(), str(row.city).strip().lower()}
        days = fest.loc[region.isin(own | NATIONAL_REGIONS), "date"]
        cols = columns.get_level_values("location") == row.location
        festival.loc[dates.isin(days), cols] = 1.0
    return offer, cost, festival


# Gathers every table the feature builder needs, so it is prepared only once.
def prepare_inputs(data: dict) -> dict:
    demand = demand_matrix(data)
    offer, cost, festival = calendar_matrices(data, demand.columns, demand.index[0])
    meta = demand.columns.to_frame(index=False)
    meta = meta.merge(data["products"], on="item_code", how="left")
    meta = meta.merge(data["locations"], on="location", how="left")
    for col in CATEGORICAL:
        meta[col + "_code"] = pd.Categorical(meta[col].astype(str)).codes
    for col in NUMERIC_META:
        meta[col] = pd.to_numeric(meta[col], errors="coerce")
    fest = data["festivals"]
    main = fest[fest["event"].astype(str).str.lower().str.contains(MAIN_FESTIVAL)]
    main_days = list(main.groupby(main["date"].dt.year)["date"].min())
    return {"main_days": main_days, "demand": demand, "clean": remove_spikes(demand), "offer": offer,
            "cost": cost, "festival": festival, "meta": meta}


# ------------------------------- FEATURES ------------------------------------

# Works out one row of model inputs per product and warehouse, as known on the anchor date.
def build_features(inputs: dict, anchor: pd.Timestamp) -> pd.DataFrame:
    day = pd.Timedelta(days=1)
    demand, clean, meta = inputs["demand"], inputs["clean"], inputs["meta"]
    past = clean.loc[:anchor]
    start, end = anchor + day, anchor + HORIZON_DAYS * day

    rows = meta[KEYS].copy()
    for col in CATEGORICAL:
        rows[col + "_code"] = meta[col + "_code"]
    for col in NUMERIC_META:
        rows[col] = meta[col]

    # Recent sales, all scaled to a 28-day total.
    for days in (7, 14, 28, 56):
        rows[f"sales_{days}d"] = past.tail(days).mean().to_numpy() * HORIZON_DAYS
    rows["previous_28d"] = past.iloc[-56:-28].sum().to_numpy()
    rows["daily_std_28d"] = past.tail(28).std().to_numpy()
    rows["zero_day_share_56d"] = (past.tail(56) == 0).mean().to_numpy()

    # Same period one year earlier; left empty when history is too short.
    year = 364 * day
    near = [d for d in inputs["main_days"] if -28 <= (d - start).days <= 56]
    rows["days_to_main_festival"] = (near[0] - start).days if near else np.nan
    if near:  # line up last year by the festival, not by the calendar date
        earlier = [d for d in inputs["main_days"] if 300 <= (near[0] - d).days <= 420]
        if earlier:
            year = near[0] - earlier[0]
    if start - year - HORIZON_DAYS * day >= clean.index[0]:
        next_ly = clean.loc[start - year:end - year].sum().to_numpy()
        prior_ly = clean.loc[start - year - HORIZON_DAYS * day:anchor - year].sum().to_numpy()
        rows["last_year_28d"] = next_ly
        rows["last_year_change"] = (next_ly + 1) / (prior_ly + 1)
    else:
        rows["last_year_28d"] = np.nan
        rows["last_year_change"] = np.nan

    # Time of year, plus festivals and offers already known in advance.
    angle = 2 * np.pi * start.dayofyear / 365.25
    rows["year_sin"], rows["year_cos"] = np.sin(angle), np.cos(angle)
    ahead = inputs["festival"].loc[start:]
    upcoming = ahead.to_numpy()
    rows["days_to_next_festival"] = np.where(upcoming.any(axis=0), upcoming.argmax(axis=0), np.nan)
    for name in ("festival", "offer"):
        rows[f"{name}_days_next"] = inputs[name].loc[start:end].sum().to_numpy()
        rows[f"{name}_days_past"] = inputs[name].loc[anchor - 27 * day:anchor].sum().to_numpy()
    rows["offer_cost_pct_next"] = inputs["cost"].loc[start:end].mean().to_numpy()

    rows["baseline"] = demand.loc[:anchor].tail(HORIZON_DAYS).sum().to_numpy()
    return rows


# Builds training examples every week whose full 28-day result is known by last_date.
def training_table(inputs: dict, last_date: pd.Timestamp) -> pd.DataFrame:
    demand = inputs["demand"]
    anchor = last_date - pd.Timedelta(days=HORIZON_DAYS)
    first = demand.index[0] + pd.Timedelta(days=MIN_HISTORY_DAYS - 1)
    parts = []
    while anchor >= first:
        rows = build_features(inputs, anchor)
        rows["target"] = demand.loc[anchor + pd.Timedelta(days=1):
                                    anchor + pd.Timedelta(days=HORIZON_DAYS)].sum().to_numpy()
        parts.append(rows)
        anchor -= pd.Timedelta(days=TRAIN_STEP_DAYS)
    if not parts:
        raise ValueError("Not enough sales history to train.")
    return pd.concat(parts, ignore_index=True)


# ------------------------------- MODEL ---------------------------------------

# Selects the model input columns from a feature table.
def model_inputs(rows: pd.DataFrame) -> pd.DataFrame:
    return rows.drop(columns=KEYS + ["target"], errors="ignore")


# Trains LightGBM to predict how demand will differ from the usual recent 28 days.
def fit_model(train: pd.DataFrame, settings: dict) -> lgb.Booster:
    params = {**BASE_PARAMS, **{k: v for k, v in settings.items() if k != "rounds"}}
    dataset = lgb.Dataset(model_inputs(train), label=train["target"] - train["sales_28d"],
                          categorical_feature=[c + "_code" for c in CATEGORICAL])
    return lgb.train(params, dataset, num_boost_round=settings["rounds"])


# Predicts 28-day demand, never below zero.
def predict_demand(booster: lgb.Booster, rows: pd.DataFrame) -> np.ndarray:
    return np.maximum(0.0, rows["sales_28d"].to_numpy() + booster.predict(model_inputs(rows)))


# Works out the error %: total absolute error over total actual demand.
def wape(actual, forecast) -> float:
    total = np.sum(actual)
    return float(np.sum(np.abs(np.asarray(forecast) - np.asarray(actual))) / total * 100) if total else np.nan


# Hides one 4-week period, trains on earlier data only, and forecasts it.
def test_period(inputs: dict, start: pd.Timestamp, settings: dict) -> pd.DataFrame:
    anchor = start - pd.Timedelta(days=1)
    booster = fit_model(training_table(inputs, anchor), settings)
    rows = build_features(inputs, anchor)
    result = rows[KEYS + ["baseline"]].copy()
    result["model"] = predict_demand(booster, rows)
    result["actual"] = inputs["demand"].loc[
        start:start + pd.Timedelta(days=HORIZON_DAYS - 1)].sum().to_numpy()
    return result


# Returns the start date of the n-th 4-week period counting back from today (0 = latest).
def period_start(n: int) -> pd.Timestamp:
    return TODAY - pd.Timedelta(days=HORIZON_DAYS * (n + 1) - 1)


# Picks settings on older periods, tests on recent ones, then trains on all data.
def train_model(data: dict) -> tuple:
    inputs = prepare_inputs(data)

    older = range(TEST_PERIODS, TEST_PERIODS + TUNE_PERIODS)
    scores = []
    for settings in CANDIDATES:
        results = [test_period(inputs, period_start(n), settings) for n in older]
        scores.append(np.mean([wape(r["actual"], r["model"]) for r in results]))
    best = CANDIDATES[int(np.argmin(scores))]

    metrics, errors = [], []
    for n in reversed(range(TEST_PERIODS)):
        start = period_start(n)
        result = test_period(inputs, start, best)
        metrics.append({"period_start": start.date(),
                        "period_end": (start + pd.Timedelta(days=HORIZON_DAYS - 1)).date(),
                        "simple_error_pct": round(wape(result["actual"], result["baseline"]), 2),
                        "model_error_pct": round(wape(result["actual"], result["model"]), 2)})
        errors.append((result["actual"] - result["model"]) / np.sqrt(result["model"] + 1))
    errors = pd.concat(errors)

    booster = fit_model(training_table(inputs, TODAY), best)
    bundle = {"booster": booster, "settings": best, "trained_up_to": TODAY,
              "series": inputs["demand"].columns.tolist(),
              "low_error": float(errors.quantile(LOW_QUANTILE)),
              "high_error": float(errors.quantile(HIGH_QUANTILE))}
    importance = pd.DataFrame({"input": booster.feature_name(),
                               "share_pct": booster.feature_importance(importance_type="gain")})
    importance["share_pct"] = (importance["share_pct"] / importance["share_pct"].sum() * 100).round(1)
    importance = importance.sort_values("share_pct", ascending=False).reset_index(drop=True)
    return bundle, pd.DataFrame(metrics), importance


# Forecasts the next 4 weeks with a likely low and high, using an already trained model.
def make_forecast(data: dict, bundle: dict) -> pd.DataFrame:
    inputs = prepare_inputs(data)
    if inputs["demand"].columns.tolist() != bundle["series"] or bundle["trained_up_to"] != TODAY:
        raise ValueError("The data or date changed since training. Run: python train.py")
    rows = build_features(inputs, TODAY)
    predicted = predict_demand(bundle["booster"], rows)
    spread = np.sqrt(predicted + 1)
    result = rows[KEYS].copy()
    result["forecast_4_weeks"] = predicted
    result["low"] = np.clip(predicted + bundle["low_error"] * spread, 0, predicted)
    result["high"] = np.maximum(predicted + bundle["high_error"] * spread, predicted)
    return result.round(2)


# ------------------------------- PAGE TABLES ---------------------------------

# Returns past weekly demand and the 4 forecast weeks for one product and warehouse.
def chart_table(data: dict, forecast: pd.DataFrame, item_code: str, location: str) -> pd.DataFrame:
    sales = data["sales"]
    series = sales[(sales["item_code"] == item_code) & (sales["location"] == location)]
    days = pd.date_range(TODAY - pd.Timedelta(days=HISTORY_WEEKS * 7 - 1), TODAY, freq="D")
    daily = series.groupby("date")["ordered_qty"].sum().reindex(days, fill_value=0)
    past = pd.DataFrame({"Actual": daily.to_numpy().reshape(HISTORY_WEEKS, 7).sum(axis=1)},
                        index=days[::7])

    row = forecast[(forecast["item_code"] == item_code) & (forecast["location"] == location)].iloc[0]
    weeks = HORIZON_DAYS // 7
    future = pd.DataFrame(
        {"Forecast": row["forecast_4_weeks"] / weeks, "Low": row["low"] / weeks,
         "High": row["high"] / weeks},
        index=pd.date_range(TODAY + pd.Timedelta(days=1), periods=weeks, freq="7D"))
    return pd.concat([past, future]).rename_axis("Week starting")


# Lists the products and warehouses rising and falling most (last 4 weeks vs the 4 before).
def demand_trends(data: dict) -> tuple:
    demand = demand_matrix(data)
    table = pd.DataFrame({"previous_28d": demand.iloc[-56:-28].sum(),
                          "last_28d": demand.tail(28).sum()}).reset_index()
    table = table[table[["previous_28d", "last_28d"]].max(axis=1) >= TREND_MIN_CASES].copy()
    table["change_cases"] = table["last_28d"] - table["previous_28d"]
    table["change_pct"] = (table["change_cases"] / table["previous_28d"].replace(0, np.nan) * 100).round(1)
    rising = table[table["change_cases"] > 0].nlargest(TOP_N, "change_cases")
    falling = table[table["change_cases"] < 0].nsmallest(TOP_N, "change_cases")
    return rising, falling


# Finds days far above the usual level, such as one-time bulk orders.
def unusual_jumps(data: dict) -> pd.DataFrame:
    demand = demand_matrix(data)
    usual = demand.shift(1).rolling(28, min_periods=14).median()
    spike = (usual > 0) & (demand >= usual * JUMP_MULTIPLIER) & (demand >= JUMP_MIN_CASES)
    table = pd.DataFrame({"ordered_qty": demand.where(spike).unstack(),
                          "usual_day": usual.where(spike).unstack()}).dropna()
    table = table.rename_axis(KEYS + ["date"]).reset_index()
    table["times_usual"] = (table["ordered_qty"] / table["usual_day"]).round(1)
    return table.sort_values("times_usual", ascending=False).reset_index(drop=True)
