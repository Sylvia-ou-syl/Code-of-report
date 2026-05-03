from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib"))
(PROJECT_ROOT / ".matplotlib").mkdir(exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DEFAULT_DATA_ROOT = Path("/Users/aldrineluo/Desktop/seem3650")
DEFAULT_EXTRA_ROOT = Path("/Users/aldrineluo/Desktop")

DISTRICT_REGION = {
    "Central and Western": "Hong Kong Island",
    "Wan Chai": "Hong Kong Island",
    "Eastern": "Hong Kong Island",
    "Southern": "Hong Kong Island",
    "Yau Tsim Mong": "Kowloon",
    "Sham Shui Po": "Kowloon",
    "Kowloon City": "Kowloon",
    "Wong Tai Sin": "Kowloon",
    "Kwun Tong": "Kowloon",
    "Kwai Tsing": "New Territories",
    "Tsuen Wan": "New Territories",
    "Tuen Mun": "New Territories",
    "Yuen Long": "New Territories",
    "North": "New Territories",
    "Tai Po": "New Territories",
    "Sha Tin": "New Territories",
    "Sai Kung": "New Territories",
    "Islands": "New Territories",
}

TC_TO_EN = {
    "中西區": "Central and Western",
    "中西区": "Central and Western",
    "灣仔區": "Wan Chai",
    "湾仔区": "Wan Chai",
    "東區": "Eastern",
    "东区": "Eastern",
    "南區": "Southern",
    "南区": "Southern",
    "油尖旺區": "Yau Tsim Mong",
    "油尖旺区": "Yau Tsim Mong",
    "深水埗區": "Sham Shui Po",
    "深水埗区": "Sham Shui Po",
    "九龍城區": "Kowloon City",
    "九龙城区": "Kowloon City",
    "黃大仙區": "Wong Tai Sin",
    "黄大仙区": "Wong Tai Sin",
    "觀塘區": "Kwun Tong",
    "观塘区": "Kwun Tong",
    "葵青區": "Kwai Tsing",
    "葵青区": "Kwai Tsing",
    "荃灣區": "Tsuen Wan",
    "荃湾区": "Tsuen Wan",
    "屯門區": "Tuen Mun",
    "屯门区": "Tuen Mun",
    "元朗區": "Yuen Long",
    "元朗区": "Yuen Long",
    "北區": "North",
    "北区": "North",
    "大埔區": "Tai Po",
    "大埔区": "Tai Po",
    "沙田區": "Sha Tin",
    "沙田区": "Sha Tin",
    "西貢區": "Sai Kung",
    "西贡区": "Sai Kung",
    "離島區": "Islands",
    "离岛区": "Islands",
}

CLASS_AREA_M2 = {
    "A": 30.0,
    "B": 55.0,
    "C": 85.0,
    "D": 130.0,
    "E": 180.0,
}

REGION_COLS = {
    "A": {"Hong Kong Island": 5, "Kowloon": 8, "New Territories": 11},
    "B": {"Hong Kong Island": 14, "Kowloon": 17, "New Territories": 20},
    "C": {"Hong Kong Island": 23, "Kowloon": 26, "New Territories": 29},
    "D": {"Hong Kong Island": 32, "Kowloon": 35, "New Territories": 38},
    "E": {"Hong Kong Island": 41, "Kowloon": 44, "New Territories": 47},
}

MODEL_FEATURES = [
    "region",
    "active_median_income",
    "population_density",
    "public_housing_share",
    "unemployment_rate",
    "housing_units",
    "housing_units_per_1000_people",
    "dist_to_cbd_km",
    "mtr_stations",
    "total_pt_stops",
    "est_travel_time_min",
    "light_public_housing_units",
    "price_per_m2",
]

TARGET_LEAKAGE_FEATURES = {
    "median_income",
    "regional_monthly_rent_class_b",
    "regional_rent_per_m2_class_b",
    "rent_to_income",
    "rental_index_a",
    "rental_index_b",
    "rental_index_c",
    "rental_index_d",
    "rental_index_e",
    "rental_index_all_classes",
    "rent_per_m2_growth",
}


def clean_district_name(value: object) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    text = re.sub(r"\s*\([^)]*\)", "", text).strip()
    if text in ("全香港", "香港", "Hong Kong", ""):
        return None
    return TC_TO_EN.get(text, text)


def to_number(value: object) -> float:
    if pd.isna(value):
        return np.nan
    text = str(value)
    text = text.replace(",", "").replace("(", "").replace(")", "").strip()
    text = text.replace("N.A.", "").replace("-", "")
    return pd.to_numeric(text, errors="coerce")


def read_income(path: Path) -> pd.DataFrame:
    raw = pd.read_excel(path, header=None)
    df = raw.iloc[5:, [0, 1, 2, 3, 4]].copy()
    df.columns = [
        "year",
        "district",
        "household_size",
        "median_income",
        "active_median_income",
    ]
    df["year"] = df["year"].ffill()
    df["district_en"] = df["district"].map(clean_district_name)
    for col in ["year", "household_size", "median_income", "active_median_income"]:
        df[col] = df[col].map(to_number)
    df = df.dropna(subset=["year", "district_en", "median_income"])
    df["year"] = df["year"].astype(int)
    return df[
        ["year", "district_en", "household_size", "median_income", "active_median_income"]
    ]


def read_population_density(path: Path) -> pd.DataFrame:
    raw = pd.read_excel(path, header=None)
    rows = []
    for _, row in raw.iloc[6:].iterrows():
        district = clean_district_name(row.iloc[1])
        if district is None:
            continue
        for offset, year in enumerate([2022, 2023, 2024, 2025]):
            rows.append(
                {
                    "year": year,
                    "district_en": district,
                    "land_area_km2": to_number(row.iloc[2 + offset]),
                    "population_000": to_number(row.iloc[6 + offset]),
                    "population_density": to_number(row.iloc[10 + offset]),
                }
            )
    return pd.DataFrame(rows).dropna(subset=["district_en"])


def read_mtr(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    keep = [
        "district_en",
        "dist_to_cbd_km",
        "mtr_stations",
        "kmb_stops",
        "ctb_stops",
        "total_pt_stops",
        "has_mtr",
        "est_travel_time_min",
    ]
    df = df[keep].copy()
    df["has_mtr"] = df["has_mtr"].astype(int)
    return df


def read_public_housing_and_unemployment(path: Path) -> pd.DataFrame:
    ph = pd.read_excel(path, sheet_name="X6_公屋百分比")
    ph = ph.rename(
        columns={
            "年份": "year",
            "district_en": "district_en",
            "公屋住户人数": "public_housing_households",
            "所有住户人数": "all_households",
            "百分比": "public_housing_share",
        }
    )
    ph["district_en"] = ph["district_en"].map(clean_district_name)

    unemp = pd.read_excel(path, sheet_name="X5_地区面板")
    unemp = unemp.rename(columns={"年份": "year", "district_en": "district_en", "失业率": "unemployment_rate"})
    unemp["district_en"] = unemp["district_en"].map(clean_district_name)

    return ph[
        [
            "year",
            "district_en",
            "public_housing_households",
            "all_households",
            "public_housing_share",
        ]
    ].merge(unemp[["year", "district_en", "unemployment_rate"]], on=["year", "district_en"], how="left")


def read_housing_units(path: Path) -> pd.DataFrame:
    raw = pd.read_excel(path, header=None)
    districts = [clean_district_name(x) for x in raw.iloc[4, 2:20]]
    rows = []
    current_year = None
    for _, row in raw.iloc[6:].iterrows():
        year = to_number(row.iloc[0])
        quarter = to_number(row.iloc[1])
        if not np.isnan(year):
            current_year = int(year)
        if current_year is None or np.isnan(quarter):
            continue
        for idx, district in enumerate(districts, start=2):
            rows.append(
                {
                    "year": current_year,
                    "quarter": int(quarter),
                    "district_en": district,
                    "housing_units": to_number(row.iloc[idx]),
                }
            )
    df = pd.DataFrame(rows).dropna(subset=["district_en", "housing_units"])
    df = df.sort_values(["year", "quarter"]).groupby(["year", "district_en"], as_index=False).tail(1)
    return df[["year", "district_en", "housing_units"]]


def read_lph_units(path: Path) -> pd.DataFrame:
    with path.open(encoding="utf-8") as f:
        records = json.load(f)["records"]
    df = pd.DataFrame(records)
    df["district_en"] = df["district_english_name"].str.title()
    fixes = {"Kwun Tong": "Kwun Tong", "Yau Tsim Mong": "Yau Tsim Mong"}
    df["district_en"] = df["district_en"].replace(fixes)
    out = (
        df.groupby("district_en")
        .agg(
            light_public_housing_units=("unit_number", "count"),
            light_public_housing_projects=("project_english_name", "nunique"),
            avg_lph_area_m2=("internal_floor_area", "mean"),
        )
        .reset_index()
    )
    return out


def read_regional_class_table(path: Path, sheet_name: str, value_name: str) -> pd.DataFrame:
    raw = pd.read_excel(path, sheet_name=sheet_name, header=None)
    rows = []
    for _, row in raw.iloc[11:].iterrows():
        year = to_number(row.iloc[2])
        if np.isnan(year):
            continue
        for unit_class, region_cols in REGION_COLS.items():
            for region, col_idx in region_cols.items():
                rows.append(
                    {
                        "year": int(year),
                        "region": region,
                        "unit_class": unit_class,
                        value_name: to_number(row.iloc[col_idx]),
                    }
                )
    return pd.DataFrame(rows).dropna(subset=[value_name])


def read_rental_index(path: Path) -> pd.DataFrame:
    raw = pd.read_excel(path, sheet_name="Annual  按年", header=None)
    rows = []
    class_cols = {
        "A": 5,
        "B": 8,
        "C": 11,
        "D": 14,
        "E": 17,
        "All Classes": 26,
    }
    for _, row in raw.iloc[11:].iterrows():
        year = to_number(row.iloc[2])
        if np.isnan(year):
            continue
        item = {"year": int(year)}
        for name, idx in class_cols.items():
            item[f"rental_index_{name.lower().replace(' ', '_')}"] = to_number(row.iloc[idx])
        rows.append(item)
    return pd.DataFrame(rows)


def build_regional_rent(rent_path: Path, price_path: Path, index_path: Path) -> pd.DataFrame:
    rent = read_regional_class_table(
        rent_path,
        sheet_name="Annual(from 99)  按年(自99年起)",
        value_name="rent_per_m2",
    )
    price = read_regional_class_table(
        price_path,
        sheet_name="Annual(from 99) 按年(自99年起)",
        value_name="price_per_m2",
    )
    rent["representative_area_m2"] = rent["unit_class"].map(CLASS_AREA_M2)
    rent["estimated_monthly_rent"] = rent["rent_per_m2"] * rent["representative_area_m2"]

    # Use Class B as the default proxy for a typical private flat.
    typical_rent = rent[rent["unit_class"].eq("B")][
        ["year", "region", "rent_per_m2", "estimated_monthly_rent"]
    ].copy()
    typical_rent = typical_rent.rename(
        columns={
            "rent_per_m2": "regional_rent_per_m2_class_b",
            "estimated_monthly_rent": "regional_monthly_rent_class_b",
        }
    )

    price_b = price[price["unit_class"].eq("B")][["year", "region", "price_per_m2"]].copy()
    out = typical_rent.merge(price_b, on=["year", "region"], how="left")
    out = out.merge(read_rental_index(index_path), on="year", how="left")
    out["price_per_m2_growth"] = out.sort_values("year").groupby("region")["price_per_m2"].pct_change()
    out["rent_per_m2_growth"] = (
        out.sort_values("year").groupby("region")["regional_rent_per_m2_class_b"].pct_change()
    )
    return out


def build_panel(data_root: Path, extra_root: Path, output_dir: Path) -> pd.DataFrame:
    seem_data = data_root / "seem3650 data"

    def first_existing(*paths: Path) -> Path:
        for path in paths:
            if path.exists():
                return path
        return paths[0]

    income = read_income(seem_data / "median_income.xlsx")
    pop = read_population_density(seem_data / "pop_density.xlsx")
    mtr = read_mtr(seem_data / "mtr_density.csv")
    ph = read_public_housing_and_unemployment(seem_data / "public_housing_share&unemployment_rate.xlsx")
    units = read_housing_units(first_existing(extra_root / "Table 920-04001_tc.xlsx", seem_data / "Table 920-04001_tc.xlsx"))
    lph = read_lph_units(seem_data / "简约公屋资料.json")
    regional_rent = build_regional_rent(
        first_existing(data_root / "私人住宅-各单位平均租金.xls", seem_data / "私人住宅-各单位平均租金.xls"),
        first_existing(extra_root / "his_data_2.xls", seem_data / "his_data_2.xls"),
        first_existing(extra_root / "his_data_3.xls", seem_data / "his_data_3.xls"),
    )

    panel = income.merge(pop, on=["year", "district_en"], how="left")
    panel = panel.merge(ph, on=["year", "district_en"], how="left")
    panel = panel.merge(units, on=["year", "district_en"], how="left")
    panel = panel.merge(mtr, on="district_en", how="left")
    panel = panel.merge(lph, on="district_en", how="left")
    panel["region"] = panel["district_en"].map(DISTRICT_REGION)
    panel = panel.merge(regional_rent, on=["year", "region"], how="left")

    for col in ["light_public_housing_units", "light_public_housing_projects", "avg_lph_area_m2"]:
        panel[col] = panel[col].fillna(0)

    panel["rent_to_income"] = panel["regional_monthly_rent_class_b"] / panel["median_income"]
    panel["housing_units_per_1000_people"] = panel["housing_units"] / (panel["population_000"] * 1000) * 1000
    panel["population_per_housing_unit"] = (panel["population_000"] * 1000) / panel["housing_units"]

    output_dir.mkdir(parents=True, exist_ok=True)
    panel.to_csv(output_dir / "clean_panel.csv", index=False)
    regional_rent.to_csv(output_dir / "regional_rent_features.csv", index=False)
    return panel


def make_preprocessor(features: list[str], data: pd.DataFrame) -> ColumnTransformer:
    categorical = [c for c in features if not pd.api.types.is_numeric_dtype(data[c])]
    numeric = [c for c in features if c not in categorical]
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                numeric,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            ),
        ]
    )


def validate_model_features(features: list[str]) -> None:
    leaking = sorted(set(features).intersection(TARGET_LEAKAGE_FEATURES))
    if leaking:
        raise ValueError(
            "MODEL_FEATURES includes target-construction or rent-indicator columns: "
            + ", ".join(leaking)
        )


def evaluate_models(model_data: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    features = MODEL_FEATURES
    validate_model_features(features)
    model_data = model_data.dropna(subset=["rent_to_income"]).copy()
    X = model_data[features]
    y = model_data["rent_to_income"]

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": RidgeCV(alphas=np.logspace(-3, 3, 25)),
        "Random Forest": RandomForestRegressor(n_estimators=400, min_samples_leaf=2, random_state=42),
    }

    rows = []
    predictions = model_data[["year", "district_en", "region", "rent_to_income"]].copy()
    for name, estimator in models.items():
        pipeline = Pipeline([("prep", make_preprocessor(features, model_data)), ("model", estimator)])
        if len(model_data) >= 10:
            cv = LeaveOneOut()
            pred = cross_val_predict(pipeline, X, y, cv=cv)
        else:
            pipeline.fit(X, y)
            pred = pipeline.predict(X)
        predictions[f"pred_{name}"] = pred
        rows.append(
            {
                "model": name,
                "n_obs": len(model_data),
                "mae": mean_absolute_error(y, pred),
                "rmse": mean_squared_error(y, pred) ** 0.5,
                "r2": r2_score(y, pred) if len(model_data) > 1 else np.nan,
            }
        )

    metrics = pd.DataFrame(rows).sort_values("mae")
    metrics.to_csv(output_dir / "model_metrics.csv", index=False)
    predictions.to_csv(output_dir / "model_predictions.csv", index=False)

    best_name = metrics.iloc[0]["model"]
    best_model = models[best_name]
    best_pipeline = Pipeline([("prep", make_preprocessor(features, model_data)), ("model", best_model)])
    best_pipeline.fit(X, y)

    if hasattr(best_pipeline.named_steps["model"], "feature_importances_"):
        names = best_pipeline.named_steps["prep"].get_feature_names_out()
        importances = best_pipeline.named_steps["model"].feature_importances_
        importance_df = pd.DataFrame({"feature": names, "importance": importances})
    else:
        names = best_pipeline.named_steps["prep"].get_feature_names_out()
        coef = np.ravel(best_pipeline.named_steps["model"].coef_)
        importance_df = pd.DataFrame({"feature": names, "importance": np.abs(coef)})
    importance_df = importance_df.sort_values("importance", ascending=False)
    importance_df.to_csv(output_dir / "feature_importance.csv", index=False)

    return metrics


def forecast_series(history: pd.DataFrame, years: list[int], value_col: str, group_cols: list[str]) -> pd.DataFrame:
    rows = []
    if group_cols:
        grouped = history.dropna(subset=[value_col]).groupby(group_cols, dropna=False)
    else:
        grouped = [((), history.dropna(subset=[value_col]))]
    for keys, group in grouped:
        if not isinstance(keys, tuple):
            keys = (keys,)
        clean = group[["year", value_col]].dropna().sort_values("year")
        x = clean["year"].to_numpy(dtype=float)
        y = clean[value_col].to_numpy(dtype=float)
        if len(clean) >= 2 and np.nanstd(y) > 0:
            slope, intercept = np.polyfit(x, y, 1)
            pred = [intercept + slope * year for year in years]
        else:
            pred = [y[-1] if len(y) else np.nan for _ in years]
        for year, value in zip(years, pred):
            row = {"year": year, value_col: max(value, 0) if pd.notna(value) else np.nan}
            row.update(dict(zip(group_cols, keys)))
            rows.append(row)
    return pd.DataFrame(rows)


def build_future_panel(panel: pd.DataFrame, years: list[int]) -> pd.DataFrame:
    districts = sorted(panel["district_en"].dropna().unique())
    future = pd.MultiIndex.from_product([years, districts], names=["year", "district_en"]).to_frame(index=False)
    future["region"] = future["district_en"].map(DISTRICT_REGION)

    static_cols = [
        "dist_to_cbd_km",
        "mtr_stations",
        "kmb_stops",
        "ctb_stops",
        "total_pt_stops",
        "has_mtr",
        "est_travel_time_min",
        "light_public_housing_units",
        "light_public_housing_projects",
        "avg_lph_area_m2",
    ]
    latest_static = panel.sort_values("year").groupby("district_en", as_index=False).tail(1)
    future = future.merge(latest_static[["district_en", *static_cols]], on="district_en", how="left")

    district_trend_cols = [
        "household_size",
        "median_income",
        "active_median_income",
        "land_area_km2",
        "population_000",
        "population_density",
        "public_housing_households",
        "all_households",
        "public_housing_share",
        "unemployment_rate",
        "housing_units",
    ]
    for col in district_trend_cols:
        trend = forecast_series(panel, years, col, ["district_en"])
        future = future.merge(trend, on=["year", "district_en"], how="left")

    region_trend_cols = [
        "regional_rent_per_m2_class_b",
        "regional_monthly_rent_class_b",
        "price_per_m2",
    ]
    for col in region_trend_cols:
        region_history = panel[["year", "region", col]].drop_duplicates()
        trend = forecast_series(region_history, years, col, ["region"])
        future = future.merge(trend, on=["year", "region"], how="left")

    index_cols = [
        "rental_index_a",
        "rental_index_b",
        "rental_index_c",
        "rental_index_d",
        "rental_index_e",
        "rental_index_all_classes",
    ]
    for col in index_cols:
        index_history = panel[["year", col]].drop_duplicates()
        trend = forecast_series(index_history, years, col, [])
        future = future.merge(trend, on="year", how="left")

    future["housing_units_per_1000_people"] = (
        future["housing_units"] / (future["population_000"] * 1000) * 1000
    )
    future["population_per_housing_unit"] = (future["population_000"] * 1000) / future["housing_units"]
    future["projected_rent_to_income_formula"] = (
        future["regional_monthly_rent_class_b"] / future["median_income"]
    )
    return future


def predict_future_pressure(panel: pd.DataFrame, output_dir: Path, forecast_years: list[int]) -> pd.DataFrame:
    history = panel.dropna(subset=["rent_to_income"]).copy()
    future = build_future_panel(panel, forecast_years)
    validate_model_features(MODEL_FEATURES)

    final_model = Pipeline(
        [
            ("prep", make_preprocessor(MODEL_FEATURES, history)),
            ("model", LinearRegression()),
        ]
    )
    final_model.fit(history[MODEL_FEATURES], history["rent_to_income"])
    future["predicted_rent_to_income"] = final_model.predict(future[MODEL_FEATURES])

    future.to_csv(output_dir / "future_forecast.csv", index=False)
    first_forecast_year = min(forecast_years)
    first_ranking = (
        future[future["year"].eq(first_forecast_year)]
        .sort_values("predicted_rent_to_income", ascending=False)
        [
            [
                "year",
                "district_en",
                "region",
                "predicted_rent_to_income",
                "projected_rent_to_income_formula",
                "median_income",
                "regional_monthly_rent_class_b",
            ]
        ]
    )
    first_ranking.to_csv(output_dir / f"future_pressure_ranking_{first_forecast_year}.csv", index=False)

    latest_forecast_year = max(forecast_years)
    ranking = (
        future[future["year"].eq(latest_forecast_year)]
        .sort_values("predicted_rent_to_income", ascending=False)
        [
            [
                "year",
                "district_en",
                "region",
                "predicted_rent_to_income",
                "projected_rent_to_income_formula",
                "median_income",
                "regional_monthly_rent_class_b",
            ]
        ]
    )
    ranking.to_csv(output_dir / f"future_pressure_ranking_{latest_forecast_year}.csv", index=False)
    return future


def make_charts(panel: pd.DataFrame, output_dir: Path) -> None:
    sns.set_theme(style="whitegrid")
    model_data = panel.dropna(subset=["rent_to_income"]).copy()
    latest_year = int(model_data["year"].max())
    latest = model_data[model_data["year"].eq(latest_year)].sort_values("rent_to_income", ascending=False)

    plt.figure(figsize=(11, 6))
    sns.barplot(data=latest, y="district_en", x="rent_to_income", hue="region", dodge=False)
    plt.title(f"Rent-to-income ratio by district, {latest_year}")
    plt.xlabel("Estimated monthly rent / median monthly household income")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(output_dir / "rent_to_income_ranking.png", dpi=200)
    plt.close()

    plt.figure(figsize=(9, 6))
    sns.scatterplot(
        data=model_data,
        x="median_income",
        y="rent_to_income",
        hue="region",
        size="population_density",
        sizes=(30, 250),
    )
    plt.title("Rent pressure vs. district household income")
    plt.xlabel("Median monthly household income, HKD")
    plt.ylabel("Rent-to-income ratio")
    plt.tight_layout()
    plt.savefig(output_dir / "income_vs_pressure.png", dpi=200)
    plt.close()

    corr_cols = [
        "rent_to_income",
        "median_income",
        "population_density",
        "public_housing_share",
        "housing_units_per_1000_people",
        "dist_to_cbd_km",
        "mtr_stations",
        "total_pt_stops",
        "price_per_m2",
        "rental_index_all_classes",
    ]
    corr = model_data[corr_cols].corr(numeric_only=True)
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, cmap="vlag", center=0, annot=True, fmt=".2f", square=True)
    plt.title("Correlation matrix")
    plt.tight_layout()
    plt.savefig(output_dir / "correlation_matrix.png", dpi=200)
    plt.close()

    latest[["year", "district_en", "region", "rent_to_income", "median_income", "regional_monthly_rent_class_b"]].to_csv(
        output_dir / "latest_pressure_ranking.csv",
        index=False,
    )


def make_future_charts(future: pd.DataFrame, output_dir: Path) -> None:
    forecast_year = int(future["year"].max())
    first_forecast_year = int(future["year"].min())
    first = future[future["year"].eq(first_forecast_year)].sort_values(
        "predicted_rent_to_income", ascending=False
    )
    latest = future[future["year"].eq(forecast_year)].sort_values(
        "predicted_rent_to_income", ascending=False
    )

    regional = (
        future.groupby(["year", "region"], as_index=False)["predicted_rent_to_income"]
        .mean()
        .rename(columns={"predicted_rent_to_income": "avg_predicted_rent_to_income"})
    )
    regional.to_csv(output_dir / "future_regional_pressure_by_year.csv", index=False)

    plt.figure(figsize=(10, 6))
    ax = sns.barplot(
        data=regional,
        x="year",
        y="avg_predicted_rent_to_income",
        hue="region",
        palette=["#4C78A8", "#F58518", "#54A24B"],
    )
    ax.set_title("Forecast Housing Pressure by Region", fontsize=15, pad=12)
    ax.set_xlabel("Year")
    ax.set_ylabel("Average predicted rent-to-income ratio")
    ax.set_ylim(0, regional["avg_predicted_rent_to_income"].max() * 1.18)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=9, padding=3)
    ax.legend(title="Region", frameon=True)
    plt.tight_layout()
    plt.savefig(output_dir / "future_regional_pressure_by_year.png", dpi=220)
    plt.close()

    plt.figure(figsize=(11, 6))
    ax = sns.barplot(
        data=first,
        y="district_en",
        x="predicted_rent_to_income",
        hue="region",
        dodge=False,
    )
    ax.set_title(f"Forecast Rent-to-Income Ratio by District, {first_forecast_year}", fontsize=15, pad=12)
    ax.set_xlabel("Forecast rent-to-income ratio")
    ax.set_ylabel("")
    ax.set_xlim(0, first["predicted_rent_to_income"].max() * 1.15)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=3)
    ax.legend(title="Region", frameon=True)
    plt.tight_layout()
    plt.savefig(output_dir / f"future_pressure_ranking_{first_forecast_year}.png", dpi=220)
    plt.close()

    plt.figure(figsize=(11, 6))
    ax = sns.barplot(data=latest, y="district_en", x="predicted_rent_to_income", hue="region", dodge=False)
    ax.set_title(f"Forecast Rent-to-Income Ratio by District, {forecast_year}", fontsize=15, pad=12)
    ax.set_xlabel("Forecast rent-to-income ratio")
    ax.set_ylabel("")
    ax.set_xlim(0, latest["predicted_rent_to_income"].max() * 1.15)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=3)
    plt.tight_layout()
    plt.savefig(output_dir / f"future_pressure_ranking_{forecast_year}.png", dpi=200)
    plt.close()

    top_names = latest.head(6)["district_en"].tolist()
    trend = future[future["district_en"].isin(top_names)].copy()

    plt.figure(figsize=(12, 7))
    ax = sns.barplot(
        data=trend,
        x="year",
        y="predicted_rent_to_income",
        hue="district_en",
    )
    ax.set_title("Forecast Housing Pressure for Top Districts", fontsize=15, pad=12)
    ax.set_xlabel("Year")
    ax.set_ylabel("Predicted rent-to-income ratio")
    ax.set_ylim(0, trend["predicted_rent_to_income"].max() * 1.16)
    ax.legend(title="District", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
    plt.tight_layout()
    plt.savefig(output_dir / "future_top_district_pressure_by_year.png", dpi=220)
    plt.close()

    plt.figure(figsize=(10, 6))
    sns.lineplot(data=trend, x="year", y="predicted_rent_to_income", hue="district_en", marker="o")
    plt.title("Future pressure forecast for top districts")
    plt.xlabel("Forecast year")
    plt.ylabel("Predicted rent-to-income ratio")
    plt.tight_layout()
    plt.savefig(output_dir / "future_pressure_trends_top_districts.png", dpi=200)
    plt.close()


def write_summary(panel: pd.DataFrame, metrics: pd.DataFrame, future: pd.DataFrame, output_dir: Path) -> None:
    model_data = panel.dropna(subset=["rent_to_income"])
    latest_year = int(model_data["year"].max())
    years = sorted(model_data["year"].dropna().astype(int).unique().tolist())
    top = (
        model_data[model_data["year"].eq(latest_year)]
        .sort_values("rent_to_income", ascending=False)
        .head(5)[["district_en", "region", "rent_to_income"]]
    )
    forecast_year = int(future["year"].max())
    first_forecast_year = int(future["year"].min())
    first_future_top = (
        future[future["year"].eq(first_forecast_year)]
        .sort_values("predicted_rent_to_income", ascending=False)
        .head(5)[["district_en", "region", "predicted_rent_to_income", "projected_rent_to_income_formula"]]
    )
    future_top = (
        future[future["year"].eq(forecast_year)]
        .sort_values("predicted_rent_to_income", ascending=False)
        .head(5)[["district_en", "region", "predicted_rent_to_income", "projected_rent_to_income_formula"]]
    )

    def markdown_table(df: pd.DataFrame) -> str:
        table = df.copy()
        for col in table.select_dtypes(include=[np.number]).columns:
            table[col] = table[col].map(lambda x: f"{x:.4f}" if pd.notna(x) else "")
        headers = list(table.columns)
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for _, row in table.iterrows():
            lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
        return "\n".join(lines)

    lines = [
        "# Housing Pressure Model Summary",
        "",
        f"- Usable modelling years: {years}",
        f"- Observations with target variable: {len(model_data)}",
        "- Target: regional Class B estimated monthly rent / district median monthly household income.",
        "- Rent proxy: Hong Kong Island / Kowloon / New Territories average private domestic rent.",
        "- Class B assumption: 40-69.9 m2 private flat, represented by 55 m2.",
        "",
        "## Model Metrics",
        markdown_table(metrics),
        "",
        f"## Latest Observed Pressure Districts in {latest_year}",
        markdown_table(top),
        "",
        f"## Forecast Top Pressure Districts in {first_forecast_year}",
        markdown_table(first_future_top),
        "",
        f"## Forecast Top Pressure Districts in {forecast_year}",
        markdown_table(future_top),
        "",
        "## Forecasting Method",
        "The model trains on observed 2022-2025 district-year data. Future explanatory variables",
        "for 2026-2028 are projected using simple linear trends by district or by region.",
        "The final Linear Regression model then predicts future rent-to-income pressure.",
        "Target-construction fields are excluded from the model features: district median income,",
        "regional Class B rent, regional rent per m2, and rental-index indicators.",
        "",
        "## Data Limitation",
        "District-level private rent is not directly observed. The code uses regional rent as a proxy,",
        "so within-region differences mainly come from population, housing supply,",
        "public housing share, and transport variables. Future projections are scenario-style forecasts,",
        "not official forecasts.",
    ]
    (output_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Hong Kong district housing pressure project")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--extra-root", type=Path, default=DEFAULT_EXTRA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs")
    parser.add_argument("--forecast-start", type=int, default=2026)
    parser.add_argument("--forecast-end", type=int, default=2028)
    args = parser.parse_args()

    panel = build_panel(args.data_root, args.extra_root, args.output_dir)
    metrics = evaluate_models(panel, args.output_dir)
    forecast_years = list(range(args.forecast_start, args.forecast_end + 1))
    future = predict_future_pressure(panel, args.output_dir, forecast_years)
    make_charts(panel, args.output_dir)
    make_future_charts(future, args.output_dir)
    write_summary(panel, metrics, future, args.output_dir)
    print(f"Done. Outputs written to: {args.output_dir}")


if __name__ == "__main__":
    main()
