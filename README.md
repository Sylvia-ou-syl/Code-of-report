# Hong Kong Housing Pressure Prediction

This project builds an interpretable district-level model for Hong Kong housing pressure.

The target variable is:

```text
rent_to_income = regional Class B estimated monthly rent / district median monthly household income
```

Because district-level private residential rent is not directly available, the code uses the
district's broad region rent proxy: Hong Kong Island, Kowloon, or New Territories.

The model feature set excludes the variables used to construct the target, including district
`median_income`, regional Class B rent, regional rent per square metre, and rental-index fields.

## Setup in VSCode

Open this folder in VSCode:

```bash
cd /Users/aldrineluo/Documents/Pycharm/SEEM3650
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install packages:

```bash
python -m pip install -r requirements.txt
```

In VSCode, press `Cmd+Shift+P`, choose `Python: Select Interpreter`, and select:

```text
/Users/aldrineluo/Documents/Pycharm/SEEM3650/.venv/bin/python
```

## Run

```bash
python src/housing_pressure_project.py
```

The script expects the data files at their current locations on your Desktop. If the files move,
run with custom paths:

```bash
python src/housing_pressure_project.py \
  --data-root /Users/aldrineluo/Desktop/seem3650 \
  --extra-root /Users/aldrineluo/Desktop
```

By default, the script also forecasts district housing pressure for 2026-2028. You can change
the forecast horizon:

```bash
python src/housing_pressure_project.py --forecast-start 2026 --forecast-end 2030
```

## Outputs

Generated files are written to `outputs/`:

- `clean_panel.csv`: merged modelling dataset
- `regional_rent_features.csv`: regional rent and housing-market features
- `model_metrics.csv`: MAE, RMSE, and R2
- `model_predictions.csv`: observed and predicted rent-to-income values
- `feature_importance.csv`: model feature importance or coefficient magnitude
- `latest_pressure_ranking.csv`: latest-year district ranking
- `future_forecast.csv`: projected future input variables and predicted rent-to-income ratios
- `future_pressure_ranking_2028.csv`: default future pressure ranking for 2028
- `rent_to_income_ranking.png`: bar chart
- `future_pressure_ranking_2028.png`: future pressure ranking chart
- `future_pressure_trends_top_districts.png`: forecast trend chart for top pressure districts
- `income_vs_pressure.png`: scatter plot
- `correlation_matrix.png`: correlation heatmap
- `summary.md`: short project summary
