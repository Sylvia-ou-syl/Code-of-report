# Housing Pressure Model Summary

- Usable modelling years: [2022, 2023, 2024, 2025]
- Observations with target variable: 72
- Target: regional Class B estimated monthly rent / district median monthly household income.
- Rent proxy: Hong Kong Island / Kowloon / New Territories average private domestic rent.
- Class B assumption: 40-69.9 m2 private flat, represented by 55 m2.

## Model Metrics
| model | n_obs | mae | rmse | r2 |
| --- | --- | --- | --- | --- |
| Ridge Regression | 72.0000 | 0.0153 | 0.0196 | 0.9744 |
| Linear Regression | 72.0000 | 0.0156 | 0.0201 | 0.9732 |
| Random Forest | 72.0000 | 0.0235 | 0.0298 | 0.9409 |

## Latest Observed Pressure Districts in 2025
| district_en | region | rent_to_income |
| --- | --- | --- |
| Kwun Tong | Kowloon | 0.8195 |
| Sham Shui Po | Kowloon | 0.8162 |
| Wong Tai Sin | Kowloon | 0.7971 |
| Eastern | Hong Kong Island | 0.6768 |
| Yau Tsim Mong | Kowloon | 0.6734 |

## Forecast Top Pressure Districts in 2026
| district_en | region | predicted_rent_to_income | projected_rent_to_income_formula |
| --- | --- | --- | --- |
| Kwun Tong | Kowloon | 0.8349 | 0.8287 |
| Wong Tai Sin | Kowloon | 0.8006 | 0.8208 |
| Sham Shui Po | Kowloon | 0.7916 | 0.8319 |
| Eastern | Hong Kong Island | 0.6989 | 0.6782 |
| Yau Tsim Mong | Kowloon | 0.6855 | 0.7097 |

## Forecast Top Pressure Districts in 2028
| district_en | region | predicted_rent_to_income | projected_rent_to_income_formula |
| --- | --- | --- | --- |
| Kwun Tong | Kowloon | 0.8549 | 0.8448 |
| Wong Tai Sin | Kowloon | 0.8252 | 0.8651 |
| Sham Shui Po | Kowloon | 0.7999 | 0.8578 |
| Eastern | Hong Kong Island | 0.7221 | 0.6936 |
| Yau Tsim Mong | Kowloon | 0.7055 | 0.7604 |

## Forecasting Method
The model trains on observed 2022-2025 district-year data. Future explanatory variables
for 2026-2028 are projected using simple linear trends by district or by region.
The final Linear Regression model then predicts future rent-to-income pressure.
Target-construction fields are excluded from the model features: district median income,
regional Class B rent, regional rent per m2, and rental-index indicators.

## Data Limitation
District-level private rent is not directly observed. The code uses regional rent as a proxy,
so within-region differences mainly come from population, housing supply,
public housing share, and transport variables. Future projections are scenario-style forecasts,
not official forecasts.