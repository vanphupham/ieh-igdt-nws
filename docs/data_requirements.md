# Input data requirements

The time series used in the paper are not included. Its Section 4.1 gives the sources.

Provide one CSV file with a header, comma separators and a decimal point. Extra columns are ignored.

| Column | Unit | Description | Rules |
|---|---|---|---|
| `load_kw` | kW | Electricity demand | >= 0 |
| `price_usd_per_kwh` | $/kWh | Electricity price, for buying and selling | >= 0 |
| `h2_demand_kg` | kg per interval | Hydrogen demand | >= 0, at most `HSSConfig.rate_max * dt` |
| `pv_kw` | kW | PV output, after Eq. (8) | >= 0 |
| `wt_kw` | kW | Wind turbine output, after Eq. (9) | >= 0 |

- One row per interval, in chronological order, without gaps. The paper uses 24 rows of one hour (0:00 to 23:00).
- For another interval length, set `IEHConfig.dt` in hours. Powers stay in kW; hydrogen demand is per interval.
- PV and wind are power outputs. Convert irradiance and wind speed beforehand.
- BESS and HSS start and end at their maximum state of energy, Eqs. (15) and (20). They are therefore idle in net terms in the first interval, where hydrogen demand has to be met by production.

`ForecastData.from_csv` checks the columns, missing values and signs. If the model is infeasible, check first whether the hydrogen demand exceeds what the electrolyzer can produce.
