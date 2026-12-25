# ieh-igdt-nws

This is the implementation for our paper: ["An IGDT approach for the multi-objective framework of integrated energy hub with renewable energy sources, hybrid energy storage systems, and biomass-to-hydrogen technology"](https://doi.org/10.1016/j.est.2024.111488), published in Journal of Energy Storage.


## System

<p align="center"><img src="docs/figures/system.jpg" width="650" alt="Integrated energy hub"></p>


## Proposed framework

<p align="center"><img src="docs/figures/framework.jpg" width="420" alt="Flowchart of the proposed IGDT-NWS"></p>


## Setup

```bash
pip install -e ".[notebook,test]"
```

Python 3.10 or later and [Gurobi](https://www.gurobi.com) are required. Some cases may need a full licence (free for academics).


## Structure

```
.
├── data/
│   └── input_template.csv
├── docs/
│   └── data_requirements.md
├── notebooks/
│   └── IGDT_NWS.ipynb
├── src/ieh/
│   ├── config.py
│   ├── data.py
│   ├── electrolyzer.py
│   ├── igdt.py
│   ├── model.py
│   ├── nws.py
│   └── plotting.py
└── tests/
```


## How to run

The input data are not distributed. Save your own hourly data as `data/input.csv`, following [docs/data_requirements.md](docs/data_requirements.md).

Run all case studies in [notebooks/IGDT_NWS.ipynb](notebooks/IGDT_NWS.ipynb), or call the methods directly:

```python
from ieh import ForecastData, IEHConfig, NormalizedWeightedSum, RiskAverse, RiskSeeker

config = IEHConfig.paper_tables()
data = ForecastData.from_csv("data/input.csv")
```

### Multi-objective optimization (NWS)

```python
nws = NormalizedWeightedSum(config, data)
print(nws.solve().objectives)
```

### Optimization under uncertainty (IGDT)

```python
averse = RiskAverse(config, data, nws=nws).solve(0.10)  # beta = 0.10
seeker = RiskSeeker(config, data, nws=nws).solve(0.10)  # rho = 0.10
print(averse.horizon, seeker.horizon)
```


## Citation

If you find the code useful in your research, please consider citing:

```
@article{Phu2024IGDT,
  title   = {An {IGDT} approach for the multi-objective framework of integrated energy hub with renewable energy sources, hybrid energy storage systems, and biomass-to-hydrogen technology},
  author  = {Phu, Pham Van and Huy, Truong Hoang Bao and Park, Seongkeun and Kim, Daehee},
  journal = {Journal of Energy Storage},
  volume  = {89},
  pages   = {111488},
  year    = {2024},
  doi     = {10.1016/j.est.2024.111488}
}
```
