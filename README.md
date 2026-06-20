# Graph Learning for IoT Sensor Networks

Data-driven techniques for building a graph over an IoT air-quality sensor network,
and using that graph for virtual sensing. Built from 12 ozone monitoring stations:
the data is used to learn a graph between stations, and the graph is then used to
predict (impute) a missing station's readings from its neighbours.

## Pipeline

The project runs in six steps, each with its own entry script:

| Step | Script | What it does |
|---|---|---|
| 1 | `run_step1_data_prep.py` | load and clean the station data matrix |
| 2 | `run_step2_distance_graph.py` | build a graph from geographic distance |
| 3 | `run_step3_glasso_graph.py` | build a graph with graphical lasso (sparse precision) |
| 4 | `run_step4_laplacian_graph.py` | build a graph by Laplacian / smoothness learning |
| 5 | `run_step5_virtual_sensor.py` | virtual sensor (GP and SVR) over each graph |
| 6 | `run_step6_results_summary.py` | aggregate metrics and comparison plots |

Three graph constructions (distance, graphical lasso, Laplacian) are compared at
sparse / medium / dense connectivity, and evaluated as virtual sensors with
Gaussian Process and Support Vector Regression models (R2 and RMSE).

## Repository layout

```
code/      source (src/project1) and the six run_step scripts
figures/   result plots: graphs, weight heatmaps, prediction and metric figures
report/    final report (PDF)
```

`code/` ships the input data (`data_matrix_12-stations.csv`, `Node-Location.csv`)
so the pipeline runs out of the box.

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install numpy pandas scipy scikit-learn matplotlib networkx

cd code
python run_step1_data_prep.py
python run_step2_distance_graph.py
python run_step3_glasso_graph.py
python run_step4_laplacian_graph.py
python run_step5_virtual_sensor.py
python run_step6_results_summary.py
```

Homework 1, Combinatorial Optimization / TOML, Master in Innovation and Research in Informatics, FIB UPC.
