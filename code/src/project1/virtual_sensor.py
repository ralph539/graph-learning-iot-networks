from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from src.project1.data_utils import ProjectData


@dataclass(frozen=True)
class TimeSplit:
    graph_data: pd.DataFrame
    train_data: pd.DataFrame
    test_data: pd.DataFrame


@dataclass(frozen=True)
class ScenarioDefinition:
    name: str
    family: str
    description: str
    weight_matrix_path: Path | None = None


def chronological_split(
    measurements: pd.DataFrame,
    station_names: list[str],
    graph_fraction: float = 0.6,
    train_fraction: float = 0.2,
) -> TimeSplit:
    if graph_fraction <= 0 or train_fraction <= 0 or graph_fraction + train_fraction >= 1:
        raise ValueError("graph_fraction and train_fraction must be positive and leave a non-empty test split.")

    num_rows = len(measurements)
    graph_end = int(np.floor(num_rows * graph_fraction))
    train_end = int(np.floor(num_rows * (graph_fraction + train_fraction)))

    ordered = measurements[["timestamp", *station_names]].copy().reset_index(drop=True)
    graph_data = ordered.iloc[:graph_end].reset_index(drop=True)
    train_data = ordered.iloc[graph_end:train_end].reset_index(drop=True)
    test_data = ordered.iloc[train_end:].reset_index(drop=True)

    return TimeSplit(graph_data=graph_data, train_data=train_data, test_data=test_data)


def get_default_scenarios(base_dir: str | Path) -> list[ScenarioDefinition]:
    base_dir = Path(base_dir)
    return [
        ScenarioDefinition("distance_sparse", "distance", "Distance graph - sparse", base_dir / "outputs/step2/distance_weights_sparse.csv"),
        ScenarioDefinition("distance_medium", "distance", "Distance graph - medium", base_dir / "outputs/step2/distance_weights_medium.csv"),
        ScenarioDefinition("distance_dense", "distance", "Distance graph - dense", base_dir / "outputs/step2/distance_weights_dense.csv"),
        ScenarioDefinition("glasso_sparse", "glasso", "GLASSO graph - sparse", base_dir / "outputs/step3/glasso_weights_sparse.csv"),
        ScenarioDefinition("glasso_medium", "glasso", "GLASSO graph - medium", base_dir / "outputs/step3/glasso_weights_medium.csv"),
        ScenarioDefinition("glasso_dense", "glasso", "GLASSO graph - dense", base_dir / "outputs/step3/glasso_weights_dense.csv"),
        ScenarioDefinition("laplacian_sparse", "laplacian", "Laplacian graph - sparse", base_dir / "outputs/step4/laplacian_weights_sparse.csv"),
        ScenarioDefinition("laplacian_medium", "laplacian", "Laplacian graph - medium", base_dir / "outputs/step4/laplacian_weights_medium.csv"),
        ScenarioDefinition("laplacian_dense", "laplacian", "Laplacian graph - dense", base_dir / "outputs/step4/laplacian_weights_dense.csv"),
        ScenarioDefinition("full_mesh", "baseline", "Full mesh baseline", None),
    ]


def load_weight_matrix(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, index_col=0)


def get_neighbors(scenario: ScenarioDefinition, target_station: str, station_names: list[str]) -> list[str]:
    if scenario.family == "baseline":
        return [station for station in station_names if station != target_station]

    if scenario.weight_matrix_path is None:
        raise ValueError(f"Scenario {scenario.name} is missing a weight matrix path.")

    weight_matrix = load_weight_matrix(scenario.weight_matrix_path)
    return [
        station
        for station, weight in weight_matrix.loc[target_station].items()
        if station != target_station and float(weight) > 0
    ]


def build_model(model_name: str):
    if model_name == "svr":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", SVR(kernel="rbf", C=10.0, epsilon=0.1, gamma="scale")),
            ]
        )

    if model_name == "gp":
        kernel = (
            ConstantKernel(1.0, (1e-3, 1e3))
            * RBF(length_scale=1.0, length_scale_bounds=(1e-6, 1e3))
            + WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-6, 1e1))
        )
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    GaussianProcessRegressor(
                        kernel=kernel,
                        normalize_y=True,
                        n_restarts_optimizer=0,
                        random_state=42,
                    ),
                ),
            ]
        )

    raise ValueError(f"Unsupported model: {model_name}")


def run_single_experiment(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
    target_station: str,
    neighbor_stations: list[str],
    model_name: str,
) -> dict[str, object]:
    if len(neighbor_stations) == 0:
        return {
            "status": "skipped_no_neighbors",
            "neighbor_count": 0,
            "rmse": np.nan,
            "r2": np.nan,
            "predictions": None,
        }

    x_train = train_data[neighbor_stations]
    y_train = train_data[target_station]
    x_test = test_data[neighbor_stations]
    y_test = test_data[target_station]

    model = build_model(model_name)
    model.fit(x_train, y_train)
    y_pred = np.asarray(model.predict(x_test), dtype=float)

    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = float(r2_score(y_test, y_pred))

    predictions = pd.DataFrame(
        {
            "timestamp": test_data["timestamp"],
            "y_true": y_test.to_numpy(),
            "y_pred": y_pred,
        }
    )

    return {
        "status": "ok",
        "neighbor_count": len(neighbor_stations),
        "rmse": rmse,
        "r2": r2,
        "predictions": predictions,
    }


def plot_metric_bars(
    metrics_df: pd.DataFrame,
    target_station: str,
    model_name: str,
    metric: str,
    output_path: str | Path,
) -> None:
    subset = metrics_df[
        (metrics_df["target_station"] == target_station)
        & (metrics_df["model_name"] == model_name)
        & (metrics_df["status"] == "ok")
    ].copy()
    if subset.empty:
        return

    subset = subset.sort_values(metric, ascending=(metric == "rmse"))
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(subset["scenario_name"], subset[metric], color="#1f77b4")
    ax.set_title(f"{metric.upper()} by scenario - {target_station} - {model_name.upper()}")
    ax.set_xlabel("Scenario")
    ax.set_ylabel(metric.upper())
    ax.tick_params(axis="x", rotation=45)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_predictions(
    predictions_df: pd.DataFrame,
    target_station: str,
    model_name: str,
    scenario_name: str,
    output_path: str | Path,
) -> None:
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(predictions_df["timestamp"], predictions_df["y_true"], label="True", linewidth=2)
    ax.plot(predictions_df["timestamp"], predictions_df["y_pred"], label="Predicted", linewidth=1.8)
    ax.set_title(f"Virtual sensor - {target_station} - {model_name.upper()} - {scenario_name}")
    ax.set_xlabel("Time")
    ax.set_ylabel("O3")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def choose_best_scenarios(metrics_df: pd.DataFrame) -> pd.DataFrame:
    valid = metrics_df[metrics_df["status"] == "ok"].copy()
    if valid.empty:
        return valid
    return (
        valid.sort_values(["target_station", "model_name", "rmse", "r2"], ascending=[True, True, True, False])
        .groupby(["target_station", "model_name"], as_index=False)
        .head(1)
        .reset_index(drop=True)
    )


def build_virtual_sensor_outputs(
    project_data: ProjectData,
    base_dir: str | Path,
    output_dir: str | Path,
    target_stations: list[str],
    model_names: list[str],
    graph_fraction: float = 0.6,
    train_fraction: float = 0.2,
) -> dict[str, object]:
    base_dir = Path(base_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    split = chronological_split(
        project_data.measurements,
        station_names=project_data.station_names,
        graph_fraction=graph_fraction,
        train_fraction=train_fraction,
    )
    scenarios = get_default_scenarios(base_dir)

    records: list[dict[str, object]] = []
    predictions_dir = output_dir / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)

    for target_station in target_stations:
        if target_station not in project_data.station_names:
            raise ValueError(f"Unknown target station: {target_station}")

        for scenario in scenarios:
            neighbors = get_neighbors(scenario, target_station, project_data.station_names)
            for model_name in model_names:
                result = run_single_experiment(
                    train_data=split.train_data,
                    test_data=split.test_data,
                    target_station=target_station,
                    neighbor_stations=neighbors,
                    model_name=model_name,
                )

                record = {
                    "target_station": target_station,
                    "scenario_name": scenario.name,
                    "scenario_family": scenario.family,
                    "model_name": model_name,
                    "neighbor_count": result["neighbor_count"],
                    "status": result["status"],
                    "rmse": result["rmse"],
                    "r2": result["r2"],
                    "neighbors": json.dumps(neighbors),
                }
                records.append(record)

                predictions = result["predictions"]
                if isinstance(predictions, pd.DataFrame):
                    predictions_path = predictions_dir / f"pred_{target_station}_{scenario.name}_{model_name}.csv"
                    predictions.to_csv(predictions_path, index=False)

    metrics_df = pd.DataFrame.from_records(records)
    metrics_df.to_csv(output_dir / "virtual_sensor_metrics.csv", index=False)

    best_df = choose_best_scenarios(metrics_df)
    best_df.to_csv(output_dir / "virtual_sensor_best_models.csv", index=False)

    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    for target_station in target_stations:
        for model_name in model_names:
            plot_metric_bars(metrics_df, target_station, model_name, "rmse", plots_dir / f"rmse_{target_station}_{model_name}.png")
            plot_metric_bars(metrics_df, target_station, model_name, "r2", plots_dir / f"r2_{target_station}_{model_name}.png")

    for _, row in best_df.iterrows():
        predictions_path = predictions_dir / f"pred_{row['target_station']}_{row['scenario_name']}_{row['model_name']}.csv"
        if predictions_path.exists():
            predictions_df = pd.read_csv(predictions_path, parse_dates=["timestamp"])
            plot_predictions(
                predictions_df,
                target_station=str(row["target_station"]),
                model_name=str(row["model_name"]),
                scenario_name=str(row["scenario_name"]),
                output_path=plots_dir / f"pred_{row['target_station']}_{row['model_name']}_{row['scenario_name']}.png",
            )

    summary = {
        "target_stations": target_stations,
        "model_names": model_names,
        "graph_fraction": graph_fraction,
        "train_fraction": train_fraction,
        "test_fraction": 1.0 - graph_fraction - train_fraction,
        "graph_samples": int(len(split.graph_data)),
        "train_samples": int(len(split.train_data)),
        "test_samples": int(len(split.test_data)),
        "best_results": best_df[["target_station", "model_name", "scenario_name", "neighbor_count", "rmse", "r2"]].to_dict(orient="records"),
    }
    (output_dir / "virtual_sensor_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
