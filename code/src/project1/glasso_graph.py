from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.covariance import GraphicalLasso
from sklearn.preprocessing import StandardScaler

from src.project1.data_utils import ProjectData
from src.project1.distance_graph import (
    compute_edge_density,
    count_undirected_edges,
    plot_graph_on_map,
    plot_weight_heatmap,
    save_weight_matrix,
)


@dataclass(frozen=True)
class GlassoConfig:
    lambda_value: float
    edge_tolerance: float = 1e-6


@dataclass(frozen=True)
class GlassoResult:
    config: GlassoConfig
    covariance_matrix: pd.DataFrame
    precision_matrix: pd.DataFrame
    weight_matrix: pd.DataFrame
    edge_count: int
    edge_density: float
    mean_edge_weight: float


def get_graph_learning_samples(project_data: ProjectData, train_fraction: float = 0.6) -> pd.DataFrame:
    if not 0 < train_fraction <= 1:
        raise ValueError("train_fraction must be in the interval (0, 1].")

    measurements = project_data.measurements[["timestamp", *project_data.station_names]].copy()
    num_rows = len(measurements)
    num_train = max(2, int(np.floor(num_rows * train_fraction)))
    return measurements.iloc[:num_train].reset_index(drop=True)


def standardize_measurements(measurements: pd.DataFrame) -> tuple[np.ndarray, StandardScaler]:
    scaler = StandardScaler()
    standardized = scaler.fit_transform(measurements.to_numpy())
    return standardized, scaler


def precision_to_weight_matrix(
    precision_matrix: pd.DataFrame,
    edge_tolerance: float = 1e-6,
) -> pd.DataFrame:
    weights = np.abs(precision_matrix.to_numpy(copy=True))
    np.fill_diagonal(weights, 0.0)
    weights[weights <= edge_tolerance] = 0.0
    return pd.DataFrame(weights, index=precision_matrix.index, columns=precision_matrix.columns)


def fit_glasso_graph(
    samples: pd.DataFrame,
    lambda_value: float,
    edge_tolerance: float = 1e-6,
    max_iter: int = 2000,
) -> GlassoResult:
    if lambda_value <= 0:
        raise ValueError("lambda_value must be positive.")

    standardized_samples, _ = standardize_measurements(samples)
    model = GraphicalLasso(alpha=lambda_value, max_iter=max_iter, tol=1e-3)
    model.fit(standardized_samples)

    station_names = samples.columns.tolist()
    covariance_matrix = pd.DataFrame(model.covariance_, index=station_names, columns=station_names)
    precision_matrix = pd.DataFrame(model.precision_, index=station_names, columns=station_names)
    weight_matrix = precision_to_weight_matrix(precision_matrix, edge_tolerance=edge_tolerance)

    edge_count = count_undirected_edges(weight_matrix, tolerance=edge_tolerance)
    upper_triangle = np.triu(weight_matrix.to_numpy(), k=1)
    active_weights = upper_triangle[upper_triangle > edge_tolerance]
    mean_edge_weight = float(active_weights.mean()) if active_weights.size else 0.0

    return GlassoResult(
        config=GlassoConfig(lambda_value=lambda_value, edge_tolerance=edge_tolerance),
        covariance_matrix=covariance_matrix,
        precision_matrix=precision_matrix,
        weight_matrix=weight_matrix,
        edge_count=edge_count,
        edge_density=compute_edge_density(edge_count, len(weight_matrix)),
        mean_edge_weight=mean_edge_weight,
    )


def sweep_glasso_parameters(
    samples: pd.DataFrame,
    lambda_values: Iterable[float],
    edge_tolerance: float = 1e-6,
) -> pd.DataFrame:
    records: list[dict[str, float]] = []

    for lambda_value in lambda_values:
        result = fit_glasso_graph(
            samples,
            lambda_value=float(lambda_value),
            edge_tolerance=edge_tolerance,
        )
        records.append(
            {
                "lambda_value": result.config.lambda_value,
                "edge_count": result.edge_count,
                "edge_density": result.edge_density,
                "mean_edge_weight": result.mean_edge_weight,
            }
        )

    return pd.DataFrame.from_records(records)


def pick_representative_glasso_configs(sweep_df: pd.DataFrame) -> dict[str, GlassoConfig]:
    if sweep_df.empty:
        raise ValueError("sweep_df cannot be empty.")

    ordered = sweep_df.sort_values(["edge_count", "lambda_value"], ascending=[True, False]).reset_index(drop=True)
    last_index = len(ordered) - 1
    positions = {
        "sparse": 0,
        "medium": last_index // 2,
        "dense": last_index,
    }

    selected: dict[str, GlassoConfig] = {}
    for label, index in positions.items():
        row = ordered.iloc[index]
        selected[label] = GlassoConfig(lambda_value=float(row["lambda_value"]))

    return selected


def plot_glasso_edge_count_sweep(sweep_df: pd.DataFrame, output_path: str | Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 6))
    ordered = sweep_df.sort_values("lambda_value")
    ax.semilogx(ordered["lambda_value"], ordered["edge_count"], marker="o", linewidth=2)
    ax.set_title("GLASSO sparsity sweep")
    ax.set_xlabel("Lambda")
    ax.set_ylabel("Number of undirected edges")
    ax.grid(True, alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def build_glasso_outputs(
    project_data: ProjectData,
    lambda_values: Iterable[float],
    output_dir: str | Path,
    train_fraction: float = 0.6,
    edge_tolerance: float = 1e-6,
) -> dict[str, object]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    graph_learning_data = get_graph_learning_samples(project_data, train_fraction=train_fraction)
    graph_learning_samples = graph_learning_data[project_data.station_names]

    sweep_df = sweep_glasso_parameters(
        graph_learning_samples,
        lambda_values=lambda_values,
        edge_tolerance=edge_tolerance,
    )
    sweep_df.to_csv(output_dir / "glasso_sweep_summary.csv", index=False)
    plot_glasso_edge_count_sweep(sweep_df, output_dir / "glasso_edge_count_sweep.png")

    selected_configs = pick_representative_glasso_configs(sweep_df)
    scenario_summary: dict[str, dict[str, float | int]] = {}

    for scenario_name, config in selected_configs.items():
        result = fit_glasso_graph(
            graph_learning_samples,
            lambda_value=config.lambda_value,
            edge_tolerance=edge_tolerance,
        )

        save_weight_matrix(result.weight_matrix, output_dir / f"glasso_weights_{scenario_name}.csv")
        result.precision_matrix.to_csv(output_dir / f"glasso_precision_{scenario_name}.csv", float_format="%.6f")
        plot_weight_heatmap(
            result.weight_matrix,
            title=f"GLASSO weights - {scenario_name} (lambda={config.lambda_value:.4f})",
            output_path=output_dir / f"glasso_weights_{scenario_name}_heatmap.png",
        )
        plot_graph_on_map(
            project_data.locations,
            result.weight_matrix,
            title=f"GLASSO graph - {scenario_name} (lambda={config.lambda_value:.4f})",
            output_path=output_dir / f"glasso_graph_{scenario_name}.png",
        )

        scenario_summary[scenario_name] = {
            "lambda_value": config.lambda_value,
            "edge_count": result.edge_count,
            "edge_density": result.edge_density,
            "mean_edge_weight": result.mean_edge_weight,
        }

    return {
        "train_fraction": train_fraction,
        "graph_learning_samples": int(len(graph_learning_data)),
        "graph_learning_start": graph_learning_data["timestamp"].min().isoformat(),
        "graph_learning_end": graph_learning_data["timestamp"].max().isoformat(),
        "lambda_values": [float(value) for value in lambda_values],
        "edge_tolerance": edge_tolerance,
        "scenario_summary": scenario_summary,
    }
