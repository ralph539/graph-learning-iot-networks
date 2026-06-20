from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cvxpy as cp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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
class LaplacianConfig:
    alpha: float
    beta: float
    edge_tolerance: float = 1e-5


@dataclass(frozen=True)
class LaplacianResult:
    config: LaplacianConfig
    laplacian_matrix: pd.DataFrame
    weight_matrix: pd.DataFrame
    filtered_measurements: pd.DataFrame
    edge_count: int
    edge_density: float
    mean_edge_weight: float
    objective_value: float
    solver_name: str


def get_graph_learning_samples(project_data: ProjectData, train_fraction: float = 0.6) -> pd.DataFrame:
    if not 0 < train_fraction <= 1:
        raise ValueError("train_fraction must be in the interval (0, 1].")

    measurements = project_data.measurements[["timestamp", *project_data.station_names]].copy()
    num_rows = len(measurements)
    num_train = max(2, int(np.floor(num_rows * train_fraction)))
    return measurements.iloc[:num_train].reset_index(drop=True)


def standardize_measurements(measurements: pd.DataFrame) -> tuple[pd.DataFrame, StandardScaler]:
    scaler = StandardScaler()
    standardized = scaler.fit_transform(measurements.to_numpy())
    standardized_df = pd.DataFrame(standardized, columns=measurements.columns, index=measurements.index)
    return standardized_df, scaler


def compute_pairwise_signal_distances(samples: pd.DataFrame) -> pd.DataFrame:
    sample_matrix = samples.to_numpy()
    differences = sample_matrix[:, :, None] - sample_matrix[:, None, :]
    mean_squared_differences = np.mean(differences**2, axis=0)
    np.fill_diagonal(mean_squared_differences, 0.0)
    return pd.DataFrame(
        mean_squared_differences,
        index=samples.columns,
        columns=samples.columns,
    )


def solve_laplacian_weights(
    samples: pd.DataFrame,
    alpha: float,
    beta: float,
) -> tuple[np.ndarray, np.ndarray, float, str]:
    if alpha <= 0 or beta <= 0:
        raise ValueError("alpha and beta must be positive.")

    station_names = samples.columns.tolist()
    num_nodes = len(station_names)
    signal_distance_matrix = compute_pairwise_signal_distances(samples).to_numpy()

    weights = cp.Variable((num_nodes, num_nodes), symmetric=True)
    laplacian = cp.diag(cp.sum(weights, axis=1)) - weights

    smoothness_term = 0.5 * cp.sum(cp.multiply(signal_distance_matrix, weights))
    regularization_term = cp.sum_squares(laplacian)
    objective = cp.Minimize(alpha * smoothness_term + beta * regularization_term)

    constraints = [
        weights >= 0,
        cp.diag(weights) == 0,
        cp.sum(weights) == num_nodes,
    ]

    problem = cp.Problem(objective, constraints)

    tried_solvers: list[tuple[str, dict[str, float | int]]] = [
        ("OSQP", {"max_iter": 200000}),
        ("SCS", {"max_iters": 20000, "eps": 1e-5}),
    ]

    last_error: Exception | None = None
    for solver_name, solver_kwargs in tried_solvers:
        try:
            problem.solve(solver=solver_name, verbose=False, **solver_kwargs)
            if weights.value is None:
                raise ValueError(f"Solver {solver_name} returned no Laplacian solution.")
            weight_array = np.asarray(weights.value)
            weight_array = np.maximum(weight_array, 0.0)
            np.fill_diagonal(weight_array, 0.0)
            laplacian_array = np.diag(weight_array.sum(axis=1)) - weight_array
            return weight_array, laplacian_array, float(problem.value), solver_name
        except Exception as exc:  # pragma: no cover - fallback path
            last_error = exc

    raise RuntimeError("All Laplacian solvers failed.") from last_error


def postprocess_weight_matrix(
    weight_matrix: pd.DataFrame,
    edge_tolerance: float = 1e-5,
    relative_tolerance: float = 1e-3,
) -> pd.DataFrame:
    weights = weight_matrix.to_numpy(copy=True)
    np.fill_diagonal(weights, 0.0)
    maximum_weight = float(np.max(weights)) if weights.size else 0.0
    effective_tolerance = max(edge_tolerance, relative_tolerance * maximum_weight)
    weights[weights < effective_tolerance] = 0.0
    return pd.DataFrame(weights, index=weight_matrix.index, columns=weight_matrix.columns)


def filter_measurements_with_laplacian(
    standardized_samples: pd.DataFrame,
    laplacian_matrix: pd.DataFrame,
    alpha: float,
) -> pd.DataFrame:
    num_nodes = len(laplacian_matrix)
    smoothing_operator = np.linalg.inv(np.eye(num_nodes) + alpha * laplacian_matrix.to_numpy())
    filtered = (smoothing_operator @ standardized_samples.to_numpy().T).T
    return pd.DataFrame(filtered, columns=standardized_samples.columns, index=standardized_samples.index)


def fit_laplacian_graph(
    samples: pd.DataFrame,
    alpha: float,
    beta: float,
    edge_tolerance: float = 1e-5,
) -> LaplacianResult:
    standardized_samples, _ = standardize_measurements(samples)
    weight_array, laplacian_array, objective_value, solver_name = solve_laplacian_weights(
        standardized_samples,
        alpha=alpha,
        beta=beta,
    )

    station_names = standardized_samples.columns.tolist()
    raw_weight_matrix = pd.DataFrame(weight_array, index=station_names, columns=station_names)
    laplacian_matrix = pd.DataFrame(laplacian_array, index=station_names, columns=station_names)
    weight_matrix = postprocess_weight_matrix(raw_weight_matrix, edge_tolerance=edge_tolerance)
    filtered_measurements = filter_measurements_with_laplacian(standardized_samples, laplacian_matrix, alpha=alpha)

    edge_count = count_undirected_edges(weight_matrix, tolerance=edge_tolerance)
    upper_triangle = np.triu(weight_matrix.to_numpy(), k=1)
    active_weights = upper_triangle[upper_triangle > edge_tolerance]
    mean_edge_weight = float(active_weights.mean()) if active_weights.size else 0.0

    return LaplacianResult(
        config=LaplacianConfig(alpha=alpha, beta=beta, edge_tolerance=edge_tolerance),
        laplacian_matrix=laplacian_matrix,
        weight_matrix=weight_matrix,
        filtered_measurements=filtered_measurements,
        edge_count=edge_count,
        edge_density=compute_edge_density(edge_count, len(weight_matrix)),
        mean_edge_weight=mean_edge_weight,
        objective_value=objective_value,
        solver_name=solver_name,
    )


def sweep_laplacian_parameters(
    samples: pd.DataFrame,
    alpha_values: Iterable[float],
    beta_values: Iterable[float],
    edge_tolerance: float = 1e-5,
) -> pd.DataFrame:
    records: list[dict[str, float | int | str]] = []

    for alpha in alpha_values:
        for beta in beta_values:
            result = fit_laplacian_graph(
                samples,
                alpha=float(alpha),
                beta=float(beta),
                edge_tolerance=edge_tolerance,
            )
            records.append(
                {
                    "alpha": result.config.alpha,
                    "beta": result.config.beta,
                    "beta_over_alpha": result.config.beta / result.config.alpha,
                    "edge_count": result.edge_count,
                    "edge_density": result.edge_density,
                    "mean_edge_weight": result.mean_edge_weight,
                    "objective_value": result.objective_value,
                    "solver_name": result.solver_name,
                }
            )

    return pd.DataFrame.from_records(records)


def pick_representative_laplacian_configs(sweep_df: pd.DataFrame) -> dict[str, LaplacianConfig]:
    if sweep_df.empty:
        raise ValueError("sweep_df cannot be empty.")

    ordered = sweep_df.sort_values(
        ["edge_count", "beta_over_alpha", "alpha", "beta"],
        ascending=[True, True, True, True],
    ).reset_index(drop=True)
    last_index = len(ordered) - 1
    positions = {
        "sparse": 0,
        "medium": last_index // 2,
        "dense": last_index,
    }

    selected: dict[str, LaplacianConfig] = {}
    for label, index in positions.items():
        row = ordered.iloc[index]
        selected[label] = LaplacianConfig(
            alpha=float(row["alpha"]),
            beta=float(row["beta"]),
        )

    return selected


def plot_laplacian_edge_sweep(sweep_df: pd.DataFrame, output_path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))

    for alpha, group in sweep_df.groupby("alpha"):
        ordered = group.sort_values("beta_over_alpha")
        ax.semilogx(
            ordered["beta_over_alpha"],
            ordered["edge_count"],
            marker="o",
            linewidth=2,
            label=fr"$\alpha={alpha:g}$",
        )

    ax.set_title("Laplacian graph sparsity sweep")
    ax.set_xlabel(r"Ratio $\beta / \alpha$")
    ax.set_ylabel("Number of undirected edges")
    ax.grid(True, alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_filtered_measurements(
    filtered_measurements: pd.DataFrame,
    timestamps: pd.Series,
    output_path: str | Path,
) -> None:
    output_df = filtered_measurements.copy()
    output_df.insert(0, "timestamp", timestamps.to_numpy())
    output_df.to_csv(output_path, index=False)


def build_laplacian_outputs(
    project_data: ProjectData,
    alpha_values: Iterable[float],
    beta_values: Iterable[float],
    output_dir: str | Path,
    train_fraction: float = 0.6,
    edge_tolerance: float = 1e-5,
) -> dict[str, object]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    graph_learning_data = get_graph_learning_samples(project_data, train_fraction=train_fraction)
    graph_learning_samples = graph_learning_data[project_data.station_names]

    sweep_df = sweep_laplacian_parameters(
        graph_learning_samples,
        alpha_values=alpha_values,
        beta_values=beta_values,
        edge_tolerance=edge_tolerance,
    )
    sweep_df.to_csv(output_dir / "laplacian_sweep_summary.csv", index=False)
    plot_laplacian_edge_sweep(sweep_df, output_dir / "laplacian_edge_count_sweep.png")

    selected_configs = pick_representative_laplacian_configs(sweep_df)
    scenario_summary: dict[str, dict[str, float | int | str]] = {}

    for scenario_name, config in selected_configs.items():
        result = fit_laplacian_graph(
            graph_learning_samples,
            alpha=config.alpha,
            beta=config.beta,
            edge_tolerance=edge_tolerance,
        )

        result.laplacian_matrix.to_csv(output_dir / f"laplacian_matrix_{scenario_name}.csv", float_format="%.6f")
        save_weight_matrix(result.weight_matrix, output_dir / f"laplacian_weights_{scenario_name}.csv")
        save_filtered_measurements(
            result.filtered_measurements,
            graph_learning_data["timestamp"],
            output_dir / f"laplacian_filtered_{scenario_name}.csv",
        )
        plot_weight_heatmap(
            result.weight_matrix,
            title=(
                f"Laplacian weights - {scenario_name} "
                f"(alpha={config.alpha:g}, beta={config.beta:g})"
            ),
            output_path=output_dir / f"laplacian_weights_{scenario_name}_heatmap.png",
        )
        plot_graph_on_map(
            project_data.locations,
            result.weight_matrix,
            title=(
                f"Laplacian graph - {scenario_name} "
                f"(alpha={config.alpha:g}, beta={config.beta:g})"
            ),
            output_path=output_dir / f"laplacian_graph_{scenario_name}.png",
        )

        scenario_summary[scenario_name] = {
            "alpha": config.alpha,
            "beta": config.beta,
            "beta_over_alpha": config.beta / config.alpha,
            "edge_count": result.edge_count,
            "edge_density": result.edge_density,
            "mean_edge_weight": result.mean_edge_weight,
            "objective_value": result.objective_value,
            "solver_name": result.solver_name,
        }

    return {
        "train_fraction": train_fraction,
        "graph_learning_samples": int(len(graph_learning_data)),
        "graph_learning_start": graph_learning_data["timestamp"].min().isoformat(),
        "graph_learning_end": graph_learning_data["timestamp"].max().isoformat(),
        "alpha_values": [float(value) for value in alpha_values],
        "beta_values": [float(value) for value in beta_values],
        "edge_tolerance": edge_tolerance,
        "scenario_summary": scenario_summary,
    }
