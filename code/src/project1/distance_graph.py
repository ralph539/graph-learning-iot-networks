from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.project1.data_utils import ProjectData


@dataclass(frozen=True)
class DistanceGraphConfig:
    theta_km: float
    threshold_km: float


@dataclass(frozen=True)
class DistanceGraphResult:
    config: DistanceGraphConfig
    weight_matrix: pd.DataFrame
    edge_count: int
    edge_density: float
    mean_edge_weight: float


def build_distance_weight_matrix(
    distance_matrix_km: pd.DataFrame,
    theta_km: float,
    threshold_km: float,
) -> pd.DataFrame:
    if theta_km <= 0:
        raise ValueError("theta_km must be positive.")
    if threshold_km < 0:
        raise ValueError("threshold_km must be non-negative.")

    distances = distance_matrix_km.to_numpy(copy=True)
    weights = np.exp(-distances / (2.0 * theta_km))
    weights[distances >= threshold_km] = 0.0
    np.fill_diagonal(weights, 0.0)

    return pd.DataFrame(weights, index=distance_matrix_km.index, columns=distance_matrix_km.columns)


def count_undirected_edges(weight_matrix: pd.DataFrame, tolerance: float = 1e-12) -> int:
    upper_triangle = np.triu(weight_matrix.to_numpy(), k=1)
    return int(np.count_nonzero(upper_triangle > tolerance))


def compute_edge_density(edge_count: int, num_nodes: int) -> float:
    max_edges = num_nodes * (num_nodes - 1) / 2
    return float(edge_count / max_edges) if max_edges else 0.0


def summarize_distance_graph(weight_matrix: pd.DataFrame, config: DistanceGraphConfig) -> DistanceGraphResult:
    edge_count = count_undirected_edges(weight_matrix)
    upper_triangle = np.triu(weight_matrix.to_numpy(), k=1)
    active_weights = upper_triangle[upper_triangle > 0]
    mean_edge_weight = float(active_weights.mean()) if active_weights.size else 0.0

    return DistanceGraphResult(
        config=config,
        weight_matrix=weight_matrix,
        edge_count=edge_count,
        edge_density=compute_edge_density(edge_count, len(weight_matrix)),
        mean_edge_weight=mean_edge_weight,
    )


def sweep_distance_parameters(
    distance_matrix_km: pd.DataFrame,
    theta_values_km: Iterable[float],
    threshold_values_km: Iterable[float],
) -> pd.DataFrame:
    records: list[dict[str, float]] = []

    for theta_km in theta_values_km:
        for threshold_km in threshold_values_km:
            config = DistanceGraphConfig(theta_km=theta_km, threshold_km=threshold_km)
            weight_matrix = build_distance_weight_matrix(distance_matrix_km, theta_km, threshold_km)
            result = summarize_distance_graph(weight_matrix, config)
            records.append(
                {
                    "theta_km": theta_km,
                    "threshold_km": threshold_km,
                    "edge_count": result.edge_count,
                    "edge_density": result.edge_density,
                    "mean_edge_weight": result.mean_edge_weight,
                }
            )

    return pd.DataFrame.from_records(records)


def pick_representative_configs(sweep_df: pd.DataFrame) -> dict[str, DistanceGraphConfig]:
    if sweep_df.empty:
        raise ValueError("sweep_df cannot be empty.")

    ordered = sweep_df.sort_values(["edge_count", "theta_km", "threshold_km"]).reset_index(drop=True)
    last_index = len(ordered) - 1
    positions = {
        "sparse": 0,
        "medium": last_index // 2,
        "dense": last_index,
    }

    selections: dict[str, DistanceGraphConfig] = {}
    for label, index in positions.items():
        row = ordered.iloc[index]
        selections[label] = DistanceGraphConfig(
            theta_km=float(row["theta_km"]),
            threshold_km=float(row["threshold_km"]),
        )

    return selections


def save_weight_matrix(weight_matrix: pd.DataFrame, output_path: str | Path) -> None:
    weight_matrix.to_csv(output_path, float_format="%.6f")


def plot_edge_count_sweep(sweep_df: pd.DataFrame, output_path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))

    linestyles = ["-", "--", "-.", ":"]
    markers = ["o", "s", "^", "D"]

    for i, (theta_km, group) in enumerate(sweep_df.groupby("theta_km")):
        group = group.sort_values("threshold_km")
        ax.plot(
            group["threshold_km"],
            group["edge_count"],
            marker=markers[i % len(markers)],
            linestyle=linestyles[i % len(linestyles)],
            linewidth=2,
            markersize=6,
            label=fr"$\theta={theta_km:g}$ km",
        )

    ax.set_title("Distance graph sparsity sweep")
    ax.set_xlabel("Threshold T (km)")
    ax.set_ylabel("Number of undirected edges")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_weight_heatmap(weight_matrix: pd.DataFrame, title: str, output_path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(weight_matrix.values, cmap="magma", vmin=0.0)
    ax.set_xticks(range(len(weight_matrix.columns)))
    ax.set_yticks(range(len(weight_matrix.index)))
    ax.set_xticklabels(weight_matrix.columns, rotation=45, ha="right")
    ax.set_yticklabels(weight_matrix.index)
    ax.set_title(title)
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("Weight")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_graph_on_map(
    locations: pd.DataFrame,
    weight_matrix: pd.DataFrame,
    title: str,
    output_path: str | Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.scatter(locations["Lon"], locations["Lat"], s=90, color="#1f77b4", zorder=3)

    positions = {
        row["station"]: (row["Lon"], row["Lat"])
        for _, row in locations.iterrows()
    }

    for i, station_i in enumerate(weight_matrix.index):
        for j, station_j in enumerate(weight_matrix.columns):
            if j <= i:
                continue
            weight = float(weight_matrix.iloc[i, j])
            if weight <= 0:
                continue
            x1, y1 = positions[station_i]
            x2, y2 = positions[station_j]
            ax.plot(
                [x1, x2],
                [y1, y2],
                color="#d62728",
                alpha=min(0.9, 0.2 + weight),
                linewidth=1.0 + 2.5 * weight,
                zorder=1,
            )

    for _, row in locations.iterrows():
        ax.annotate(
            row["station"],
            (row["Lon"], row["Lat"]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=9,
            zorder=4,
        )

    ax.set_title(title)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def build_distance_graph_outputs(
    project_data: ProjectData,
    theta_values_km: Iterable[float],
    threshold_values_km: Iterable[float],
    output_dir: str | Path,
) -> dict[str, object]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sweep_df = sweep_distance_parameters(
        project_data.distance_matrix_km,
        theta_values_km=theta_values_km,
        threshold_values_km=threshold_values_km,
    )
    sweep_df.to_csv(output_dir / "distance_sweep_summary.csv", index=False)
    plot_edge_count_sweep(sweep_df, output_dir / "distance_edge_count_sweep.png")

    selected_configs = pick_representative_configs(sweep_df)
    scenario_summary: dict[str, dict[str, float | int]] = {}

    for scenario_name, config in selected_configs.items():
        weight_matrix = build_distance_weight_matrix(
            project_data.distance_matrix_km,
            theta_km=config.theta_km,
            threshold_km=config.threshold_km,
        )
        result = summarize_distance_graph(weight_matrix, config)

        save_weight_matrix(weight_matrix, output_dir / f"distance_weights_{scenario_name}.csv")
        plot_weight_heatmap(
            weight_matrix,
            title=(
                f"Distance weights - {scenario_name} "
                f"(theta={config.theta_km:g} km, T={config.threshold_km:g} km)"
            ),
            output_path=output_dir / f"distance_weights_{scenario_name}_heatmap.png",
        )
        plot_graph_on_map(
            project_data.locations,
            weight_matrix,
            title=(
                f"Distance graph - {scenario_name} "
                f"(theta={config.theta_km:g} km, T={config.threshold_km:g} km)"
            ),
            output_path=output_dir / f"distance_graph_{scenario_name}.png",
        )

        scenario_summary[scenario_name] = {
            "theta_km": config.theta_km,
            "threshold_km": config.threshold_km,
            "edge_count": result.edge_count,
            "edge_density": result.edge_density,
            "mean_edge_weight": result.mean_edge_weight,
        }

    return {
        "theta_values_km": list(theta_values_km),
        "threshold_values_km": list(threshold_values_km),
        "scenario_summary": scenario_summary,
    }
