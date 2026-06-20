from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_graph_scenario_metadata(base_dir: str | Path) -> pd.DataFrame:
    base_dir = Path(base_dir)
    records: list[dict[str, Any]] = []

    definitions = [
        (base_dir / "outputs/step2/distance_graph_summary.json", "distance"),
        (base_dir / "outputs/step3/glasso_graph_summary.json", "glasso"),
        (base_dir / "outputs/step4/laplacian_graph_summary.json", "laplacian"),
    ]

    for summary_path, family in definitions:
        summary = _load_json(summary_path)
        for scenario_name, scenario_info in summary["scenario_summary"].items():
            record = {
                "scenario_name": f"{family}_{scenario_name}",
                "scenario_family": family,
                "scenario_level": scenario_name,
            }
            record.update(scenario_info)
            records.append(record)

    records.append(
        {
            "scenario_name": "full_mesh",
            "scenario_family": "baseline",
            "scenario_level": "dense",
            "edge_count": 66,
            "edge_density": 1.0,
            "mean_edge_weight": np.nan,
        }
    )

    metadata_df = pd.DataFrame.from_records(records)
    metadata_df = metadata_df.sort_values(["scenario_family", "edge_count", "scenario_name"]).reset_index(drop=True)
    return metadata_df


def load_virtual_sensor_metrics(base_dir: str | Path) -> pd.DataFrame:
    base_dir = Path(base_dir)
    metrics_path = base_dir / "outputs/step5/virtual_sensor_metrics.csv"
    metrics_df = pd.read_csv(metrics_path)
    return metrics_df


def enrich_virtual_sensor_metrics(base_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    scenario_metadata = load_graph_scenario_metadata(base_dir)
    metrics_df = load_virtual_sensor_metrics(base_dir)
    enriched_df = metrics_df.merge(
        scenario_metadata,
        on=["scenario_name", "scenario_family"],
        how="left",
    )
    return scenario_metadata, enriched_df


def compute_best_results(enriched_df: pd.DataFrame) -> pd.DataFrame:
    valid = enriched_df[enriched_df["status"] == "ok"].copy()
    if valid.empty:
        return valid

    return (
        valid.sort_values(["target_station", "model_name", "rmse", "r2"], ascending=[True, True, True, False])
        .groupby(["target_station", "model_name"], as_index=False)
        .head(1)
        .reset_index(drop=True)
    )


def compute_family_summary(enriched_df: pd.DataFrame) -> pd.DataFrame:
    valid = enriched_df[enriched_df["status"] == "ok"].copy()
    if valid.empty:
        return valid

    family_summary = (
        valid.groupby(["scenario_family", "model_name"], as_index=False)
        .agg(
            mean_rmse=("rmse", "mean"),
            std_rmse=("rmse", "std"),
            mean_r2=("r2", "mean"),
            std_r2=("r2", "std"),
            mean_neighbors=("neighbor_count", "mean"),
            runs=("rmse", "count"),
        )
        .sort_values(["model_name", "mean_rmse"])
        .reset_index(drop=True)
    )
    return family_summary


def plot_scenario_edge_counts(metadata_df: pd.DataFrame, output_path: str | Path) -> None:
    ordered = metadata_df.sort_values(["edge_count", "scenario_name"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(ordered["scenario_name"], ordered["edge_count"], color="#1f77b4")
    ax.set_title("Graph scenarios by edge count")
    ax.set_xlabel("Scenario")
    ax.set_ylabel("Undirected edges")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_family_metric(family_df: pd.DataFrame, metric: str, output_path: str | Path) -> None:
    if family_df.empty:
        return

    pivot = family_df.pivot(index="scenario_family", columns="model_name", values=metric).fillna(np.nan)
    families = list(pivot.index)
    models = list(pivot.columns)
    x = np.arange(len(families))
    width = 0.35 if len(models) <= 2 else 0.8 / max(len(models), 1)

    fig, ax = plt.subplots(figsize=(9, 5))
    for idx, model_name in enumerate(models):
        offset = (idx - (len(models) - 1) / 2.0) * width
        ax.bar(x + offset, pivot[model_name].to_numpy(), width=width, label=model_name.upper())

    ax.set_xticks(x)
    ax.set_xticklabels(families)
    ax.set_title(f"{metric.upper()} by graph family and model")
    ax.set_xlabel("Graph family")
    ax.set_ylabel(metric.upper())
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_best_results(best_df: pd.DataFrame, metric: str, output_path: str | Path) -> None:
    if best_df.empty:
        return

    ordered = best_df.sort_values(["target_station", "model_name"]).reset_index(drop=True)
    labels = [f"{row.target_station}-{row.model_name}" for row in ordered.itertuples()]
    fig, ax = plt.subplots(figsize=(11, 5))
    bars = ax.bar(labels, ordered[metric], color="#2ca02c")
    ax.set_title(f"Best {metric.upper()} across targets and models")
    ax.set_xlabel("Target-model")
    ax.set_ylabel(metric.upper())
    ax.tick_params(axis="x", rotation=45)
    ax.grid(True, axis="y", alpha=0.3)

    for bar, scenario in zip(bars, ordered["scenario_name"]):
        ax.annotate(
            scenario,
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            rotation=90,
            fontsize=8,
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def build_results_summary(base_dir: str | Path, output_dir: str | Path) -> dict[str, Any]:
    base_dir = Path(base_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    scenario_metadata, enriched_df = enrich_virtual_sensor_metrics(base_dir)
    best_df = compute_best_results(enriched_df)
    family_df = compute_family_summary(enriched_df)

    scenario_metadata.to_csv(output_dir / "graph_scenarios_overview.csv", index=False)
    enriched_df.to_csv(output_dir / "virtual_sensor_results_enriched.csv", index=False)
    best_df.to_csv(output_dir / "virtual_sensor_best_results_overview.csv", index=False)
    family_df.to_csv(output_dir / "virtual_sensor_family_summary.csv", index=False)

    plot_scenario_edge_counts(scenario_metadata, output_dir / "graph_scenario_edge_counts.png")
    plot_family_metric(family_df, "mean_rmse", output_dir / "family_mean_rmse.png")
    plot_family_metric(family_df, "mean_r2", output_dir / "family_mean_r2.png")
    plot_best_results(best_df, "rmse", output_dir / "best_rmse_overview.png")
    plot_best_results(best_df, "r2", output_dir / "best_r2_overview.png")

    summary = {
        "num_graph_scenarios": int(len(scenario_metadata)),
        "num_virtual_sensor_runs": int(len(enriched_df)),
        "num_successful_runs": int((enriched_df["status"] == "ok").sum()),
        "best_results": best_df[["target_station", "model_name", "scenario_name", "rmse", "r2"]].to_dict(orient="records"),
        "family_summary": family_df.to_dict(orient="records"),
    }
    (output_dir / "results_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
