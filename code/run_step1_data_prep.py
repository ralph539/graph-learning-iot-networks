from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.project1.data_utils import build_summary, load_project_data

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs" / "step1"


def save_summary(summary: dict, output_dir: Path) -> None:
    summary_path = output_dir / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def save_distance_matrix(distance_matrix: pd.DataFrame, output_dir: Path) -> None:
    distance_matrix.to_csv(output_dir / "distance_matrix_km.csv", float_format="%.6f")


def save_aligned_locations(locations: pd.DataFrame, output_dir: Path) -> None:
    locations.to_csv(output_dir / "locations_aligned.csv", index=False)


def plot_station_map(locations: pd.DataFrame, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(locations["Lon"], locations["Lat"], s=80, color="#1f77b4")

    for _, row in locations.iterrows():
        ax.annotate(
            row["station"],
            (row["Lon"], row["Lat"]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=9,
        )

    ax.set_title("Station locations")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "station_map.png", dpi=200)
    plt.close(fig)


def plot_distance_heatmap(distance_matrix: pd.DataFrame, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 7))
    image = ax.imshow(distance_matrix.values, cmap="viridis")
    ax.set_xticks(range(len(distance_matrix.columns)))
    ax.set_yticks(range(len(distance_matrix.index)))
    ax.set_xticklabels(distance_matrix.columns, rotation=45, ha="right")
    ax.set_yticklabels(distance_matrix.index)
    ax.set_title("Pairwise station distances (km)")
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("Distance (km)")
    fig.tight_layout()
    fig.savefig(output_dir / "distance_heatmap.png", dpi=200)
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    project_data = load_project_data(BASE_DIR)
    summary = build_summary(project_data)

    save_summary(summary, OUTPUT_DIR)
    save_distance_matrix(project_data.distance_matrix_km, OUTPUT_DIR)
    save_aligned_locations(project_data.locations, OUTPUT_DIR)
    plot_station_map(project_data.locations, OUTPUT_DIR)
    plot_distance_heatmap(project_data.distance_matrix_km, OUTPUT_DIR)

    print("Step 1 completed.")
    print(json.dumps(summary, indent=2))
    print(f"Outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
