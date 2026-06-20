from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.project1.data_utils import load_project_data
from src.project1.distance_graph import build_distance_graph_outputs

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs" / "step2"


def main() -> None:
    project_data = load_project_data(BASE_DIR)

    theta_values_km = [2.5, 5.0, 10.0, 20.0]
    threshold_values_km = np.linspace(2.0, 80.0, 40)

    summary = build_distance_graph_outputs(
        project_data,
        theta_values_km=theta_values_km,
        threshold_values_km=threshold_values_km,
        output_dir=OUTPUT_DIR,
    )

    summary_path = OUTPUT_DIR / "distance_graph_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Step 2 completed.")
    print(json.dumps(summary, indent=2))
    print(f"Outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
