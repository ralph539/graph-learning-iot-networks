from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.project1.data_utils import load_project_data
from src.project1.laplacian_graph import build_laplacian_outputs

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs" / "step4"


def main() -> None:
    project_data = load_project_data(BASE_DIR)

    alpha_values = np.array([0.05, 0.1, 0.2, 0.5])
    beta_values = np.array([0.001, 0.003, 0.01, 0.03, 0.1])

    summary = build_laplacian_outputs(
        project_data,
        alpha_values=alpha_values,
        beta_values=beta_values,
        output_dir=OUTPUT_DIR,
        train_fraction=0.6,
        edge_tolerance=1e-5,
    )

    summary_path = OUTPUT_DIR / "laplacian_graph_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Step 4 completed.")
    print(json.dumps(summary, indent=2))
    print(f"Outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
