from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.project1.data_utils import load_project_data
from src.project1.glasso_graph import build_glasso_outputs

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs" / "step3"


def main() -> None:
    project_data = load_project_data(BASE_DIR)

    lambda_values = np.logspace(-2.5, -0.1, 16)
    summary = build_glasso_outputs(
        project_data,
        lambda_values=lambda_values,
        output_dir=OUTPUT_DIR,
        train_fraction=0.6,
        edge_tolerance=1e-6,
    )

    summary_path = OUTPUT_DIR / "glasso_graph_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Step 3 completed.")
    print(json.dumps(summary, indent=2))
    print(f"Outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
