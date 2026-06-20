from __future__ import annotations

import json
from pathlib import Path

from src.project1.data_utils import load_project_data
from src.project1.virtual_sensor import build_virtual_sensor_outputs

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs" / "step5"


def main() -> None:
    project_data = load_project_data(BASE_DIR)

    summary = build_virtual_sensor_outputs(
        project_data=project_data,
        base_dir=BASE_DIR,
        output_dir=OUTPUT_DIR,
        target_stations=["gracia", "prat", "vic"],
        model_names=["svr", "gp"],
        graph_fraction=0.6,
        train_fraction=0.2,
    )

    print("Step 5 completed.")
    print(json.dumps(summary, indent=2))
    print(f"Outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
