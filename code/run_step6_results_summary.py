from __future__ import annotations

import json
from pathlib import Path

from src.project1.results_summary import build_results_summary

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs" / "step6"


def main() -> None:
    summary = build_results_summary(BASE_DIR, OUTPUT_DIR)
    print("Step 6 completed.")
    print(json.dumps(summary, indent=2))
    print(f"Outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
