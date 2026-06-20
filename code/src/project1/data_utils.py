from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import haversine_distances

EARTH_RADIUS_KM = 6371.0088


@dataclass(frozen=True)
class ProjectData:
    locations: pd.DataFrame
    measurements: pd.DataFrame
    station_names: list[str]
    distance_matrix_km: pd.DataFrame


def normalize_station_name(name: str) -> str:
    return " ".join(str(name).strip().lower().split())


def load_locations(csv_path: str | Path) -> pd.DataFrame:
    locations = pd.read_csv(csv_path, sep=";")
    locations.columns = [column.strip() for column in locations.columns]
    locations["station"] = locations["Name"].map(normalize_station_name)
    locations["EOI"] = locations["EOI"].astype(str).str.strip()
    locations["Lat"] = pd.to_numeric(locations["Lat"], errors="raise")
    locations["Lon"] = pd.to_numeric(locations["Lon"], errors="raise")

    if locations["station"].duplicated().any():
        duplicates = locations.loc[locations["station"].duplicated(), "station"].tolist()
        raise ValueError(f"Duplicated station names in location file: {duplicates}")

    return locations[["station", "EOI", "Lat", "Lon"]].copy()


def load_measurements(csv_path: str | Path) -> pd.DataFrame:
    measurements = pd.read_csv(csv_path, sep=";")
    measurements.columns = [column.strip() for column in measurements.columns]

    measurements = measurements.rename(columns={"date": "timestamp"})
    measurements["timestamp"] = pd.to_datetime(
        measurements["timestamp"],
        format="mixed",
        dayfirst=False,
        errors="raise",
    )

    renamed_columns: dict[str, str] = {
        column: normalize_station_name(column)
        for column in measurements.columns
        if column != "timestamp"
    }
    measurements = measurements.rename(columns=renamed_columns)

    station_columns = [column for column in measurements.columns if column != "timestamp"]
    measurements[station_columns] = measurements[station_columns].apply(pd.to_numeric, errors="raise")

    if len(station_columns) != len(set(station_columns)):
        raise ValueError("Duplicated station names in measurement file after normalization.")

    return measurements


def align_locations_to_measurements(
    locations: pd.DataFrame,
    measurements: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    station_names = [column for column in measurements.columns if column != "timestamp"]
    location_names = set(locations["station"])
    measurement_names = set(station_names)

    missing_in_locations = sorted(measurement_names - location_names)
    extra_in_locations = sorted(location_names - measurement_names)

    if missing_in_locations or extra_in_locations:
        raise ValueError(
            "Station mismatch between files. "
            f"Missing in locations: {missing_in_locations}. "
            f"Extra in locations: {extra_in_locations}."
        )

    aligned_locations = (
        locations.set_index("station")
        .loc[station_names]
        .reset_index()
    )

    return aligned_locations, station_names


def compute_distance_matrix_km(locations: pd.DataFrame) -> pd.DataFrame:
    coordinates_rad = np.radians(locations[["Lat", "Lon"]].to_numpy())
    distances_km = haversine_distances(coordinates_rad) * EARTH_RADIUS_KM
    np.fill_diagonal(distances_km, 0.0)

    station_names = locations["station"].tolist()
    return pd.DataFrame(distances_km, index=station_names, columns=station_names)


def load_project_data(base_path: str | Path) -> ProjectData:
    base_path = Path(base_path)
    locations = load_locations(base_path / "Node-Location.csv")
    measurements = load_measurements(base_path / "data_matrix_12-stations.csv")
    aligned_locations, station_names = align_locations_to_measurements(locations, measurements)
    distance_matrix_km = compute_distance_matrix_km(aligned_locations)

    return ProjectData(
        locations=aligned_locations,
        measurements=measurements,
        station_names=station_names,
        distance_matrix_km=distance_matrix_km,
    )


def build_summary(project_data: ProjectData) -> dict[str, Any]:
    measurements = project_data.measurements
    station_names = project_data.station_names
    distance_matrix = project_data.distance_matrix_km.to_numpy()

    upper_triangle = distance_matrix[np.triu_indices_from(distance_matrix, k=1)]

    return {
        "num_stations": len(station_names),
        "num_samples": int(len(measurements)),
        "start_timestamp": measurements["timestamp"].min().isoformat(),
        "end_timestamp": measurements["timestamp"].max().isoformat(),
        "station_order": station_names,
        "distance_km_min_nonzero": float(np.min(upper_triangle)),
        "distance_km_max": float(np.max(upper_triangle)),
        "distance_km_mean": float(np.mean(upper_triangle)),
        "missing_values_total": int(measurements[station_names].isna().sum().sum()),
    }
