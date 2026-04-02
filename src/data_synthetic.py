from __future__ import annotations

import numpy as np
import pandas as pd


def generate_synthetic_sensor_logs(
    n_machines: int = 500,
    hours: int = 72,
    failure_machine_ratio: float = 0.01,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate a synthetic IoT sensor dataset for predictive maintenance.

    Label definition:
      failure_within_24h = 1 if a (simulated) failure happens within the next 24 hours
      relative to the current timestamp.
    """

    rng = np.random.default_rng(seed)
    n_fail = max(1, int(round(n_machines * failure_machine_ratio)))
    failure_machines = set(rng.choice(n_machines, size=n_fail, replace=False).tolist())

    all_rows: list[dict] = []
    base_start = pd.Timestamp("2025-01-01 00:00:00")

    for machine_id in range(n_machines):
        start_offset_hours = int(rng.integers(0, 24))
        timestamps = pd.date_range(
            base_start + pd.Timedelta(hours=start_offset_hours),
            periods=hours,
            freq="h",
        )

        has_failure = machine_id in failure_machines
        failure_hour_idx = int(rng.integers(24, hours - 1)) if has_failure else -1

        vib_level = float(rng.normal(0.5, 0.08))
        temp_level = float(rng.normal(60.0, 2.0))
        pres_level = float(rng.normal(0.7, 0.05))

        # A machine-specific drift to mimic long-term changes
        vib_drift = float(rng.normal(0.0, 0.12))
        temp_drift = float(rng.normal(0.0, 1.5))
        pres_drift = float(rng.normal(0.0, 0.02))

        for t_idx, ts in enumerate(timestamps):
            noise_v = float(rng.normal(0.0, 0.06))
            noise_t = float(rng.normal(0.0, 1.2))
            noise_p = float(rng.normal(0.0, 0.02))

            # Default sensor evolution (with drift)
            vib = vib_level + vib_drift * (t_idx / hours) + noise_v
            temp = temp_level + temp_drift * (t_idx / hours) + noise_t
            pres = pres_level + pres_drift * (t_idx / hours) + noise_p

            label = 0
            if has_failure:
                dist_to_failure = failure_hour_idx - t_idx
                label = 1 if 0 <= dist_to_failure <= 24 else 0

                if 0 <= dist_to_failure <= 24:
                    # As we approach failure, vibration/temperature rise, pressure drops.
                    factor = (24 - dist_to_failure) / 24.0  # 0 -> just before, 1 -> imminent
                    vib += 1.15 * factor + float(rng.normal(0.0, 0.08))
                    temp += 28.0 * factor + float(rng.normal(0.0, 1.4))
                    pres -= 0.38 * factor + float(rng.normal(0.0, 0.02))

            all_rows.append(
                {
                    "machine_id": machine_id,
                    "timestamp": ts,
                    "vibration": vib,
                    "temperature": temp,
                    "pressure": pres,
                    "failure_within_24h": label,
                }
            )

    df = pd.DataFrame(all_rows)

    # Introduce sparse missingness to emulate real-world sensor gaps.
    missing_mask = rng.random(df.shape[0]) < 0.01  # 1% rows missing per sensor group
    df.loc[missing_mask, ["vibration", "temperature", "pressure"]] = np.nan

    return df


def basic_clean_interpolate(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing sensor values by interpolating within each machine timeline.
    """

    df = df.sort_values(["machine_id", "timestamp"]).copy()
    sensor_cols = ["vibration", "temperature", "pressure"]

    # Use transform so pandas keeps alignment and preserves non-group columns (like `machine_id`).
    df[sensor_cols] = df.groupby("machine_id", sort=False)[sensor_cols].transform(
        lambda g: g.interpolate(limit_direction="both")
    )
    return df

