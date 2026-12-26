"""Load Cattle HR sensor Data, transform and clean data and plot preflight and post flight heart recovery for one cow across all four weeks of flight interraction"""

import numpy as np
import pandas as pd
from pathlib import Path

import logging
from datetime import datetime
from xgboost import XGBRegressor
import matplotlib

matplotlib.use("Agg")

from src.arima_sarima_models.check_errors import *
from src.arima_sarima_models.create_hr_plots import *
from src.arima_sarima_models.data_loader import *
from src.arima_sarima_models.data_transform import *

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s| %(message)s | %(levelname)s",
    datefmt="%Y%m%d-%H%S%M",
)
today = datetime.today().strftime("%Y%m%d-%H%M%S")


LOGGER = logging.getLogger(__name__)
ROOT_DIR = Path(__file__).resolve().parents[2]
LOCAL_TZ = "America/New_York"
RAIN_DATE = "2019-06-19"


def csv_files(folder: Path) -> list[Path]:
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    return sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".csv"
    )


def load_all_hr(
    hr_dir: Path, source_timezone: str, imputation: str, max_gap: str
) -> pd.DataFrame:
    files = csv_files(hr_dir)
    if not files:
        raise ValueError(f"No heart rate CSV files in {hr_dir}")
    frames = [transform_hr_data(load_data(path), source_timezone) for path in files]
    hr = pd.concat(frames).sort_index()
    # Remove only identical overlapping readings; conflicting duplicates are errors.
    duplicate = hr.index.duplicated(keep=False)
    if duplicate.any():
        conflicting = (
            hr.loc[duplicate].groupby(level=0)["heart_rate"].nunique(dropna=False).gt(1)
        )
        if conflicting.any():
            raise ValueError(
                f"Conflicting duplicate heart rate timestamps: {conflicting.sum()}"
            )
        hr = hr.loc[~hr.index.duplicated(keep="first")]
    hr.index = hr.index.tz_convert(LOCAL_TZ)
    return impute_zero_sensor_read(hr, method=imputation, max_gap=max_gap)


def main() -> pd.DataFrame:
    """Execute the cattle heart rate analysis pipeline."""

    # Directory configuration
    root_dir = Path(__file__).resolve().parents[2]
    hr_dir = root_dir / "data_src" / "cow_1_weeks"
    flight_dir = root_dir / "data_src" / "flight_paths_circular"
    output_dir = root_dir / "plots_folder"

    # Analysis configuration
    hr_timezone = "America/New_York"
    preflight_minutes = 60
    postflight_minutes = 120
    rolling_window = "5min"
    # Imputation configuration
    imputation = "linear"
    max_gap = "5min"
    # Validation configuration
    min_baseline_coverage = 0.5
    excluded_dates = ("2019-06-19",)
    # Plot configuration
    y_limits = None

    # Execution timestamp
    run_timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run_dir = output_dir / f"cow_1_{run_timestamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    # Load all heart rate data
    hr = load_all_hr(hr_dir, hr_timezone, imputation, max_gap)
    flight_files = csv_files(flight_dir)
    results, flights = [], []

    for path in flight_files:
        try:
            start, end = get_interaction_uav_flights(load_data(path), LOCAL_TZ)
            flights.append((start, end, path))
        except NoActiveTrackError as exc:
            LOGGER.warning("Skipping %s: %s", path.name, exc)
            results.append(
                {"flight_file": path.name, "status": "skipped", "reason": str(exc)}
            )
        except (ValueError, KeyError, OSError) as exc:
            LOGGER.error("Unable to parse %s: %s", path.name, exc)
            results.append(
                {"flight_file": path.name, "status": "error", "reason": str(exc)}
            )
    seen = set()
    for flight_number, (start, end, path) in enumerate(
        sorted(flights, key=lambda x: (x[0], x[2].name)), 1
    ):
        date = start.strftime("%Y-%m-%d")
        row = {
            "flight_file": path.name,
            "date": date,
            "interaction_start_local": start.isoformat(),
            "interaction_end_local": end.isoformat(),
            "duration_min": (end - start).total_seconds() / 60,
        }
        if date in excluded_dates:
            row.update(
                status="skipped",
                reason="Date excluded: no completed experimental flight reported.",
            )
        elif (start, end) in seen:
            row.update(status="skipped", reason="Duplicate ActiveTrack interval.")
        else:
            seen.add((start, end))
            try:
                window, stats = prepare_recovery_window(
                    hr,
                    start,
                    end,
                    preflight_minutes,
                    postflight_minutes,
                    rolling_window,
                    min_baseline_coverage,
                )
                row.update(stats)
                # Other recorded interactions can contaminate the reference/recovery windows.
                row["other_interactions_preflight"] = sum(
                    (a, b) != (start, end)
                    and a.strftime("%Y-%m-%d") not in excluded_dates
                    and a < start
                    and b >= start - pd.Timedelta(minutes=preflight_minutes)
                    for a, b, _ in flights
                )
                row["other_interactions_postflight"] = sum(
                    (a, b) != (start, end)
                    and a.strftime("%Y-%m-%d") not in excluded_dates
                    and b > end
                    and a <= end + pd.Timedelta(minutes=postflight_minutes)
                    for a, b, _ in flights
                )
                # Actual date/time + sequence distinguish multiple flights per day.
                label = f"{start:%Y-%m-%d %p %H-%M-%S} F{flight_number:02d}"
                plot_path = create_hr_plot(
                    window,
                    stats["flight_start_relative"],
                    stats["baseline_lower"],
                    stats["baseline_upper"],
                    stats["baseline_hr"],
                    label,
                    run_dir,
                    run_timestamp,
                    preflight_minutes=preflight_minutes,
                    postflight_minutes=postflight_minutes,
                    rolling_window=rolling_window,
                    y_limits=y_limits,
                )
                row.update(status="plotted", plot=plot_path.name)
                if (
                    stats["baseline_coverage"] < 0.9
                    or stats["postflight_coverage"] < 0.9
                ):
                    row["reason"] = (
                        "Partial observed HR coverage; inspect plot before interpretation."
                    )
                    LOGGER.warning("%s: %s", path.name, row["reason"])
                LOGGER.info("Saved %s", plot_path.name)
            except (ValueError, KeyError, OSError) as exc:
                LOGGER.warning("Skipping %s: %s", path.name, exc)
                row.update(status="skipped", reason=str(exc))
        results.append(row)
    for date in excluded_dates:
        if not any(r.get("date") == date for r in results):
            results.append(
                {
                    "date": date,
                    "status": "skipped",
                    "reason": "No completed flight reported (excluded date).",
                }
            )
    summary = pd.DataFrame(
        results, columns=None if results else ["flight_file", "status", "reason"]
    )
    summary["hr_source_timezone"] = hr_timezone
    summary["imputation_method"] = imputation
    summary["max_imputation_gap"] = max_gap
    summary["preflight_minutes"] = preflight_minutes
    summary["postflight_minutes"] = postflight_minutes
    summary["rolling_window"] = rolling_window
    summary.to_csv(run_dir / "flight_summary.csv", index=False)
    LOGGER.info(
        "Completed: %s; output: %s", summary["status"].value_counts().to_dict(), run_dir
    )
    return summary


if __name__ == "__main__":
    main()
