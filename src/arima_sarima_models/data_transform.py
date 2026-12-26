import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from .check_errors import error_checks_index
from .get_features import create_features
import logging


def transform_hr_data(
    df: pd.DataFrame, source_timezone: str = "America/New_York"
) -> pd.DataFrame:
    """Parse the sensor CSV format supplied in the original function."""
    # Sensor exports use day-first dates with either slash or dash separators.
    date = str(df["Date"].iloc[0]).replace("/", "-")
    start_date = pd.to_datetime(
        f"{date} {df['Start time'].iloc[0]}",
        format="%d-%m-%Y %H:%M:%S",
    )
    offset = pd.to_timedelta(df["Sport"].iloc[2:], errors="coerce")
    values = pd.to_numeric(df["Date"].iloc[2:], errors="coerce")
    # Localize the start clock before adding elapsed sensor time.
    index = pd.DatetimeIndex(start_date.tz_localize(source_timezone) + offset)
    result = pd.DataFrame({"heart_rate": values.to_numpy()}, index=index)
    result.index.name = "timestamp"
    if result.index.hasnans:
        logging.warning(
            "Discarding %d rows with invalid elapsed time.", result.index.isna().sum()
        )
    result = result.loc[result.index.notna()].sort_index()
    if result.empty:
        raise ValueError("No valid heart rate timestamps.")
    return error_checks_index(result)


def _time_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    seconds = (index - index[0]).total_seconds().to_numpy()
    hour = index.hour + index.minute / 60 + index.second / 3600
    return pd.DataFrame(
        {
            "elapsed_hours": seconds / 3600,
            "clock_sin": np.sin(2 * np.pi * hour / 24),
            "clock_cos": np.cos(2 * np.pi * hour / 24),
        },
        index=index,
    )


def impute_zero_sensor_read(
    df: pd.DataFrame,
    n_estimators: int = 42,
    random_state: int = 42,
    *,
    method: str = "linear",
    max_gap: str = "5min",
) -> pd.DataFrame:
    """Retrospective short-gap imputation; preserve raw values and flag fills.

    Only fill existing invalid rows bracketed by observed readings no more
    than max_gap apart. Do not extrapolate or fill long outages.
    """
    error_checks_index(df)
    if method not in {"linear", "xgboost"}:
        raise ValueError("method must be linear or xgboost")
    max_duration = pd.Timedelta(max_gap)
    if max_duration <= pd.Timedelta(0):
        raise ValueError("max_gap must be positive.")
    df = df.copy()
    raw = pd.to_numeric(df["heart_rate"], errors="coerce").astype(float)
    valid = raw.gt(0) & np.isfinite(raw)
    observed = raw.where(valid)
    times = df.index.to_series().where(valid)
    gap = times.bfill() - times.ffill()
    eligible = ~valid & gap.le(max_duration)
    df["heart_rate_imputed"] = observed
    if eligible.any():
        if method == "linear":
            estimates = observed.interpolate(method="time", limit_area="inside")
            df.loc[eligible, "heart_rate_imputed"] = estimates.loc[eligible]
        else:
            from xgboost import XGBRegressor

            features = create_features(df.index)
            model = XGBRegressor(
                n_estimators=n_estimators, random_state=random_state, n_jobs=1
            )
            model.fit(features.loc[valid], observed.loc[valid])
            predictions = model.predict(features.loc[eligible])
            df.loc[eligible, "heart_rate_imputed"] = np.where(
                np.isfinite(predictions) & (predictions > 0), predictions, np.nan
            )
    df["is_imputed"] = ~valid & df["heart_rate_imputed"].notna()
    logging.info(
        "Imputed %d readings; %d remain missing.",
        df["is_imputed"].sum(),
        df["heart_rate_imputed"].isna().sum(),
    )
    return df


def prepare_recovery_window(
    hr: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    preflight_minutes: int = 60,
    postflight_minutes: int = 120,
    rolling_window: str = "5min",
    min_baseline_coverage: float = 0.5,
) -> tuple[pd.DataFrame, dict]:
    """Select timestamps around this interaction and calculate its baseline."""
    if not 0 < min_baseline_coverage <= 1:
        raise ValueError("min_baseline_coverage must be in (0, 1].")
    if preflight_minutes <= 0 or postflight_minutes <= 0 or end <= start:
        raise ValueError("Invalid analysis window.")
    error_checks_index(hr)
    lo = start - pd.Timedelta(minutes=preflight_minutes)
    hi = end + pd.Timedelta(minutes=postflight_minutes)
    window = hr.loc[lo:hi].copy()
    if window.empty:
        raise ValueError("No heart rate data overlap this flight.")
    raw = window["heart_rate"].where(
        window["heart_rate"].gt(0) & np.isfinite(window["heart_rate"])
    )
    pre = raw.loc[(raw.index >= lo) & (raw.index < start)].dropna()
    during = raw.loc[(raw.index >= start) & (raw.index <= end)].dropna()
    post = raw.loc[(raw.index > end) & (raw.index < hi)].dropna()

    def coverage(series, origin, minutes):
        bins = ((series.index - origin).total_seconds() // 60).astype(int)
        return min(1.0, len(set(bins)) / minutes)

    pre_coverage = coverage(pre, lo, preflight_minutes)
    post_coverage = coverage(post, end, postflight_minutes)
    if pre_coverage < min_baseline_coverage:
        raise ValueError(
            f"Observed baseline coverage {pre_coverage:.1%} is below {min_baseline_coverage:.1%}."
        )
    if during.empty:
        raise ValueError("No observed heart rate during ActiveTrack.")
    if post.empty:
        raise ValueError("No observed post-interaction heart rate.")
    # Explicit NaN marker prevents connecting lines across absent timestamps.
    gaps = window.index.to_series().diff().gt(pd.Timedelta("2min"))
    breaks = window.index[gaps] - pd.Timedelta("1ns")
    window = window.reindex(window.index.union(breaks)).sort_index()
    window["relative_minutes"] = (window.index - end).total_seconds() / 60
    window["hr_rolling"] = (
        window["heart_rate_imputed"]
        .rolling(rolling_window, min_periods=3)
        .mean()
        .where(window["heart_rate_imputed"].notna())
    )
    # Baseline uses measured readings only, not model-generated points.
    stats = {
        "flight_start_relative": (start - end).total_seconds() / 60,
        "baseline_hr": float(pre.median()),
        "baseline_lower": float(pre.quantile(0.10)),
        "baseline_upper": float(pre.quantile(0.90)),
        "baseline_coverage": pre_coverage,
        "postflight_coverage": post_coverage,
        "n_observed_preflight": len(pre),
        "n_observed_interaction": len(during),
        "n_observed_postflight": len(post),
        "n_imputed": int(window["is_imputed"].eq(True).sum()),
    }
    return window, stats
