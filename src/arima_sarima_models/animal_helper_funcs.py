import numpy as np
import pandas as pd
from pathlib import Path
import logging
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format="%(ascstime)s| %(message)s | %(levelname)s",
    datefmt="%Y%m%d-%H%S%M",
)


def transform_hr_data(df: pd.DataFrame) -> pd.DataFrame:
    """Cleaning and transforming animal heart rate data"""
    new_data = pd.DataFrame()
    start_date = pd.to_datetime(
        df["Date"][0] + " " + df["Start time"][0],
    )
    new_data["timestamp"] = pd.to_timedelta(df["Sport"].iloc[2:]) + start_date
    new_data["heart_rate"] = pd.to_numeric(df["Date"].iloc[2:], errors="coerce")
    new_data = new_data.set_index("timestamp").sort_values(
        by="timestamp", ascending=True
    )

    return new_data


def error_checks(df: pd.DataFrame) -> pd.DataFrame:
    """Checks dataframe index for these errors"""
    if not isinstance(df.index, (pd.DatetimeIndex)):
        raise TypeError("Index Not Timestamp")

    if df.index.hasnans:
        raise ValueError("Time Index has NaT")

    if df.index.duplicated().any():
        raise ValueError("Time Index has Duplicates")

    return df


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create Time Based and other related Features"""

    df["previous_hr"] = df["heart_rate"].shift(1)
    df["hour"] = df.index.hour + df.index.minute / 60
    hours = df.index.hour + df.index.minute / 60
    angle = np.pi * 2 * hours / 24
    df["cos_hour"] = np.cos(angle)
    df["sin_hour"] = np.sin(angle)

    hrs_calc = df.index.hour
    df["period"] = np.where((hrs_calc >= 6) & (hrs_calc <= 17), "day", "night")
    df["day"] = (df["period"] == "day").astype(int)
    df["night"] = (df["period"] == "night").astype(int)

    return df
