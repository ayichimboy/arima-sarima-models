import pandas as pd
import logging
from pathlib import Path
from .check_errors import error_file_path, error_file_loading


def load_data(file_path: Path) -> pd.DataFrame:
    """Load Data and Check for Errors"""
    path = error_file_path(file_path)
    df = pd.read_csv(path, low_memory=False)
    df = error_file_loading(df)
    logging.info("Error Checks Complete")
    return df


class NoActiveTrackError(ValueError):
    """A flight log has no valid ActiveTrack timestamps."""


def get_interaction_uav_flights(flight_df: pd.DataFrame, timezone: str = "America/New_York"):
    """Get Flight Times Start and Finish and convert to utc to local time"""
    active_track = flight_df.loc[flight_df["flycState"].eq("ActiveTrack")].copy()
    active_track["datetime(utc)"] = pd.to_datetime(
        active_track["datetime(utc)"], errors="coerce", utc=True
    )
    # Convert UTC to Kentucky local time
    active_track["datetime(local)"] = active_track["datetime(utc)"].dt.tz_convert(
        timezone
    )
    active_track = (
        active_track.dropna(subset=["datetime(local)"])
        .set_index("datetime(local)")
        .sort_index()
    )
    if active_track.empty:
        raise NoActiveTrackError("No ActiveTrack observations found.")
    start, end = (
        active_track.index.min(),
        active_track.index.max(),
    )
    if start >= end:
        raise ValueError("Start Time Cannot be Greater than End Interaction Time")
    return start, end
