import pandas as pd
import logging
from pathlib import Path
from src.arima_sarima_models.check_errors import error_file_path, error_file_loading


def load_data(file_path: Path) -> pd.DataFrame:
    """Load Data and Check for Errors"""
    path = error_file_path(file_path)
    df = pd.read_csv(path)
    df = error_file_loading(df)
    logging.info("Error Checks Complete")
    return df


def get_interaction_uav_flights(flight_df: pd.DataFrame):
    """Get Flight Times Start and Finish and convert to utc to local time"""

    active_track = flight_df.loc[flight_df["flycState"].eq("ActiveTrack")].copy()
    active_track["datetime(utc)"] = pd.to_datetime(
        active_track["datetime(utc)"], errors="coerce", utc=True
    )
    # Convert UTC to Kentucky local time
    active_track["datetime(local)"] = active_track["datetime(utc)"].dt.tz_convert(
        "America/New_York"
    )
    active_track = (
        active_track.dropna(subset=["datetime(local)"])
        .set_index("datetime(local)")
        .sort_index()
    )

    if active_track.empty:
        raise ValueError("No ActiveTrack observations found.")

    start_interaction = active_track.index.min()
    end_interaction = active_track.index.max()

    return start_interaction, end_interaction
