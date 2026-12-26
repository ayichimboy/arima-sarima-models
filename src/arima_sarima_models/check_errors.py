import pandas as pd
import numpy as np
from pathlib import Path


def error_file_path(file_path: Path) -> Path:
    """Error Calling for File Paths"""
    if not file_path.exists():
        raise FileExistsError("File Not Found or Wrong File Name")
    if not file_path.is_file():
        raise FileNotFoundError("Fine Not Found or Missing")
    if file_path.suffix.lower() != ".csv":
        raise TypeError("Expected File Type Not Found")
    return file_path


def error_file_loading(df: pd.DataFrame) -> pd.DataFrame:
    """Error Calling for Dataframe or Series Loaded"""
    if not isinstance(df, (pd.DataFrame, pd.Series)):
        raise TypeError("File Datatype Inaccurate")
    if df.empty:
        raise ValueError("Loaded File is Empty")
    return df


def error_checks_index(df: pd.DataFrame) -> pd.DataFrame:
    """Checks dataframe index for these errors"""
    if not isinstance(df.index, (pd.DatetimeIndex)):
        raise TypeError("Index Not Timestamp")
    if df.index.hasnans:
        raise ValueError("Time Index has NaT.")
    if df.index.duplicated().any():
        raise ValueError("Time Index has Duplicates")
    if not df.index.is_monotonic_increasing:
        raise ValueError("Time Index Must be Sorted")
    return df
