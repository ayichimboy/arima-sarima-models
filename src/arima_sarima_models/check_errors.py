import pandas as pd
import numpy as np
from pathlib import Path


def error_file_path(file_path: Path) -> Path:
    """Error Calling for File Paths"""
    if not file_path.exists():
        raise FileExistsError("File Not Found or Wrong File Name")
    if file_path.suffix != ".csv":
        raise TypeError("Expected File Type Not Found")
    return file_path


def error_file_loading(df: pd.DataFrame) -> pd.DataFrame:
    """Error Calling for Dataframe or Series Loaded"""
    if df.empty or len(df) < 1:
        raise ValueError("Loaded File is Empty")
    if not isinstance(df, (pd.DataFrame, pd.Series)):
        raise TypeError("File Datatype Inaccurate")
    return df


def error_checks_index(df: pd.DataFrame) -> pd.DataFrame:
    """Checks dataframe index for these errors"""
    if not isinstance(df.index, (pd.DatetimeIndex)):
        raise TypeError("Index Not Timestamp")
    if df.index.hasnans:
        raise ValueError("Time Index has NaT")
    if df.index.duplicated().any():
        raise ValueError("Time Index has Duplicates")
    return df
