import numpy as np
import pandas as pd


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create Time Based and other related Features"""

    df["previous_hr"] = df["heart_rate"].shift(1)
    df["hour"] = df.index.hour + df.index.minute / 60 + df.index.seconds / 3600
    hours = df.index.hour + df.index.minute / 60 + df.index.seconds / 3600
    angle = np.pi * 2 * hours / 24
    df["cos_hour"] = np.cos(angle)
    df["sin_hour"] = np.sin(angle)

    hrs_calc = df.index.hour
    df["period"] = np.where((hrs_calc >= 6) & (hrs_calc <= 17), "day", "night")
    df["day"] = (df["period"] == "day").astype(int)
    df["night"] = (df["period"] == "night").astype(int)

    return df
