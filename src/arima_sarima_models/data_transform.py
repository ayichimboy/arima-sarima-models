import pandas as pd
from xgboost import XGBRegressor
from src.arima_sarima_models.check_errors import error_checks_index
import logging


def transform_hr_data(df: pd.DataFrame) -> pd.DataFrame:
    """Cleaning and transforming animal heart rate data"""
    df = pd.DataFrame()
    start_date = pd.to_datetime(
        df["Date"][0] + " " + df["Start time"][0], format="%d-%m-%Y %H:%M:%S"
    )
    new_data["timestamp"] = pd.to_timedelta(df["Sport"].iloc[2:]) + start_date
    new_data["heart_rate"] = pd.to_numeric(df["Date"].iloc[2:], errors="coerce")
    new_data = new_data.set_index("timestamp").sort_index()

    new_data = error_checks_index(new_data)
    logging.info("Error Checks Completed")
    return new_data


def impute_zero_sensor_read(
    df: pd.DataFrame, n_estimators: int = 42, random_state: int = 42
) -> pd.DataFrame:
    """Apply XGBoost to fill zero sensor reading"""
    x_nonzero = df[df["heart_rate"] > 0].copy()
    model = XGBRegressor(n_estimators=n_estimators, random_state=random_state)
    xtrain = x_nonzero.drop(columns=["heart_rate"])
    ytrain = x_nonzero["heart_rate"]

    model.fit(xtrain, ytrain)

    mask = df["heart_rate"] <= 0
    df["heart_rate_imputed"] = df["heart_rate"].astype(float)
    df.loc[mask, "heart_rate_imputed"] = model.predict(df.loc[mask, xtrain.columns])

    return df
