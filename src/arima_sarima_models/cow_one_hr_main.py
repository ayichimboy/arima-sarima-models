"""Load Cattle HR sensor Data, transform and clean data and plot preflight and post flight heart recovery for one cow across all four weeks of flight interraction"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

import logging
from datetime import datetime
from xgboost import XGBRegressor

from src.arima_sarima_models.check_errors import *
from src.arima_sarima_models.create_hr_plots import *
from src.arima_sarima_models.data_loader import *

logging.basicConfig(
    level=logging.INFO,
    format="%(ascstime)s| %(message)s | %(levelname)s",
    datefmt="%Y%m%d-%H%S%M",
)
today = datetime.today().strftime("%Y%m%d-%H%M%S")


def main():
    ROOT_DIR = Path(__file__).resolve().parents[2]
    FLIGHTS_DIR = ROOT_DIR / "data_src"
    HR_DIR = ROOT_DIR / "data_src" / "cow_1_weeks"
    FLIGHT_PATHS = ROOT_DIR / "data_src" / "flight_path_circular"
    # file_path = DATA_DIR / "animal_heart_rate.csv"
    plot_folder = ROOT_DIR / "plots_folder"

    csv_files = HR_DIR.glob("*.csv")
    for file in csv_files:
        df = load_data(file)
        df = transform_hr_data(df)
        df = impute_zero_sensor_read(df)

        get_interaction_period
        plot_folder.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    main()
