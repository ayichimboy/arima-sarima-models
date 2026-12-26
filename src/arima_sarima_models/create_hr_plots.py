import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime

today = datetime.today().strftime("%Y%m%d-%H%M%S")


def create_hr_plot(
    df: pd.DataFrame,
    flight_start_relative: int,
    baseline_lower: int,
    baseline_upper: int,
    baseline_hr: int,
    day_time: str,
    folder_name: str,
    today:
):
    """Create and Save Plot of Drone Flight for Each Da"""
    fig, ax = plt.subplots(figsize=(16, 6))

    # Preflight period
    ax.axvspan(
        -60 + flight_start_relative,
        flight_start_relative,
        color="green",
        alpha=0.08,
        label="Preflight",
    )

    # UAV interaction period
    ax.axvspan(
        flight_start_relative, 0, color="orange", alpha=0.25, label="UAV interaction"
    )

    # Postflight period
    ax.axvspan(0, 120, color="blue", alpha=0.08, label="Postflight")

    # Baseline variability
    ax.axhspan(
        baseline_lower,
        baseline_upper,
        color="green",
        alpha=0.15,
        label="Baseline range (P10–P90)",
    )

    # Baseline heart rate
    ax.axhline(
        baseline_hr,
        color="green",
        linestyle="--",
        linewidth=1,
        label=f"Baseline: {baseline_hr:.1f} BPM",
    )

    # Original heart rate series
    ax.plot(
        df["relative_minutes"],
        df["heart_rate_imputed"],
        color="red",
        linewidth=0.8,
        alpha=0.35,
        label="Heart rate (imputed)",
    )

    # Smoothed heart rate
    ax.plot(
        df["relative_minutes"],
        df["hr_rolling"],
        color="blue",
        linewidth=1,
        label="5-minute rolling mean",
    )

    # Start of interaction
    ax.axvline(flight_start_relative, color="black", linestyle="--", linewidth=1)

    # End of interaction
    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    # Postflight assessment intervals
    for minute in [15, 30, 60, 90, 120]:
        ax.axvline(minute, color="gray", linestyle=":", alpha=0.5)
    ax.set_xlim(-60 + flight_start_relative, 120)
    ax.set_xlabel("Minutes relative to end of UAV interaction")
    ax.set_ylabel("Heart Rate (BPM)")
    ax.set_title(
        f"Cow 1 | Day 1 | Heart Rate Response and Recovery",
        fontsize=15,
        fontweight="bold",
    )
    ax.legend(loc="upper right", ncol=2)
    ax.grid(alpha=0.1)
    plt.tight_layout()
    fig.savefig(
        folder_name / f"cow_1_{day_time}_{today}.png", dpi=300, bbox_inches="tight"
    )
