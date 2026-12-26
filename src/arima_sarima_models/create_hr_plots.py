import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime
from pathlib import Path


def create_hr_plot(
    df: pd.DataFrame,
    flight_start_relative: float,
    baseline_lower: float,
    baseline_upper: float,
    baseline_hr: float,
    day_time: str,
    folder_name: Path,
    today: str,
    *,
    preflight_minutes: int = 60,
    postflight_minutes: int = 120,
    rolling_window: str = "5min",
    y_limits: tuple[float, float] | None = None,
) -> Path:
    """Create and save a separate recovery plot for each interaction."""
    fig, ax = plt.subplots(figsize=(16, 6))

    # Preflight period
    ax.axvspan(
        -preflight_minutes + flight_start_relative,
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
    ax.axvspan(0, postflight_minutes, color="blue", alpha=0.08, label="Postflight")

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
        label=f"{rolling_window} rolling mean",
    )

    # Start of interaction
    ax.axvline(flight_start_relative, color="black", linestyle="--", linewidth=1)

    # End of interaction
    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    # Postflight assessment intervals
    for minute in [15, 30, 60, 90, 120]:
        if minute <= postflight_minutes:
            ax.axvline(minute, color="gray", linestyle=":", alpha=0.5)
    ax.set_xlim(-preflight_minutes + flight_start_relative, postflight_minutes)
    ax.set_xlabel("Minutes relative to end of UAV interaction")
    ax.set_ylabel("Heart Rate (BPM)")
    ax.set_title(
        f"Cow 1 | {day_time} | Heart Rate Response and Recovery",
        fontsize=15,
        fontweight="bold",
    )
    if y_limits is not None:
        ax.set_ylim(*y_limits)
    ax.legend(loc="upper right", ncol=2)
    ax.grid(alpha=0.1)
    plt.tight_layout()
    folder_name = Path(folder_name)
    folder_name.mkdir(parents=True, exist_ok=True)
    safe_label = day_time.replace(" ", "_").replace(":", "-").replace("|", "_")
    output = folder_name / f"cow_1_{safe_label}_{today}.png"
    try:
        fig.savefig(output, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)
    return output
