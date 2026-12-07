"""Vertical approach angle calculation."""

import numpy as np
import pandas as pd


def calculate_vaa(df: pd.DataFrame, y0: float = 50.0, yf: float = 17.0 / 12.0) -> pd.Series:
    """Calculate VAA at the front of home plate from Statcast trajectory fields."""
    vy0 = pd.to_numeric(df["vy0"], errors="coerce").to_numpy(dtype=float)
    ay = pd.to_numeric(df["ay"], errors="coerce").to_numpy(dtype=float)
    vz0 = pd.to_numeric(df["vz0"], errors="coerce").to_numpy(dtype=float)
    az = pd.to_numeric(df["az"], errors="coerce").to_numpy(dtype=float)
    discriminant = vy0**2 - 2 * ay * (y0 - yf)
    vy_final = np.where(discriminant >= 0, -np.sqrt(np.maximum(discriminant, 0)), np.nan)
    time_to_plate = (vy_final - vy0) / ay
    vz_final = vz0 + az * time_to_plate
    return pd.Series(-np.degrees(np.arctan(vz_final / vy_final)), index=df.index, name="vaa")
