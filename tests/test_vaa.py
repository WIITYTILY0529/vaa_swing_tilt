import numpy as np
import pandas as pd

from vaa_swing_tilt.vaa import calculate_vaa


def test_calculate_vaa_matches_trajectory_formula():
    frame = pd.DataFrame({"vy0": [-130.0], "ay": [30.0], "vz0": [-5.0], "az": [-20.0]})
    actual = calculate_vaa(frame).iloc[0]
    y0, yf = 50.0, 17.0 / 12.0
    vy_final = -np.sqrt(frame.loc[0, "vy0"] ** 2 - 2 * frame.loc[0, "ay"] * (y0 - yf))
    time_to_plate = (vy_final - frame.loc[0, "vy0"]) / frame.loc[0, "ay"]
    vz_final = frame.loc[0, "vz0"] + frame.loc[0, "az"] * time_to_plate
    expected = -np.degrees(np.arctan(vz_final / vy_final))
    assert actual == expected
    assert calculate_vaa(frame).name == "vaa"
