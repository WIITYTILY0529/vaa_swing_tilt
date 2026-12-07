import pytest

from vaa_swing_tilt.model import xRVCalculator


@pytest.fixture
def calculator_without_data():
    return object.__new__(xRVCalculator)


def test_resolve_vaa_uses_explicit_value(calculator_without_data):
    assert calculator_without_data._resolve_vaa({"vaa": -4.75}) == -4.75


def test_resolve_vaa_uses_pitch_type_and_height(calculator_without_data):
    expected = xRVCalculator.BASE_VAA["FF"] + xRVCalculator.HEIGHT_ADJ["FF"]["high"]
    actual = calculator_without_data._resolve_vaa({"pitch_type": "FF", "ver_loc": "high"})
    assert actual == pytest.approx(expected)


def test_bat_speed_change_penalizes_large_deviation(calculator_without_data):
    assert calculator_without_data._bat_speed_change(10) < calculator_without_data._bat_speed_change(0)
