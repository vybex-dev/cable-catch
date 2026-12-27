import pytest

from sim.config import load_config


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def test_static_hang_numbers_match_spec(cfg):
    """Spec Part 3: about 123 kN per hook and 0.49 m deflection at rest."""
    load = cfg["booster"]["mass_at_capture"] * cfg["world"]["gravity"] / cfg["booster"]["hook_count"]
    assert load == pytest.approx(123e3, rel=0.01)
    assert load / cfg["contact"]["vertical_stiffness"] == pytest.approx(0.49, abs=0.005)


def test_control_step_is_whole_number_of_physics_steps(cfg):
    assert cfg["time"]["physics_rate_hz"] % cfg["time"]["control_rate_hz"] == 0


def test_catch_window_is_about_one_metre(cfg):
    width = cfg["booster"]["hook_tip_radius"] - cfg["booster"]["radius"]
    assert width == pytest.approx(1.0)


def test_presets_get_harder(cfg):
    presets = [cfg["presets"][n] for n in ("calm", "moderate", "rough", "extreme")]
    for key in ("heave", "roll_deg", "pitch_deg", "mean_wind"):
        values = [p[key] for p in presets]
        assert values == sorted(values)


def test_wind_compensation_limits_match_spec(cfg):
    assert cfg["autopilot"]["tilt_limit_deg"] == pytest.approx(10.0)
    assert cfg["presets"]["extreme"]["mean_wind"] == pytest.approx(20.0)
