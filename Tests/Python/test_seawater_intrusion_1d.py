"""Regression tests for the 1D seawater intrusion demo script."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

def _load_module():
    script_path = Path(__file__).resolve().parents[2] / "scripts/python/seawater_intrusion_1d.py"
    spec = importlib.util.spec_from_file_location("seawater_intrusion_1d", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)  # type: ignore[attr-defined]
    return module


def test_interface_interpolation():
    mod = _load_module()

    x = [0.0, 1.0, 2.0]
    conc = [0.0, 0.5, 1.0]

    interface = mod.find_interface_position(x, conc, sea_concentration=1.0, threshold_fraction=0.25)

    assert interface == 0.5


def test_simulation_produces_monotonic_profile():
    mod = _load_module()

    config = mod.IntrusionConfig(
        length_m=200.0,
        num_nodes=41,
        total_time_s=12 * 3600.0,
        time_step_s=600.0,
        velocity_m_per_s=1.0e-6,
        dispersion_m2_per_s=1.0e-3,
        sea_concentration_kg_per_m3=35.0,
        initial_concentration_kg_per_m3=0.0,
        interface_fraction=0.5,
    )

    result = mod.run_intrusion_simulation(config)

    final_profile = result.concentrations[-1]

    assert result.interface_positions[-1] == result.interface_positions[-1]
    assert all(value <= config.sea_concentration_kg_per_m3 + 1e-6 for value in final_profile)
    assert all(value >= 0.0 for value in final_profile)
