"""
One-dimensional seawater intrusion demo.

The script solves a transient advection–dispersion equation for salt
concentration in a coastal aquifer using an implicit upwind finite-difference
scheme. A fixed seawater concentration is imposed at the seaward boundary,
while a zero-gradient condition is used at the inland side.

Run the script directly to execute the default scenario:

    python scripts/python/seawater_intrusion_1d.py

Use ``--help`` to see the available command-line options.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import Iterable, List


@dataclass
class IntrusionConfig:
    """Configuration for the 1D intrusion simulation."""

    length_m: float = 1000.0
    num_nodes: int = 101
    total_time_s: float = 15 * 24 * 3600.0
    time_step_s: float = 12 * 3600.0
    velocity_m_per_s: float = 1.2e-6
    dispersion_m2_per_s: float = 5.0e-3
    sea_concentration_kg_per_m3: float = 35.0
    initial_concentration_kg_per_m3: float = 0.0
    interface_fraction: float = 0.5


@dataclass
class IntrusionResult:
    """Stores the intrusion simulation output."""

    x: List[float]
    times: List[float]
    concentrations: List[List[float]]
    interface_positions: List[float]


def _assemble_coefficients(
    n: int, dx: float, dt: float, velocity: float, dispersion: float
) -> tuple[list[float], list[float], list[float]]:
    """Assemble tridiagonal coefficients for implicit upwind discretization."""

    adv_coef = velocity / dx
    diff_coef = dispersion / dx**2

    main = 1.0 / dt + 2.0 * diff_coef + adv_coef
    lower = -diff_coef - adv_coef
    upper = -diff_coef

    a = [0.0] * n  # sub-diagonal
    b = [0.0] * n  # main diagonal
    c = [0.0] * n  # super-diagonal

    b[0] = 1.0

    for i in range(1, n - 1):
        a[i] = lower
        b[i] = main
        c[i] = upper

    b[n - 1] = main
    a[n - 1] = -2.0 * diff_coef - adv_coef

    return a, b, c


def _solve_tridiagonal(a: list[float], b: list[float], c: list[float], d: list[float]) -> list[float]:
    """Solve a tridiagonal system using the Thomas algorithm."""

    n = len(b)
    cp = c.copy()
    dp = d.copy()

    for i in range(1, n):
        m = a[i] / b[i - 1]
        b[i] -= m * cp[i - 1]
        dp[i] -= m * dp[i - 1]

    x = [0.0] * n
    x[-1] = dp[-1] / b[-1]

    for i in range(n - 2, -1, -1):
        x[i] = (dp[i] - cp[i] * x[i + 1]) / b[i]

    return x


def run_intrusion_simulation(config: IntrusionConfig) -> IntrusionResult:
    """Simulate 1D seawater intrusion for the supplied configuration."""

    x = [i * config.length_m / (config.num_nodes - 1) for i in range(config.num_nodes)]
    conc = [config.initial_concentration_kg_per_m3 for _ in range(config.num_nodes)]
    conc[0] = config.sea_concentration_kg_per_m3

    dx = x[1] - x[0]
    n_steps = int(math.ceil(config.total_time_s / config.time_step_s))

    a, b, c = _assemble_coefficients(
        config.num_nodes,
        dx,
        config.time_step_s,
        config.velocity_m_per_s,
        config.dispersion_m2_per_s,
    )

    times = [0.0] * (n_steps + 1)
    history: list[list[float]] = [[value for value in conc]]
    interfaces = [
        find_interface_position(
            x, conc, config.sea_concentration_kg_per_m3, config.interface_fraction
        )
    ]

    for step in range(1, n_steps + 1):
        rhs = [value / config.time_step_s for value in conc]

        seaward_coeff = -(config.dispersion_m2_per_s / dx**2) - (
            config.velocity_m_per_s / dx
        )
        rhs[1] -= seaward_coeff * config.sea_concentration_kg_per_m3
        rhs[0] = config.sea_concentration_kg_per_m3

        conc = _solve_tridiagonal(a.copy(), b.copy(), c.copy(), rhs)

        # Enforce physical bounds to avoid numerical overshoots from the implicit
        # advection–dispersion update.
        conc = [
            min(max(value, 0.0), config.sea_concentration_kg_per_m3) for value in conc
        ]

        times[step] = step * config.time_step_s
        history.append(conc)
        interfaces.append(
            find_interface_position(
                x, conc, config.sea_concentration_kg_per_m3, config.interface_fraction
            )
        )

    return IntrusionResult(x=x, times=times, concentrations=history, interface_positions=interfaces)


def find_interface_position(
    x: List[float], conc: List[float], sea_concentration: float, threshold_fraction: float
) -> float:
    """Estimate the intrusion front as the position reaching ``threshold_fraction``.

    Linear interpolation is used to refine the interface location between
    grid points. ``NaN`` is returned if the threshold is not reached.
    """

    threshold = threshold_fraction * sea_concentration

    for idx, value in enumerate(conc):
        if value >= threshold:
            if idx == 0:
                return x[0]
            prev_value = conc[idx - 1]
            if value == prev_value:
                return x[idx]
            fraction = (threshold - prev_value) / (value - prev_value)
            return x[idx - 1] + fraction * (x[idx] - x[idx - 1])

    return float("nan")


def create_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the CLI interface."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=float, default=IntrusionConfig.length_m, help="Domain length [m].")
    parser.add_argument(
        "--num-nodes", type=int, default=IntrusionConfig.num_nodes, help="Number of spatial nodes."
    )
    parser.add_argument(
        "--total-time",
        type=float,
        default=IntrusionConfig.total_time_s,
        help="Total simulation time [s].",
    )
    parser.add_argument(
        "--time-step",
        type=float,
        default=IntrusionConfig.time_step_s,
        help="Time-step size [s].",
    )
    parser.add_argument(
        "--velocity",
        type=float,
        default=IntrusionConfig.velocity_m_per_s,
        help="Pore water velocity towards inland [m/s].",
    )
    parser.add_argument(
        "--dispersion",
        type=float,
        default=IntrusionConfig.dispersion_m2_per_s,
        help="Hydrodynamic dispersion coefficient [m^2/s].",
    )
    parser.add_argument(
        "--sea-conc",
        type=float,
        default=IntrusionConfig.sea_concentration_kg_per_m3,
        help="Seawater concentration [kg/m^3].",
    )
    parser.add_argument(
        "--initial-conc",
        type=float,
        default=IntrusionConfig.initial_concentration_kg_per_m3,
        help="Initial inland concentration [kg/m^3].",
    )
    parser.add_argument(
        "--interface-fraction",
        type=float,
        default=IntrusionConfig.interface_fraction,
        help="Fraction of seawater concentration used to define the interface.",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        help="Optional path to write a CSV snapshot at the final time step.",
    )
    return parser


def _write_csv(path: str, x: Iterable[float], conc: Iterable[float]) -> None:
    header = "x_m,concentration_kg_per_m3"
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(header + "\n")
        for xi, ci in zip(x, conc):
            handle.write(f"{xi},{ci}\n")


def main(argv: list[str] | None = None) -> None:
    parser = create_parser()
    args = parser.parse_args(argv)

    config = IntrusionConfig(
        length_m=args.length,
        num_nodes=args.num_nodes,
        total_time_s=args.total_time,
        time_step_s=args.time_step,
        velocity_m_per_s=args.velocity,
        dispersion_m2_per_s=args.dispersion,
        sea_concentration_kg_per_m3=args.sea_conc,
        initial_concentration_kg_per_m3=args.initial_conc,
        interface_fraction=args.interface_fraction,
    )

    result = run_intrusion_simulation(config)

    final_interface = result.interface_positions[-1]
    interface_text = (
        f"interface ≈ {final_interface:.2f} m from the coast"
        if math.isfinite(final_interface)
        else "interface not reached"
    )

    summary = (
        f"Simulated {config.total_time_s/3600:.1f} h with {config.num_nodes} nodes. "
        f"Front defined at {config.interface_fraction*100:.0f}% seawater: {interface_text}."
    )
    print(summary)

    if args.output_csv:
        _write_csv(args.output_csv, result.x, result.concentrations[-1])
        print(f"Saved final profile to {args.output_csv}")


if __name__ == "__main__":
    main()
