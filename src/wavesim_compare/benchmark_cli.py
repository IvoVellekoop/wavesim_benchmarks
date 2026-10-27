"""Command-line launcher for the repository's comparison benchmarks."""

import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SCENARIOS = {
    "scalar-1d": (
        "examples/scalar_freespace_1d.py",
        ("Meep", "kWave", "kWavePython", "MacroMax", "WaveSim", "WaveSimPro"),
    ),
    "scalar-2d": (
        "examples/scalar_freespace_2d.py",
        ("Meep", "kWave", "kWavePython", "MacroMax", "WaveSim", "WaveSimPro"),
    ),
    "cylinder": (
        "examples/scalar_cylinder.py",
        ("Meep", "kWave", "kWavePython", "MacroMax", "WaveSim", "WaveSimPro"),
    ),
    "vector-3d": ("examples/vector_freespace.py", ("Meep", "TDMS", "MacroMax", "WaveSim", "WaveSimPro")),
    "sphere": ("examples/vector_mie.py", ("Meep", "TDMS", "MacroMax", "WaveSim", "WaveSimPro")),
}


@lru_cache(maxsize=None)
def _solver_available(solver_name: str) -> bool:
    """Check optional backend imports outside this process to contain native crashes."""
    import_code = (
        "import json, sys; "
        "sys.path[:] = json.loads(sys.argv[1]); "
        "from wavesim_compare import import_optional_solver; "
        "raise SystemExit(0 if import_optional_solver(sys.argv[2])[0] is not None else 1)"
    )
    result = subprocess.run(
        [sys.executable, "-c", import_code, json.dumps(sys.path), solver_name],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode == 0:
        return True

    print(
        f"Warning: {solver_name} backend import failed in an isolated process "
        f"(exit status {result.returncode}); treating it as unavailable.",
        file=sys.stderr,
    )
    details = result.stderr.strip() or result.stdout.strip()
    if details:
        print(details, file=sys.stderr)
    return False


def _available_solvers(solver_names: tuple[str, ...]) -> list[str]:
    return [name for name in solver_names if _solver_available(name)]


def _positive_integer(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _repository_root() -> Path:
    for candidate in (ROOT, Path.cwd()):
        if (candidate / "pyproject.toml").is_file() and (candidate / "examples").is_dir():
            return candidate
    return ROOT


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wavesim-compare",
        description="Choose and run one of the solver comparison benchmarks.",
    )
    parser.add_argument("scenario", nargs="?", choices=tuple(SCENARIOS))
    parser.add_argument("--list", action="store_true", help="list scenarios and detected solver backends")
    parser.add_argument(
        "--mode",
        choices=("accuracy", "memory"),
        default="accuracy",
        help="compare accuracy and time, or measure memory (default: accuracy)",
    )
    parser.add_argument(
        "--solver",
        action="append",
        help="run only this solver; repeat the option to select multiple solvers",
    )
    parser.add_argument(
        "--ppw",
        nargs="+",
        type=_positive_integer,
        help="test only these points-per-wavelength values (for example: --ppw 5 10)",
    )
    return parser


def main() -> int:
    """Run the selected benchmark or list available scenarios and solvers."""
    parser = _parser()
    args = parser.parse_args()
    if args.list:
        for scenario, (_, solvers) in SCENARIOS.items():
            available = _available_solvers(solvers)
            print(f"{scenario}: {', '.join(available) if available else 'no solver backends detected'}")
        return 0
    if args.scenario is None:
        parser.error("choose a scenario or use --list")

    script, scenario_solvers = SCENARIOS[args.scenario]
    available = _available_solvers(scenario_solvers)
    selected = list(dict.fromkeys(args.solver or available))
    unsupported = set(selected) - set(scenario_solvers)
    if unsupported:
        parser.error(f"solver(s) not supported by {args.scenario}: {', '.join(sorted(unsupported))}")
    unavailable = set(selected) - set(available)
    if unavailable:
        parser.error(f"solver(s) not detected in this environment: {', '.join(sorted(unavailable))}")
    if not selected:
        parser.error("no compatible solver backends detected; install a benchmark extra and try again")

    root = _repository_root()
    script_path = root / script
    if not script_path.is_file():
        parser.error(f"benchmark script not found at {script_path}; run this command from a source checkout")

    environment = os.environ.copy()
    environment["WAVESIM_COMPARE_MEMORY"] = str(args.mode == "memory").lower()
    environment["WAVESIM_COMPARE_SOLVERS"] = ",".join(selected)
    if args.ppw:
        environment["WAVESIM_COMPARE_PPWS"] = ",".join(map(str, args.ppw))
    else:
        environment.pop("WAVESIM_COMPARE_PPWS", None)

    print(
        f"Running {args.scenario} in {args.mode} mode with: {', '.join(selected)}",
        flush=True,
    )
    result = subprocess.run([sys.executable, str(script_path)], cwd=root, env=environment, check=False)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
