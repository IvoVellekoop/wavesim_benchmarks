import os
import importlib

from .parallel import NUM_THREADS

os.environ["OMP_NUM_THREADS"] = str(NUM_THREADS)

from . import utilities
from .solver import Solver
from .source import Source

_SOLVER_MODULES = {
    "MeepSolver": "meep_solver",
    "kWaveSolver": "kwave_solver",
    "kWavePythonSolver": "kwave_python_solver",
    "TDMSSolver": "tdms_solver",
    "MacroMaxSolver": "macromax_solver",
    "WaveSimSolver": "wavesim_solver",
    "WaveSimOldSolver": "wavesim_old_solver",
    "WaveSimProSolver": "wavesimpro_solver",
}
_SOLVER_ERRORS = {"MacroMax": RuntimeError}


def _load_optional_solver(solver_name: str):
    """Import a solver backend and cache its class in this package."""
    class_name = f"{solver_name}Solver"
    module_name = _SOLVER_MODULES[class_name]
    try:
        module = importlib.import_module(f".{module_name}", package=__name__)
        solver = getattr(module, class_name)
    except ImportError:
        print(f"{class_name} not imported")
        solver = None

    globals()[class_name] = solver
    return solver


def import_optional_solver(solver_name: str):
    """Load an optional solver and describe its expected failure mode.

    Args:
        solver_name: Solver name without the ``Solver`` suffix.

    Returns:
        A list containing the solver class (or ``None``), its name, and the
        exception type expected from a failed simulation.
    """
    return [
        _load_optional_solver(solver_name),
        solver_name,
        _SOLVER_ERRORS.get(solver_name, MemoryError),
    ]


def __getattr__(name: str):
    """Load solver classes lazily when accessed as package attributes."""
    module_name = _SOLVER_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return _load_optional_solver(name.removesuffix("Solver"))


# Create an empty logs directory if it doesn't exist
if os.path.basename(os.getcwd()) == "examples":
    os.chdir("..")
    os.makedirs("logs", exist_ok=True)
else:
    os.makedirs("logs", exist_ok=True)
