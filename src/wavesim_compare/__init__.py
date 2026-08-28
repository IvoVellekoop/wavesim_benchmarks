import importlib

from . import utilities
from .solver import Solver
from .source import Source


def import_optional_solver(module_name: str, class_name: str) -> None:
    """Import a solver class, or set it as None when unavailable."""
    try:
        module = importlib.import_module(f".{module_name}", package=__name__)
        globals()[class_name] = getattr(module, class_name)
    except ImportError:
        print(f"{class_name} not imported")
        globals()[class_name] = None


for module_name, class_name in (
    ("meep_solver", "MeepSolver"),
    ("kwave_solver", "kWaveSolver"),
    ("kwave_python_solver", "kWavePythonSolver"),
    ("tdms_solver", "TDMSSolver"),
    ("macromax_solver", "MacroMaxSolver"),
    ("wavesim_solver", "WaveSimSolver"),
    ("wavesim_old_solver", "WaveSimOldSolver"),
):
    import_optional_solver(module_name, class_name)


# Create an empty logs directory if it doesn't exist
import os

if os.path.basename(os.getcwd()) == "examples":
    os.chdir("..")
    os.makedirs("logs", exist_ok=True)
else:
    os.makedirs("logs", exist_ok=True)
