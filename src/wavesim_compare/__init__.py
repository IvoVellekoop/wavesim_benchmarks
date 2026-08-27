import importlib
from . import utilities
from .solver import Solver
from .source import Source

# # , MeepSolver, kWaveSolver, TDMSSolver, MacroMaxSolver, WaveSimSolver
# def try_import(solver_script: str, solver_name: str):
#     """Try importing the Solver class for a solver.

#     If the import fails (usually because the solver is not installed),
#     this function prints a warning and ignores the import
#     """
#     try:
#         importlib.import_module(solver_name, solver_script)
#     except ImportError:
#         print(f"{solver_name} not imported")


# solver_pairs = [[".meep_solver", "MeepSolver"], [".kwave_solver", "kWaveSolver"]]

# for solver_script, solver_name in solver_pairs:
#     try_import(solver_script, solver_name)


try:
    from .meep_solver import MeepSolver
except ImportError:
    print(f"MeepSolver not imported")

try:
    from .kwave_solver import kWaveSolver
except ImportError:
    print(f"kWaveSolver not imported")

try:
    from .kwave_python_solver import kWavePythonSolver
except ImportError:
    print(f"kWavePythonSolver python not imported")

try:
    from .tdms_solver import TDMSSolver
except ImportError:
    print(f"TDMSSolver not imported")

try:
    from .macromax_solver import MacroMaxSolver
except ImportError:
    print(f"MacroMaxSolver not imported")

try:
    from .wavesim_solver import WaveSimSolver
except ImportError:
    print(f"WaveSimSolver not imported")

try:
    from .wavesim_old_solver import WaveSimOldSolver
except ImportError:
    print(f"WaveSimOldSolver not imported")
