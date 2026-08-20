from . import convert_gds_to_stl
from . import memory_usage
from . import plotting
from . import utilities
from .convert_gds_to_stl import gds_to_stl
from .memory_usage import clear_memory, get_memory_usage, memory_comparison_settings, run_single_iteration, target
from .plotting import plot_computed, plot_computed_and_reference, parula_map
from .utilities import (
    svmodes,
    create_sphere,
    create_cylinder,
    create_mie_source,
    analytical_solution,
    analytical_solution_2d,
    analytical_solution_vector,
    max_abs_error,
    relative_error,
    normalize,
    get_matscat_solution,
    save_log,
    results_dict,
)

um = 1.0e-6
