from . import memory_usage
from . import plotting
from . import read_log
from . import utilities
from .memory_usage import (
    clear_memory,
    get_memory_usage,
    memory_comparison_settings,
    run_iteration,
    target,
)
from .plotting import plot_computed, plot_computed_and_reference, parula_map
from .read_log import read_wavesim_pro_log, average_log_data, replace_in_log_file
from .utilities import (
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


def __getattr__(name):
    # resolved lazily: reading max_memory applies the memory comparison settings (which disable the cuFFT plan cache)
    if name == "max_memory":
        return memory_usage.max_memory
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
