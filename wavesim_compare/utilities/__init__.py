from . import plotting
from . import utilities
from . import convert_gds_to_stl
from .plotting import plot_computed, plot_computed_and_reference
from .utilities import (
    svmodes,
    create_sphere,
    analytical_solution,
    max_abs_error,
    relative_error,
    normalize,
    get_matscat_solution,
)
from .convert_gds_to_stl import gds_to_stl

um = 1.0e-6
