"""
Shared simulation engine for the real-time GUI examples (gui_realtime_spheres.py, gui_realtime_cavity.py).

Run those scripts directly from the repository root.
"""

import logging
import warnings
import numpy as np

# CuPy finds the CUDA libraries from the pip wheels (cupy-cuda12x[ctk]), so no system CUDA path is needed.
warnings.filterwarnings("ignore", message="CUDA path could not be detected")

from wavesim.iteration import preconditioned_iteration, preconditioner
from wavesim_compare import Source, WaveSimSolver


class _HideGpuCopyWarning(logging.Filter):
    """wavesim warns on every rebuild that the (small) permittivity is copied from NumPy to the GPU; that is expected here."""

    def filter(self, record):
        return "Allocating temporary array on GPU" not in record.getMessage()


logging.getLogger("wavesim.engine.cupyarray").addFilter(_HideGpuCopyWarning())

WAVESIM_TARGET_PPW = 6  # points per wavelength in the highest-index material


def pixel_size_for_ppw(wavelength: float, target_ppw: float, n_bg: complex, n_sphere: complex) -> float:
    """Returns the spacing needed for target_ppw points per wavelength in the highest-index material."""
    max_index = max(abs(complex(n_bg)), abs(complex(n_sphere)))
    if not np.isfinite(wavelength) or wavelength <= 0:
        raise ValueError("wavelength must be finite and positive")
    if not np.isfinite(target_ppw) or target_ppw <= 0:
        raise ValueError("target_ppw must be finite and positive")
    if not np.isfinite(max_index) or max_index <= 0:
        raise ValueError("the refractive indices must have a finite, nonzero magnitude")
    return wavelength / (target_ppw * max_index)


def wavelength_rgb(wavelength_um: float) -> tuple[int, int, int]:
    """Approximate display color (0-255) of a visible wavelength; violet/deep red are used outside 0.38-0.78 um."""
    wl = wavelength_um * 1000.0
    if wl < 440:
        r, g, b = max(0.0, (440 - wl) / 60), 0.0, 1.0
    elif wl < 490:
        r, g, b = 0.0, (wl - 440) / 50, 1.0
    elif wl < 510:
        r, g, b = 0.0, 1.0, (510 - wl) / 20
    elif wl < 580:
        r, g, b = (wl - 510) / 70, 1.0, 0.0
    elif wl < 645:
        r, g, b = 1.0, (645 - wl) / 65, 0.0
    else:
        r, g, b = 1.0, 0.0, 0.0
    fade = 0.3 + 0.7 * np.clip((wl - 380) / 40, 0, 1) if wl < 420 else 1.0
    fade = fade * (0.3 + 0.7 * np.clip((780 - wl) / 80, 0, 1) if wl > 700 else 1.0)
    return tuple(int(round(255 * c * fade)) for c in (r, g, b))


def wavelength_colormap(pg, wavelength_um: float, signed: bool):
    """Black-to-color map in the color of the wavelength. For signed data, black is at zero and negative values use the complementary color."""
    color = np.array(wavelength_rgb(wavelength_um), dtype=np.ubyte)
    if signed:
        return pg.ColorMap([0.0, 0.5, 1.0], [255 - color, (0, 0, 0), color])
    return pg.ColorMap([0.0, 1.0], [(0, 0, 0), color])


def wavelength_axis(pg, orientation, get_wavelength):
    """Creates a pyqtgraph axis that lives in um but shows ticks and labels in units of the wavelength."""

    class WavelengthAxis(pg.AxisItem):
        def __init__(self):
            super().__init__(orientation)
            self.shown_wavelength = None
            self.enableAutoSIPrefix(False)

        def refresh(self):
            """Redraws the ticks if the wavelength has changed."""
            wl = get_wavelength()
            if wl != self.shown_wavelength:
                self.shown_wavelength = wl
                self.picture = None
                self.update()

        def tickValues(self, minVal, maxVal, size):
            wl = get_wavelength()
            return [(s * wl, [v * wl for v in vals]) for s, vals in super().tickValues(minVal / wl, maxVal / wl, size)]

        def tickStrings(self, values, scale, spacing):
            wl = get_wavelength()
            return super().tickStrings([v / wl for v in values], scale, spacing / wl)

    return WavelengthAxis()


def choice_box(QtWidgets, labels, on_change=None):
    """Radio-button replacement for a combo box (popup menus misbehave under WSLg once the window state changes)."""

    class ChoiceBox(QtWidgets.QWidget):
        def __init__(self):
            super().__init__()
            layout = QtWidgets.QVBoxLayout(self)
            layout.setContentsMargins(0, 0, 0, 0)
            self.buttons = [QtWidgets.QRadioButton(label) for label in labels]
            self.buttons[0].setChecked(True)
            for button in self.buttons:
                layout.addWidget(button)
                button.toggled.connect(self._toggled)

        def _toggled(self, checked):
            if checked and on_change is not None:
                on_change()

        def currentIndex(self):
            return next(i for i, b in enumerate(self.buttons) if b.isChecked())

        def setCurrentIndex(self, index):
            self.buttons[index].setChecked(True)

        def setItemEnabled(self, index, enabled):
            self.buttons[index].setEnabled(enabled)

    return ChoiceBox()


def gpu_available() -> bool:
    try:
        import cupy
        import cupyx.scipy.fft as cufft

        # a device count alone is not enough: the cuFFT library may be missing
        cufft.fftn(cupy.zeros((4, 4), dtype=cupy.complex64))
        return True
    except Exception:
        return False


class RealtimeSim:
    """Continuously iterated 2D Helmholtz problem with circles in a homogeneous background.

    Positions and radii are in um. The field is reused between edits when the grid spacing is unchanged.
    """

    def __init__(self, use_gpu: bool, size: float):
        self.use_gpu = use_gpu
        self.size = size
        self.wavelength = 0.5
        self.n_bg = 1.0
        self.n_sphere = 1.5
        self.sphere_loss = 0.0  # imaginary part of the circle's refractive index
        self.pixel_size = pixel_size_for_ppw(
            self.wavelength, WAVESIM_TARGET_PPW, self.n_bg, complex(self.n_sphere, self.sphere_loss)
        )
        self.n = int(round(self.size / self.pixel_size))
        self.radius = 0.5
        self.circles: list[list[float]] = [[0.5 * self.size, 0.5 * self.size]]
        self.source_pixel = (int(round(self.n / 4)), int(round(self.n / 2)))
        self.solver = None
        self.iterations = 0
        self.ppd = 0.1 * self.size / self.wavelength
        self.rebuild()

    def clamp(self, x: float, y: float) -> tuple[float, float]:
        """Keeps a circle away from the absorbing boundary (whose profile depends on the edge values)."""
        lo = self.radius + 2 * self.pixel_size
        hi = self.size - lo
        return float(np.clip(x, lo, hi)), float(np.clip(y, lo, hi))

    def _permittivity(self) -> np.ndarray:
        """Returns the permittivity of the domain."""
        xs = (np.arange(self.n) + 0.5) * self.pixel_size
        gx, gy = np.meshgrid(xs, xs, indexing="ij")
        eps = np.full((self.n, self.n, 1), self.n_bg**2, dtype=np.complex64)
        sphere_eps = (self.n_sphere + 1j * self.sphere_loss) ** 2
        for cx, cy in self.circles:
            eps[((gx - cx) ** 2 + (gy - cy) ** 2 <= self.radius**2), 0] = sphere_eps
        return eps

    def rebuild(self):
        """Constructs a new domain (needed when wavelength, indices or the number of circles change)."""
        previous = None
        if self.solver is not None:
            previous = self.x.gather() * self.domain.post_scale
        source_position = (
            (self.source_pixel[0] + 0.5) * self.pixel_size,
            (self.source_pixel[1] + 0.5) * self.pixel_size,
        )
        previous_pixel_size = self.pixel_size
        self.pixel_size = pixel_size_for_ppw(
            self.wavelength, WAVESIM_TARGET_PPW, self.n_bg, complex(self.n_sphere, self.sphere_loss)
        )
        self.n = int(round(self.size / self.pixel_size))
        self.source_pixel = tuple(
            int(np.clip(round(position / self.pixel_size - 0.5), 0, self.n - 1)) for position in source_position
        )
        self.ppd = 0.1 * self.size / self.wavelength
        resolution_changed = previous_pixel_size != self.pixel_size

        self.circles = [list(self.clamp(*c)) for c in self.circles]
        source = self._make_source(*self.source_pixel)
        self.solver = WaveSimSolver(
            sim_size=(self.size, self.size),
            wavelength=self.wavelength,
            pixel_size=self.pixel_size,
            source=source,
            medium="custom",
            permittivity=self._permittivity(),
            periodic=(False, False, True),
            use_gpu=self.use_gpu,
            wrapping_correction=True,
            pseudo_propagation_distance=self.ppd,
        )
        self.target_iterations = int(np.ceil(self.ppd / self.solver.ppd_per_iter))
        self.domain = self.solver.domain
        self.tmp = self.domain.allocate(None)
        if not resolution_changed and previous is not None and previous.shape == self.domain.full_shape:
            self.x = self.domain.allocate(previous / self.domain.post_scale)
        else:
            self.x = self.domain.allocate(0.0)
        self.source = self.solver.sources
        self.iterations = 0
        self._update_norm()

    def move_circle(self, index: int, x: float, y: float):
        """Moves a circle by overwriting the (already scaled) permittivity in place; keeps the scaling of the domain."""
        self.circles[index] = list(self.clamp(x, y))
        domain = self.domain
        scaled = domain.shift - domain.post_scale * domain.k02 * self._permittivity()
        medium = self.solver.medium
        medium.permittivity[medium.roi_slices] = self.solver.backend.allocate(scaled.astype(np.complex64))
        self._update_norm()

    def _make_source(self, ix: int, iy: int):
        return Source(
            type="point_source",
            position=[(ix + 0.5) * self.pixel_size, (iy + 0.5) * self.pixel_size, 0.0],
        )

    def set_source(self, ix: int, iy: int):
        ix, iy = int(np.clip(ix, 0, self.n - 1)), int(np.clip(iy, 0, self.n - 1))
        self.source_pixel = (ix, iy)
        source = self._make_source(ix, iy)
        self.solver.source = source
        self.source = source.generate_source(
            wavelength=self.wavelength,
            pixel_size=self.pixel_size,
            n_size=self.solver.medium.permittivity.shape,
            roi=self.solver.roi,
            backend=self.solver.backend,
        )
        self.solver.sources = self.source
        self._update_norm()

    def _update_norm(self):
        preconditioner(self.domain, self.source, out=self.tmp)
        self.init_norm = self.tmp.norm_squared()

    def reset(self):
        self.x = self.domain.allocate(0.0)
        self.iterations = 0

    def step(self, n: int) -> float:
        """Runs n iterations and returns the relative residual of the last one."""
        residual = 0.0
        for i in range(n):
            residual = preconditioned_iteration(
                self.domain,
                self.x,
                source=self.source,
                out=self.x,
                tmp=self.tmp,
                alpha=0.9,
                compute_norm2=(i == n - 1),
            )
        self.iterations += n
        return residual / self.init_norm

    def field(self) -> np.ndarray:
        """Field in the region of interest, shape (n, n), first axis is x."""
        u = self.x.gather() * self.domain.post_scale
        return u[*self.solver.roi].reshape(self.n, self.n)
