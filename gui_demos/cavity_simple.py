"""
Real-time 2D dielectric cylinder resonances
===========================================
A dielectric cylinder (a disk in 2D) with a draggable point source. Moving the source and tuning the
wavelength excites different resonant (whispering-gallery and cavity) modes, which appear as standing-wave patterns.

Controls
    left-drag source   move the point source (cross)

Tip
    Near a resonance convergence slows down; try wavelengths where the pattern lights up inside the cylinder.

Install the GUI dependencies from the repository root with ``pip install -e ".[gui]"``.
Run with ``python examples/gui_realtime_cavity_simple.py``.
"""

import sys
import time
from concurrent.futures import Future
from threading import Thread
import numpy as np

# shared simulation engine (this directory is on sys.path when run as a script)
from meep_sim import MEEP_PROCESSES, MeepClient, meep_grid_size, meep_parameters
from common import (
    RealtimeSim,
    choice_box,
    gpu_available,
)

WL_LO, WL_HI, WL_STEPS = 0.4, 1.0, 1000  # wavelength slider range (um) and number of steps
SOURCE_GRAB = 0.15  # um, distance from the source within which a press grabs it


def make_window_class():
    """Builds the main window class. Qt is imported here so that it is only loaded when the GUI starts."""
    from PySide6 import QtCore, QtWidgets
    from gui_widgets import FieldPanel

    class Window(QtWidgets.QMainWindow):
        def __init__(self, use_meep):
            super().__init__()
            self.setWindowTitle(
                "WaveSim vs Meep: Light scattering by a cylinder"
                if use_meep
                else "WaveSim: Light scattering by a cylinder"
            )
            self.sim: RealtimeSim | None = None
            self.pending = set()
            self.dragging = False
            self.sliders = []
            self.phase = 0.0
            self.iters = 5
            self.solve_time = 0.0  # compute time since the last parameter change
            self.converged_time = None

            self.wave = FieldPanel(self, "WaveSim" if use_meep else "Light scattering by a cylinder")
            self.meep = None
            self.meep_client = None
            self.meep_field = None
            self.meep_seconds = None
            self.meep_stale = True
            if use_meep:
                self.meep = FieldPanel(self, "Meep (FDTD)")
                self.meep_client = MeepClient(MEEP_PROCESSES)

            self.panel = QtWidgets.QWidget()
            panel = self.panel
            self.form = QtWidgets.QFormLayout(panel)
            self.backend_box = choice_box(QtWidgets, ["CPU", "GPU"], lambda: self.create_sim())
            self.backend_box.setItemEnabled(1, False)
            self.backend_box.setEnabled(False)
            self.form.addRow("Backend", self.backend_box)

            self.s_wl = self.add_slider("Wavelength (µm)", WL_LO, WL_HI, 0.5, "wavelength", steps=WL_STEPS, decimals=3)
            self.s_index = self.add_slider("Cylinder index", 1.5, 3.0, 2.0, "n_sphere")
            self.s_loss = self.add_slider("Loss (Im n)", 0.0, 0.02, 0.001, "sphere_loss", steps=200, decimals=4)
            self.s_radius = self.add_slider("Radius (µm)", 0.5, 2.2, 1.5, "radius")
            reset_params = QtWidgets.QPushButton("Reset parameters to defaults")
            reset_params.clicked.connect(self.reset_defaults)
            self.form.addRow(reset_params)

            self.mode = choice_box(QtWidgets, ["|E|", "Re(E) (animated)"])
            self.form.addRow("Display", self.mode)
            reset = QtWidgets.QPushButton("Reset field")
            reset.clicked.connect(self.reset_field)
            self.form.addRow(reset)

            right = QtWidgets.QVBoxLayout()
            right.addWidget(panel)
            right.addStretch(1)

            central = QtWidgets.QWidget()
            layout = QtWidgets.QHBoxLayout(central)
            layout.addWidget(self.wave.view, stretch=1)
            if self.meep is not None:
                layout.addWidget(self.meep.view, stretch=1)
            layout.addLayout(right)
            self.setCentralWidget(central)
            self.resize(1800 if use_meep else 1100, 750)

            self.timer = QtCore.QTimer(self)
            self.timer.timeout.connect(self.tick)
            self.gpu_probe_future: Future[bool] | None = None
            self.gpu_probe_timer = QtCore.QTimer(self)
            self.gpu_probe_timer.timeout.connect(self.finish_gpu_probe)

        def initialize_simulation(self):
            self.create_sim()
            self.timer.start(0)
            self.backend_box.setEnabled(True)

            self.gpu_probe_future = Future()
            future = self.gpu_probe_future
            Thread(target=lambda: future.set_result(gpu_available()), daemon=True).start()
            self.gpu_probe_timer.start(100)

        def finish_gpu_probe(self):
            future = self.gpu_probe_future
            if future is None or not future.done():
                return
            self.gpu_probe_timer.stop()
            if future.result():
                self.backend_box.setItemEnabled(1, True)
                self.backend_box.setCurrentIndex(1)

        def add_slider(self, label, lo, hi, value, attr, steps=100, decimals=2):
            slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            slider.setRange(0, steps)
            slider.setValue(round((value - lo) / (hi - lo) * steps))
            text = QtWidgets.QLabel(f"{value:.{decimals}f}")

            def changed(v):
                x = lo + (hi - lo) * v / steps
                text.setText(f"{x:.{decimals}f}")
                if self.sim is not None:
                    setattr(self.sim, attr, x)
                    self.pending.add("rebuild")

            slider.valueChanged.connect(changed)
            row = QtWidgets.QHBoxLayout()
            row.addWidget(slider)
            row.addWidget(text)
            self.form.addRow(label, row)
            slider._get = lambda: lo + (hi - lo) * slider.value() / steps
            slider._reset = lambda: slider.setValue(round((value - lo) / (hi - lo) * steps))
            slider._attr, slider._default = attr, value
            self.sliders.append(slider)
            return slider

        def reset_defaults(self):
            """Restores the sliders and moves the source back to the center."""
            for slider in self.sliders:
                slider._reset()
            sim = self.sim
            for slider in self.sliders:  # the slider grid does not contain every default exactly
                setattr(sim, slider._attr, slider._default)
            sim.source_pixel = (sim.n // 2, sim.n // 2)
            self.pending.add("rebuild")

        def reset_field(self):
            self.sim.reset()
            self.solve_time, self.converged_time = 0.0, None

        def create_sim(self):
            use_gpu = self.backend_box.currentIndex() == 1
            self.sim = None
            sim = RealtimeSim(use_gpu, 10 if use_gpu else 5)  # use_gpu, sim_size
            sim.circles = [[sim.size / 2, sim.size / 2]]
            sim.n_bg = 1.0
            sim.n_sphere = self.s_index._get()
            sim.sphere_loss = self.s_loss._get()
            sim.radius = self.s_radius._get()
            sim.wavelength = self.s_wl._get()
            sim.source_pixel = (sim.n // 2, sim.n // 2)
            sim.rebuild()
            self.sim = sim
            self.solve_time, self.converged_time = 0.0, None
            self.wave.reset_view(sim)
            if self.meep is not None:
                self.meep.reset_view(sim)
                self.meep_stale = True

        def on_press(self, px, py):
            if self.sim is None:
                return
            sx, sy = self.sim.source_pixel
            pixel_size = self.sim.pixel_size
            if (px - (sx + 0.5) * pixel_size) ** 2 + (py - (sy + 0.5) * pixel_size) ** 2 <= SOURCE_GRAB**2:
                self.dragging = True
                return True

        def on_release(self):
            # attenuate field to some % of its previous value to avoid a large initial residual when the source is moved
            if self.dragging and self.sim is not None:
                self.sim.x = self.sim.domain.allocate(0.4 * self.sim.x.gather())
            self.dragging = False

        def clamp_source(self, ix, iy):
            """Limits a source pixel to the places where the source may be."""
            n = self.sim.n
            return min(max(ix, 0), n - 1), min(max(iy, 0), n - 1)

        def on_move(self, px, py):
            if self.dragging:
                pixel_size = self.sim.pixel_size
                self.sim.source_pixel = self.clamp_source(int(px / pixel_size), int(py / pixel_size))
                self.pending.add("source")

        def apply_pending(self):
            sim = self.sim
            if "rebuild" in self.pending:
                sim.rebuild()
            elif "source" in self.pending:
                sim.set_source(*sim.source_pixel)
            if self.pending:
                self.meep_stale = True
                self.solve_time, self.converged_time = 0.0, None
            self.pending.clear()

        def tick(self):
            sim = self.sim
            if sim is None:
                return
            self.apply_pending()

            t0 = time.perf_counter()
            residual = sim.step(self.iters)
            u = sim.field()
            elapsed = time.perf_counter() - t0
            per_iter = elapsed / self.iters
            if self.converged_time is None:
                self.solve_time += elapsed
                if sim.iterations >= sim.target_iterations:
                    self.converged_time = self.solve_time
            if self.meep is not None:
                solved = self.converged_time is not None
                title = f"WaveSim: solved in {self.converged_time:.2f} s" if solved else "WaveSim: solving..."
                self.wave.view.plot.setTitle(title, size="16pt")
            self.iters = int(np.clip(0.025 / max(per_iter, 1e-6), 1, 200))

            mode = self.mode.currentIndex()
            if mode == 1:
                self.phase = (self.phase + 0.15) % (2 * np.pi)
            self.wave.show(u, mode, self.phase, sim)
            self.wave.update_overlay(sim)
            if self.meep is not None:
                self.update_meep(sim, mode)

        def update_meep(self, sim, mode):
            client = self.meep_client
            if self.meep_stale:  # parameters changed: (re)start a solve with the latest values
                self.meep_stale = False
                client.submit(meep_parameters(sim))
            result = client.poll()
            if result is not None:
                self.meep_field, self.meep_seconds = result
            n_meep = meep_grid_size(sim)
            if self.meep_field is not None and self.meep_field.shape == (n_meep, n_meep):
                self.meep.show(self.meep_field, mode, self.phase, sim)
            self.meep.update_overlay(sim)
            if client.busy:
                text = "Meep: solving..."
            elif self.meep_seconds is not None:
                text = f"Meep: solved in {self.meep_seconds:.2f} s"
            else:
                text = "Meep"
            self.meep.view.plot.setTitle(text, size="16pt")

        def closeEvent(self, ev):
            if self.meep_client is not None:
                self.meep_client.close()
            super().closeEvent(ev)

    return Window


def run_gui(use_meep: bool = True, make_class=make_window_class):
    from PySide6 import QtCore, QtWidgets

    Window = make_class()
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    window = Window(use_meep)
    window.show()
    QtCore.QTimer.singleShot(0, window.initialize_simulation)
    app.exec()


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("QtAgg")
    run_gui(use_meep="--meep" in sys.argv)
