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
    WAVESIM_TARGET_PPW,
    choice_box,
    gpu_available,
    wavelength_axis,
    wavelength_colormap,
)

WL_LO, WL_HI, WL_STEPS = 0.4, 1.0, 1000  # wavelength slider range (um) and number of steps
# CONVERGED = 1e-4  # relative residual below which WaveSim counts as converged
SOURCE_GRAB = 0.15  # um, distance from the source within which a press grabs it


def run_gui(use_meep: bool = True):
    import os

    # silence a harmless Qt warning triggered internally by pyqtgraph/PySide6
    os.environ.setdefault("QT_LOGGING_RULES", "qt.core.qobject.connect=false")
    from PySide6 import QtCore, QtGui, QtWidgets
    import pyqtgraph as pg

    pg.setConfigOptions(imageAxisOrder="col-major", antialias=True)

    class View(pg.GraphicsLayoutWidget):
        """Plot area that translates mouse events to simulation-pixel coordinates."""

        def __init__(self, window, title):
            super().__init__()
            self.window = window
            self.setMouseTracking(True)
            self.axes = {side: wavelength_axis(pg, side, self._wavelength) for side in ("bottom", "left")}
            self.plot = self.addPlot(enableMenu=False, axisItems=self.axes)
            self.plot.hideButtons()
            self.vb = self.plot.getViewBox()
            self.vb.setAspectLocked(True)
            self.vb.setMouseEnabled(False, False)
            label_style = {"font-size": "13pt", "color": "#969696"}
            self.plot.setTitle(title, size="16pt")
            self.plot.setLabel("bottom", "x (wavelengths)", **label_style)
            self.plot.setLabel("left", "y (wavelengths)", **label_style)
            font = QtGui.QFont()
            font.setPointSize(11)
            for axis in self.axes.values():
                axis.setTickFont(font)

        def _wavelength(self):
            sim = getattr(self.window, "sim", None)
            return sim.wavelength if sim is not None else 0.5

        def resizeEvent(self, ev):
            super().resizeEvent(ev)
            if not hasattr(self, "plot"):  # resize events can arrive during construction
                return
            self.plot.setMaximumSize(16777215, 16777215)
            QtCore.QTimer.singleShot(0, self._fit_square)

        def _fit_square(self, tries=3):
            """Shrinks the plot until its view box is square, so the axes span exactly the image."""
            self.ci.layout.activate()
            w, h = self.vb.width(), self.vb.height()
            if w > h:
                self.plot.setMaximumWidth(self.plot.width() - (w - h))
            elif h > w:
                self.plot.setMaximumHeight(self.plot.height() - (h - w))
            self.ci.layout.setAlignment(self.plot, QtCore.Qt.AlignCenter)
            self.vb.setRange(xRange=self.vb.targetRange()[0], yRange=self.vb.targetRange()[1], padding=0)
            if tries > 1 and abs(w - h) > 0.5:  # the first layout pass may not have settled yet
                QtCore.QTimer.singleShot(50, lambda: self._fit_square(tries - 1))

        def _pos(self, ev) -> tuple[float, float]:  # in micrometers
            p = self.vb.mapSceneToView(self.mapToScene(ev.position().toPoint()))
            return p.x(), p.y()

        def mousePressEvent(self, ev):
            if ev.button() == QtCore.Qt.LeftButton:
                self.window.on_press(*self._pos(ev))

        def mouseMoveEvent(self, ev):
            self.window.on_move(*self._pos(ev))

        def mouseReleaseEvent(self, ev):
            self.window.on_release()

    class FieldPanel:
        """A field view with its colorbar and the cylinder/source overlay."""

        def __init__(self, window, title):
            self.view = View(window, title)
            self.image = pg.ImageItem()
            self.colormap_key = None
            self.level = 0.0  # 0 means: take the color scale from the next frame
            self.colorbar = pg.ColorBarItem(values=(0, 1), interactive=False, width=15)
            self.outline = pg.PlotDataItem(pen=pg.mkPen("w", width=2))
            self.marker = pg.ScatterPlotItem(size=12, pen=pg.mkPen("k"), symbol="x")
            for item in (self.image, self.outline, self.marker):
                self.view.vb.addItem(item)
            self.colorbar.setImageItem(self.image, insert_in=self.view.plot)

        def show(self, u, mode, phase, sim):
            if mode == 0:
                img = np.abs(u)
            else:
                img = (u * np.exp(-1j * phase)).real
            peak = float(np.percentile(np.abs(img), 99.5)) + 1e-30
            self.level = max(0.98 * self.level, peak) if self.level > 1e-20 else peak
            lo = (
                -1.0 if mode == 1 else 0.0
            )  # the field is normalized to the color scale, so the colorbar spans 0..1 (-1..1)
            img = np.clip(img / self.level, lo, 1.0)
            key = (round(sim.wavelength, 3), mode == 1)
            if key != self.colormap_key:  # the colors follow the wavelength
                self.colormap_key = key
                self.colorbar.setColorMap(wavelength_colormap(pg, sim.wavelength, signed=mode == 1))
            rect = QtCore.QRectF(0, 0, sim.size, sim.size)  # the view is in micrometers
            self.image.setImage(img.astype(np.float32), levels=(lo, 1.0), autoLevels=False, rect=rect)
            self.colorbar.setLevels(values=(lo, 1.0))
            for axis in self.view.axes.values():
                axis.refresh()

        def update_overlay(self, sim, pixel_size):
            t = np.linspace(0, 2 * np.pi, 128)
            cx, cy = sim.circles[0]
            self.outline.setData(cx + sim.radius * np.cos(t), cy + sim.radius * np.sin(t))
            sx, sy = sim.source_pixel
            self.marker.setData([(sx + 0.5) * pixel_size], [(sy + 0.5) * pixel_size], brush=pg.mkBrush("r"))

        def reset_view(self, sim):
            self.view.vb.setRange(xRange=(0, sim.size), yRange=(0, sim.size), padding=0)
            self.view.vb.disableAutoRange()
            self.level = 0.0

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
            self.fps = 0.0
            self.last_tick = time.perf_counter()
            self.solve_time = 0.0  # compute time since the last parameter change
            self.converged_time = None

            self.wave = FieldPanel(self, "WaveSim" if use_meep else "Light scattering by a cylinder")
            self.meep = None
            self.meep_client = None
            self.meep_field = None
            self.meep_seconds = None
            self.meep_stale = True
            if use_meep:
                self.meep_fps = 0.0
                self.meep_last_tick = time.perf_counter()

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

        def inside_image(self, px, py):
            return self.sim is not None and 0 <= px < self.sim.size and 0 <= py < self.sim.size

        def on_press(self, px, py):
            if self.sim is None:
                return
            sx, sy = self.sim.source_pixel
            pixel_size = self.sim.pixel_size
            if (px - (sx + 0.5) * pixel_size) ** 2 + (py - (sy + 0.5) * pixel_size) ** 2 <= SOURCE_GRAB**2:
                self.dragging = True

        def on_release(self):
            # attenuate field to some % of its previous value to avoid a large initial residual when the source is moved
            if self.dragging and self.sim is not None:
                self.sim.x = self.sim.domain.allocate(0.4 * self.sim.x.gather())
            self.dragging = False

        def on_move(self, px, py):
            if self.dragging:
                n = self.sim.n
                pixel_size = self.sim.pixel_size
                self.sim.source_pixel = (
                    min(max(int(px / pixel_size), 0), n - 1),
                    min(max(int(py / pixel_size), 0), n - 1),
                )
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
                    # if residual < CONVERGED:
                    self.converged_time = self.solve_time
            title = "WaveSim: solving..." if self.converged_time is None else f"WaveSim: {self.converged_time:.2f} s"
            # title = "WaveSim"
            # now = time.perf_counter()
            # self.fps = 0.9 * self.fps + 0.1 / max(now - self.last_tick, 1e-6)
            # self.last_tick = now
            # title = f"WaveSim ({self.fps:.0f} FPS)"
            if self.meep is not None:
                self.wave.view.plot.setTitle(title, size="16pt")
            self.iters = int(np.clip(0.025 / max(per_iter, 1e-6), 1, 200))

            mode = self.mode.currentIndex()
            if mode == 1:
                self.phase = (self.phase + 0.15) % (2 * np.pi)
            self.wave.show(u, mode, self.phase, sim)
            self.wave.update_overlay(sim, pixel_size=sim.pixel_size)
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
            self.meep.update_overlay(sim, pixel_size=sim.pixel_size)
            if client.busy:
                text = "Meep: solving..."
            else:
                text = f"Meep: {self.meep_seconds:.2f} s" if self.meep_seconds is not None else "Meep"
            #     # text = f"Meep: {self.meep_seconds:.2f} s" if self.meep_seconds is not None else "Meep"
            #     # text = "Meep"

            # if client.busy:
            #     text = "Meep: solving..."
            # else:

            # now = time.perf_counter()
            # self.meep_fps = 0.9 * self.meep_fps + 0.1 / max(now - self.meep_last_tick, 1e-6)
            # self.meep_last_tick = now
            # text = f"Meep (FDTD) ({self.meep_fps:.0f} FPS)"

            self.meep.view.plot.setTitle(text, size="16pt")

        def closeEvent(self, ev):
            if self.meep_client is not None:
                self.meep_client.close()
            super().closeEvent(ev)

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    window = Window(use_meep)
    window.show()
    QtCore.QTimer.singleShot(0, window.initialize_simulation)
    app.exec()


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("QtAgg")
    run_gui(use_meep="--meep" in sys.argv)
