"""
Real-time 2D dielectric cylinder resonances
===========================================
A dielectric cylinder (a disk in 2D) with a draggable point source. Moving the source and tuning the
wavelength excites different resonant (whispering-gallery and cavity) modes, which appear as standing-wave patterns.

Controls
    left-drag source   move the point source (cross)
    lock checkbox      freeze the source position (useful while sweeping the wavelength)

Tips
    Resonances are narrow: use the wavelength scan (energy in the cylinder vs wavelength, source locked) to find
    them, then sweep the slider around the strongest peak.
    Near a resonance convergence slows down; lower loss gives sharper resonances but needs more iterations.

Install the GUI dependencies from the repository root with ``pip install -e ".[gui]"``.
Run with ``python examples/gui_realtime_cavity.py``.
"""

import sys
import time
from concurrent.futures import Future
from threading import Thread
import numpy as np

# shared simulation engine (this directory is on sys.path when run as a script)
from common import (
    RealtimeSim,
    choice_box,
    gpu_available,
    wavelength_axis,
    wavelength_colormap,
)

WL_LO, WL_HI, WL_STEPS = 0.4, 1.0, 1000  # wavelength slider range (um) and number of steps
SOURCE_GRAB = 0.15  # um, distance from the source within which a press grabs it


def run_gui():
    import os

    # silence a harmless Qt warning triggered internally by pyqtgraph/PySide6
    os.environ.setdefault("QT_LOGGING_RULES", "qt.core.qobject.connect=false")
    from PySide6 import QtCore, QtWidgets
    import pyqtgraph as pg

    pg.setConfigOptions(imageAxisOrder="col-major", antialias=True)

    class View(pg.GraphicsLayoutWidget):
        """Plot area that translates mouse events to simulation-pixel coordinates."""

        def __init__(self, window):
            super().__init__()
            self.window = window
            self.setMouseTracking(True)
            self.axes = {side: wavelength_axis(pg, side, self._wavelength) for side in ("bottom", "left")}
            self.plot = self.addPlot(enableMenu=False, axisItems=self.axes)
            self.plot.hideButtons()
            self.vb = self.plot.getViewBox()
            self.vb.setAspectLocked(True)
            self.vb.setMouseEnabled(False, False)
            self.plot.setLabel("bottom", "x (wavelengths)")
            self.plot.setLabel("left", "y (wavelengths)")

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

    class Window(QtWidgets.QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("WaveSim dielectric cylinder resonances")
            self.sim: RealtimeSim | None = None
            self.pending = set()
            self.locked = False
            self.dragging = False
            self.sliders = []
            self.scan_wls = None  # wavelengths of a running scan
            self.scan_e: list[float] = []
            self.scan_iters = 0
            self.was_locked = False
            self.phase = 0.0
            self.level = 0.0  # 0 means: take the color scale from the next frame
            self.iters = 5
            self.fps = 0.0
            self.last_tick = time.perf_counter()

            self.view = View(self)
            self.image = pg.ImageItem()
            self.colormap_key = None
            self.colorbar = pg.ColorBarItem(values=(0, 1), interactive=False, width=15)
            self.outline = pg.PlotDataItem(pen=pg.mkPen("w", width=2))
            self.marker = pg.ScatterPlotItem(size=12, pen=pg.mkPen("k"), symbol="x")
            for item in (self.image, self.outline, self.marker):
                self.view.vb.addItem(item)
            self.colorbar.setImageItem(self.image, insert_in=self.view.plot)

            self.spectrum = self.view.addPlot(row=1, col=0)
            self.spectrum.setLabel("bottom", "Wavelength (µm)")
            self.spectrum.setLabel("left", "Energy in cylinder")
            self.spectrum_curve = self.spectrum.plot(pen=pg.mkPen("c"), symbol="o", symbolSize=5, symbolBrush="c")
            self.wl_line = pg.InfiniteLine(angle=90, pen=pg.mkPen("y", style=QtCore.Qt.DashLine))
            self.spectrum.addItem(self.wl_line)
            self.view.ci.layout.setRowStretchFactor(0, 3)
            self.view.ci.layout.setRowStretchFactor(1, 1)

            self.panel = QtWidgets.QWidget()
            panel = self.panel
            self.form = QtWidgets.QFormLayout(panel)
            self.backend_box = choice_box(
                QtWidgets, ["CPU (NumPy, 128x128)", "GPU (CuPy, 256x256)"], lambda: self.create_sim()
            )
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

            self.mode = choice_box(QtWidgets, ["|E|", "Re(E)", "Intensity"])
            self.form.addRow("Display", self.mode)
            self.animate = QtWidgets.QCheckBox("Animate phase (Re(E) only)")
            self.form.addRow(self.animate)
            self.lock_box = QtWidgets.QCheckBox("Lock source")
            self.lock_box.toggled.connect(self.set_locked)
            self.form.addRow(self.lock_box)
            reset = QtWidgets.QPushButton("Reset field")
            reset.clicked.connect(lambda: self.sim.reset())
            self.form.addRow(reset)
            self.energy = QtWidgets.QLabel()
            self.form.addRow("Energy in cylinder", self.energy)
            self.status = QtWidgets.QLabel()
            self.form.addRow(self.status)

            scan_box = QtWidgets.QGroupBox("Wavelength scan (locks the source)")
            scan_form = QtWidgets.QFormLayout(scan_box)
            self.scan_start = self.add_spin(scan_form, "From (µm)", 0.50)
            self.scan_end = self.add_spin(scan_form, "To (µm)", 0.52)
            self.scan_points = QtWidgets.QSpinBox()
            self.scan_points.setRange(5, 400)
            self.scan_points.setValue(40)
            scan_form.addRow("Points", self.scan_points)
            self.scan_button = QtWidgets.QPushButton("Scan")
            self.scan_button.clicked.connect(self.toggle_scan)
            scan_form.addRow(self.scan_button)

            right = QtWidgets.QVBoxLayout()
            right.addWidget(panel)
            right.addWidget(scan_box)
            right.addStretch(1)

            central = QtWidgets.QWidget()
            layout = QtWidgets.QHBoxLayout(central)
            layout.addWidget(self.view, stretch=1)
            layout.addLayout(right)
            self.setCentralWidget(central)
            self.resize(1100, 750)

            self.status.setText("Checking GPU and preparing simulation...")
            self.timer = QtCore.QTimer(self)
            self.timer.timeout.connect(self.tick)
            self.gpu_probe_future: Future[bool] | None = None
            self.gpu_probe_timer = QtCore.QTimer(self)
            self.gpu_probe_timer.timeout.connect(self.finish_gpu_probe)

        def initialize_simulation(self):
            self.status.setText("Preparing CPU simulation...")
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

        def add_spin(self, form, label, value):
            box = QtWidgets.QDoubleSpinBox()
            box.setRange(WL_LO, WL_HI)
            box.setDecimals(4)
            box.setSingleStep(0.001)
            box.setValue(value)
            form.addRow(label, box)
            return box

        def toggle_scan(self):
            if self.scan_wls is not None:
                self.finish_scan()
                return
            self.scan_wls = np.linspace(self.scan_start.value(), self.scan_end.value(), self.scan_points.value())
            self.scan_e = []
            self.scan_iters = 0
            self.was_locked = self.locked
            self.lock_box.setChecked(True)
            self.panel.setEnabled(False)
            self.scan_button.setText("Stop")
            self.spectrum_curve.setData([], [])
            self.pending.clear()
            self.sim.wavelength = float(self.scan_wls[0])
            self.sim.rebuild()

        def advance_scan(self, residual, energy, used):
            """Records the energy once the field has converged, then moves to the next wavelength."""
            self.scan_iters += used
            if residual > 1e-6 and self.scan_iters < 5000:
                return
            self.scan_e.append(energy)
            n = len(self.scan_e)
            self.spectrum_curve.setData(self.scan_wls[:n], self.scan_e)
            self.scan_button.setText(f"Stop ({n}/{len(self.scan_wls)})")
            if n == len(self.scan_wls):
                self.finish_scan()
                return
            self.sim.wavelength = float(self.scan_wls[n])
            self.sim.rebuild()
            self.scan_iters = 0

        def finish_scan(self):
            wls, energies = self.scan_wls, self.scan_e
            self.scan_wls = None
            self.panel.setEnabled(True)
            self.lock_box.setChecked(self.was_locked)
            self.scan_button.setText("Scan")
            if energies:  # jump to the strongest resonance found
                best = wls[int(np.argmax(energies))]
                self.s_wl.setValue(round((best - WL_LO) / (WL_HI - WL_LO) * WL_STEPS))
                self.sim.wavelength = self.s_wl._get()
                self.pending.add("rebuild")

        def reset_defaults(self):
            """Restores the sliders, the unlocked source and its default position."""
            for slider in self.sliders:
                slider._reset()
            sim = self.sim
            for slider in self.sliders:  # the slider grid does not contain every default exactly
                setattr(sim, slider._attr, slider._default)
            self.lock_box.setChecked(False)
            sim.source_pixel = (sim.n // 2 + int(0.5 * sim.radius / sim.pixel_size), sim.n // 2)
            self.pending.add("rebuild")

        def create_sim(self):
            use_gpu = self.backend_box.currentIndex() == 1
            self.sim = None
            # sim = RealtimeSim(use_gpu, 257 if use_gpu else 129)  # use_gpu, n_pixels
            sim = RealtimeSim(use_gpu, 10 if use_gpu else 5)  # use_gpu, sim_size [trial]
            sim.circles = [[sim.size / 2, sim.size / 2]]
            sim.n_bg = 1.0
            sim.n_sphere = self.s_index._get()
            sim.sphere_loss = self.s_loss._get()
            sim.radius = self.s_radius._get()
            sim.wavelength = self.s_wl._get()
            sim.source_pixel = (sim.n // 2 + int(0.5 * sim.radius / sim.pixel_size), sim.n // 2)
            sim.rebuild()
            self.sim = sim
            self.view.vb.setRange(xRange=(0, sim.size), yRange=(0, sim.size), padding=0)
            self.view.vb.disableAutoRange()
            self.level = 0.0

        def set_locked(self, locked):
            self.locked = locked
            self.dragging = False

        def inside_image(self, px, py):
            return self.sim is not None and 0 <= px < self.sim.size and 0 <= py < self.sim.size

        def on_press(self, px, py):
            if self.locked or self.sim is None:
                return
            sx, sy = self.sim.source_pixel
            pixel_size = self.sim.pixel_size
            if (px - (sx + 0.5) * pixel_size) ** 2 + (py - (sy + 0.5) * pixel_size) ** 2 <= SOURCE_GRAB**2:
                self.dragging = True

        def on_release(self):
            self.dragging = False

        def on_move(self, px, py):
            if self.dragging and not self.locked:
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
            self.pending.clear()

        def tick(self):
            sim = self.sim
            if sim is None:
                return
            self.apply_pending()

            t0 = time.perf_counter()
            used = self.iters
            residual = sim.step(used)
            u = sim.field()
            per_iter = (time.perf_counter() - t0) / self.iters
            self.iters = int(np.clip(0.025 / max(per_iter, 1e-6), 1, 200))

            mode = self.mode.currentIndex()
            if mode == 0:
                img = np.abs(u)
            elif mode == 1:
                if self.animate.isChecked():
                    self.phase = (self.phase + 0.15) % (2 * np.pi)
                img = (u * np.exp(-1j * self.phase)).real
            else:
                img = np.abs(u) ** 2
            peak = float(np.percentile(np.abs(img), 99.5)) + 1e-30
            self.level = max(0.98 * self.level, peak) if self.level > 1e-20 else peak
            lo = -self.level if mode == 1 else 0.0
            key = (round(sim.wavelength, 3), mode == 1)
            if key != self.colormap_key:  # the colors follow the wavelength
                self.colormap_key = key
                self.colorbar.setColorMap(wavelength_colormap(pg, sim.wavelength, signed=mode == 1))
            rect = QtCore.QRectF(0, 0, sim.size, sim.size)  # the view is in micrometers
            self.image.setImage(img.astype(np.float32), levels=(lo, self.level), autoLevels=False, rect=rect)
            self.colorbar.setLevels(values=(lo, self.level))
            for axis in self.view.axes.values():
                axis.refresh()

            self.update_overlay()
            energy = self.update_energy(u)
            self.wl_line.setValue(sim.wavelength)
            if self.scan_wls is not None:
                self.advance_scan(residual, energy, used)
            now = time.perf_counter()
            self.fps = 0.9 * self.fps + 0.1 / max(now - self.last_tick, 1e-6)
            self.last_tick = now
            self.status.setText(f"{self.fps:.0f} fps, {sim.iterations} it, residual {residual:.1e}")

        def update_energy(self, u):
            """Field energy inside the cylinder for a unit source; peaks at resonances."""
            sim = self.sim
            xs = (np.arange(sim.n) + 0.5) * sim.pixel_size
            gx, gy = np.meshgrid(xs, xs, indexing="ij")
            cx, cy = sim.circles[0]
            inside = (gx - cx) ** 2 + (gy - cy) ** 2 <= sim.radius**2
            energy = float(np.sum(np.abs(u[inside]) ** 2))
            self.energy.setText(f"{energy:.3e}")
            return energy

        def update_overlay(self):
            sim = self.sim
            t = np.linspace(0, 2 * np.pi, 128)
            cx, cy = sim.circles[0]
            self.outline.setData(cx + sim.radius * np.cos(t), cy + sim.radius * np.sin(t))
            sx, sy = sim.source_pixel
            self.marker.setData(
                [(sx + 0.5) * sim.pixel_size],
                [(sy + 0.5) * sim.pixel_size],
                brush=pg.mkBrush("y" if self.locked else "r"),
            )

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    window = Window()
    window.show()
    QtCore.QTimer.singleShot(0, window.initialize_simulation)
    app.exec()


if __name__ == "__main__":
    run_gui()
