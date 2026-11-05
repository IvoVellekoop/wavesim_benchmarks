"""
Real-time 2D scattering demo
============================
Interactive GUI: a point source and circles (2D 'spheres') of a different refractive index can be dragged
around while the field is continuously refined by the Richardson iteration.

Controls
    left-drag source   move the point source (red cross)
    left-drag circle   move the circle
    left-click empty   add a circle
    right-click circle remove the circle

Install the GUI dependencies from the repository root with ``pip install -e ".[gui]"``.
Run with ``python examples/gui_realtime_spheres.py``.
"""

import sys
import time
from concurrent.futures import Future
from threading import Thread
import numpy as np

from common import (
    RealtimeSim,
    choice_box,
    gpu_available,
    wavelength_axis,
    wavelength_colormap,
)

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
            self.window.on_press(*self._pos(ev), ev.button())

        def mouseMoveEvent(self, ev):
            self.window.on_move(*self._pos(ev))

        def mouseReleaseEvent(self, ev):
            self.window.on_release()

    class Window(QtWidgets.QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("WaveSim real-time scattering")
            self.sim: RealtimeSim | None = None
            self.pending = set()
            self.sliders = []
            self.drag = None  # (circle index, offset x, offset y)
            self.drag_source = False
            self.phase = 0.0
            self.level = 0.0  # 0 means: take the color scale from the next frame
            self.iters = 5
            self.fps = 0.0
            self.last_tick = time.perf_counter()

            self.view = View(self)
            self.image = pg.ImageItem()
            self.colormap_key = None
            self.colorbar = pg.ColorBarItem(values=(0, 1), interactive=False, width=15)
            self.outline = pg.PlotDataItem(pen=pg.mkPen("w", width=2), connect="finite")
            self.marker = pg.ScatterPlotItem(size=12, pen=pg.mkPen("k"), brush=pg.mkBrush("r"), symbol="x")
            for item in (self.image, self.outline, self.marker):
                self.view.vb.addItem(item)
            self.colorbar.setImageItem(self.image, insert_in=self.view.plot)

            panel = QtWidgets.QWidget()
            self.form = QtWidgets.QFormLayout(panel)
            self.backend_box = choice_box(
                QtWidgets, ["CPU (NumPy, 128x128)", "GPU (CuPy, 256x256)"], lambda: self.create_sim()
            )
            self.backend_box.setItemEnabled(1, False)
            self.backend_box.setEnabled(False)
            self.form.addRow("Backend", self.backend_box)

            self.s_sphere = self.add_slider("Circle index", 1.0, 2.5, 1.5, "n_sphere")
            self.s_bg = self.add_slider("Background index", 1.0, 2.0, 1.0, "n_bg")
            self.s_radius = self.add_slider("Radius (um)", 0.2, 1.5, 0.5, "radius")
            self.s_wl = self.add_slider("Wavelength (um)", 0.4, 1.0, 0.5, "wavelength")
            reset_params = QtWidgets.QPushButton("Reset parameters to defaults")
            reset_params.clicked.connect(self.reset_defaults)
            self.form.addRow(reset_params)

            self.mode = choice_box(QtWidgets, ["|E|", "Re(E)", "Intensity"])
            self.form.addRow("Display", self.mode)
            self.animate = QtWidgets.QCheckBox("Animate phase")
            self.form.addRow(self.animate)
            reset = QtWidgets.QPushButton("Reset field")
            reset.clicked.connect(lambda: self.sim.reset())
            self.form.addRow(reset)
            clear = QtWidgets.QPushButton("Remove all circles")
            clear.clicked.connect(self.clear_circles)
            self.form.addRow(clear)
            self.status = QtWidgets.QLabel()
            self.form.addRow(self.status)

            central = QtWidgets.QWidget()
            layout = QtWidgets.QHBoxLayout(central)
            layout.addWidget(self.view, stretch=1)
            layout.addWidget(panel)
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

        def add_slider(self, label, lo, hi, value, attr):
            steps = 100
            slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            slider.setRange(0, steps)
            slider.setValue(round((value - lo) / (hi - lo) * steps))
            text = QtWidgets.QLabel(f"{value:.2f}")

            def changed(v):
                x = lo + (hi - lo) * v / steps
                text.setText(f"{x:.2f}")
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
            for slider in self.sliders:
                slider._reset()
                setattr(
                    self.sim, slider._attr, slider._default
                )  # the slider grid does not contain every default exactly
            self.pending.add("rebuild")

        def create_sim(self):
            use_gpu = self.backend_box.currentIndex() == 1
            self.sim = None
            # sim = RealtimeSim(use_gpu, 256 if use_gpu else 128)  # use_gpu, n_pixels
            sim = RealtimeSim(use_gpu, 10 if use_gpu else 5)  # use_gpu, sim_size [trial]
            sim.n_sphere = self.s_sphere._get()
            sim.n_bg = self.s_bg._get()
            sim.radius = self.s_radius._get()
            sim.wavelength = self.s_wl._get()
            sim.rebuild()
            self.sim = sim
            self.view.vb.setRange(xRange=(0, sim.size), yRange=(0, sim.size), padding=0)
            self.view.vb.disableAutoRange()
            self.level = 0.0

        def clear_circles(self):
            self.sim.circles.clear()
            self.drag = None
            self.pending.add("rebuild")

        def hit(self, x_um, y_um):
            for i, (cx, cy) in enumerate(self.sim.circles):
                if (x_um - cx) ** 2 + (y_um - cy) ** 2 <= self.sim.radius**2:
                    return i
            return None

        def hit_source(self, x, y):
            sx, sy = self.sim.source_pixel
            pixel_size = self.sim.pixel_size
            return (x - (sx + 0.5) * pixel_size) ** 2 + (y - (sy + 0.5) * pixel_size) ** 2 <= SOURCE_GRAB**2

        def on_press(self, x, y, button):
            i = self.hit(x, y)
            if button == QtCore.Qt.LeftButton:
                if self.hit_source(x, y):
                    self.drag_source = True
                elif i is None:
                    self.sim.circles.append([x, y])
                    self.pending.add("rebuild")
                else:
                    self.drag = (i, self.sim.circles[i][0] - x, self.sim.circles[i][1] - y)
            elif button == QtCore.Qt.RightButton and i is not None:
                del self.sim.circles[i]
                self.pending.add("rebuild")

        def on_move(self, x, y):
            if self.drag is not None:
                i, ox, oy = self.drag
                self.drag_target = (i, x + ox, y + oy)
                self.pending.add("move")
            elif self.drag_source:
                n = self.sim.n
                pixel_size = self.sim.pixel_size
                self.sim.source_pixel = (
                    min(max(int(x / pixel_size), 0), n - 1),
                    min(max(int(y / pixel_size), 0), n - 1),
                )
                self.pending.add("source")

        def on_release(self):
            self.drag = None
            self.drag_source = False

        def apply_pending(self):
            sim = self.sim
            if "rebuild" in self.pending:
                sim.rebuild()
            elif "move" in self.pending and self.drag is not None:
                sim.move_circle(*self.drag_target)
            if "source" in self.pending:
                sim.set_source(*sim.source_pixel)
            self.pending.clear()

        def tick(self):
            sim = self.sim
            if sim is None:
                return
            self.apply_pending()

            t0 = time.perf_counter()
            residual = sim.step(self.iters)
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
            now = time.perf_counter()
            self.fps = 0.9 * self.fps + 0.1 / max(now - self.last_tick, 1e-6)
            self.last_tick = now
            self.status.setText(f"{self.fps:.0f} fps, {sim.iterations} it, residual {residual:.1e}")

        def update_overlay(self):
            sim = self.sim
            t = np.linspace(0, 2 * np.pi, 64)
            xs, ys = [], []
            for cx, cy in sim.circles:
                xs += list(cx + sim.radius * np.cos(t)) + [np.nan]
                ys += list(cy + sim.radius * np.sin(t)) + [np.nan]
            self.outline.setData(np.array(xs), np.array(ys))
            sx, sy = sim.source_pixel
            self.marker.setData([(sx + 0.5) * sim.pixel_size], [(sy + 0.5) * sim.pixel_size])

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    window = Window()
    window.show()
    QtCore.QTimer.singleShot(0, window.initialize_simulation)
    app.exec()


if __name__ == "__main__":
    run_gui()
