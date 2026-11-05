"""Qt/pyqtgraph widgets shared by the real-time GUIs: a field view with colorbar and cylinder/source overlay.

Import this module only when the GUI starts, so the simulation modules stay importable without Qt.
"""

import os

# silence a harmless Qt warning triggered internally by pyqtgraph/PySide6
os.environ.setdefault("QT_LOGGING_RULES", "qt.core.qobject.connect=false")

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui

from common import wavelength_axis, wavelength_colormap

pg.setConfigOptions(imageAxisOrder="col-major", antialias=True)


class View(pg.GraphicsLayoutWidget):
    """Plot area that translates mouse events to simulation coordinates (micrometers).

    With ``forward_events`` the events that the window does not use (``window.on_press`` returned a falsy value)
    also reach the graphics items, e.g. an ROI added to the view box.
    """

    def __init__(self, window, title, forward_events=False):
        super().__init__()
        self.window = window
        self.forward_events = forward_events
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

    def _pos(self, ev) -> tuple[float, float]:
        p = self.vb.mapSceneToView(self.mapToScene(ev.position().toPoint()))
        return p.x(), p.y()

    def mousePressEvent(self, ev):
        used = ev.button() == QtCore.Qt.LeftButton and self.window.on_press(*self._pos(ev))
        if self.forward_events and not used:
            super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        self.window.on_move(*self._pos(ev))
        if self.forward_events:
            super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev):
        self.window.on_release()
        if self.forward_events:
            super().mouseReleaseEvent(ev)


class FieldPanel:
    """A field view with its colorbar and the cylinder/source overlay.

    ``rect`` is the shown square ``(x0, y0, side)`` in micrometers; it defaults to the whole simulation domain.
    """

    def __init__(self, window, title, forward_events=False):
        self.view = View(window, title, forward_events)
        self.image = pg.ImageItem()
        self.colormap_key = None
        self.level = 0.0  # 0 means: take the color scale from the next frame
        self.colorbar = pg.ColorBarItem(values=(0, 1), interactive=False, width=15)
        self.outline = pg.PlotDataItem(pen=pg.mkPen("w", width=2))
        self.marker = pg.ScatterPlotItem(size=12, pen=pg.mkPen("k"), symbol="x")
        for item in (self.image, self.outline, self.marker):
            self.view.vb.addItem(item)
        self.colorbar.setImageItem(self.image, insert_in=self.view.plot)

    @staticmethod
    def _full_domain(sim, rect):
        return (0.0, 0.0, sim.size) if rect is None else rect

    def show(self, u, mode, phase, sim, rect=None):
        if mode == 0:
            img = np.abs(u)
        else:
            img = (u * np.exp(-1j * phase)).real
        peak = float(np.percentile(np.abs(img), 99.5)) + 1e-30
        self.level = max(0.98 * self.level, peak) if self.level > 1e-20 else peak
        # the field is normalized to the color scale, so the colorbar spans 0..1 (-1..1)
        lo = -1.0 if mode == 1 else 0.0
        img = np.clip(img / self.level, lo, 1.0)
        key = (round(sim.wavelength, 3), mode == 1)
        if key != self.colormap_key:  # the colors follow the wavelength
            self.colormap_key = key
            self.colorbar.setColorMap(wavelength_colormap(pg, sim.wavelength, signed=mode == 1))
        x0, y0, side = self._full_domain(sim, rect)
        self.image.setImage(
            img.astype(np.float32), levels=(lo, 1.0), autoLevels=False, rect=QtCore.QRectF(x0, y0, side, side)
        )
        self.colorbar.setLevels(values=(lo, 1.0))
        for axis in self.view.axes.values():
            axis.refresh()

    def update_overlay(self, sim):
        t = np.linspace(0, 2 * np.pi, 128)
        cx, cy = sim.circles[0]
        self.outline.setData(cx + sim.radius * np.cos(t), cy + sim.radius * np.sin(t))
        sx, sy = sim.source_pixel
        self.marker.setData([(sx + 0.5) * sim.pixel_size], [(sy + 0.5) * sim.pixel_size], brush=pg.mkBrush("r"))

    def reset_view(self, sim, rect=None):
        x0, y0, side = self._full_domain(sim, rect)
        self.view.vb.setRange(xRange=(x0, x0 + side), yRange=(y0, y0 + side), padding=0)
        self.view.vb.disableAutoRange()
        self.level = 0.0
