"""
Real-time 2D dielectric cylinder resonances: WaveSim on the whole domain, Meep on a movable box
==============================================================================================
Same problem as ``cavity_simple.py``, but Meep (which is much slower) only solves a square part of the domain, shown
as a box in the WaveSim plot. The right panel shows the field inside that box. Where WaveSim and Meep both describe
the box interior they should agree; near the box edges Meep absorbs, so they can differ there.

Controls
    left-drag source        move the point source (cross); it stays inside the box
    left-drag box           move the Meep box; it keeps containing the source
    left-drag box corner    resize the box (it stays square, at least ``MIN_BOX_WAVELENGTHS`` wavelengths wide)

Meep starts a new solve when the box is released or a parameter changes.

Run with ``python gui_demos/cavity_inset.py`` (needs meep, mpi4py and mpirun).
"""

import math

from cavity_simple import make_window_class, run_gui
from meep_sim import meep_parameters

MIN_BOX_WAVELENGTHS = 2  # smallest side of the Meep box
DEFAULT_BOX_FRACTION = 0.4  # side of the initial Meep box relative to the simulated domain


def make_inset_window_class():
    from PySide6 import QtCore
    import pyqtgraph as pg

    class InsetWindow(make_window_class()):
        def __init__(self, use_meep=True):
            super().__init__(True)
            self.setWindowTitle("WaveSim vs Meep (box): Light scattering by a cylinder")
            self.meep.view.plot.setTitle("Meep (box)", size="16pt")
            self.wave.view.forward_events = True  # so that the box can be dragged
            self.meep_box = None  # the square (x0, y0, side) that the shown Meep field belongs to
            self.constraining = False

            self.roi = pg.ROI((0, 0), (1, 1), pen=pg.mkPen("y", width=2), handlePen=pg.mkPen("y", width=2))
            for pos, center in (([1, 1], [0, 0]), ([0, 0], [1, 1]), ([1, 0], [0, 1]), ([0, 1], [1, 0])):
                self.roi.addScaleHandle(pos, center)  # corner handles keep the box square
            self.roi.setZValue(10)
            self.roi.sigRegionChanged.connect(self.constrain_box)
            self.roi.sigRegionChangeFinished.connect(self.box_released)
            self.wave.view.vb.addItem(self.roi)

        @property
        def box(self) -> tuple[float, float, float]:
            """The Meep box (x0, y0, side) in um."""
            pos, size = self.roi.pos(), self.roi.size()
            return pos.x(), pos.y(), size.x()

        def source_position(self) -> tuple[float, float]:
            sx, sy = self.sim.source_pixel
            return (sx + 0.5) * self.sim.pixel_size, (sy + 0.5) * self.sim.pixel_size

        def set_box(self, x0, y0, side):
            self.constraining = True
            try:
                self.roi.setSize((side, side), update=False, finish=False)
                self.roi.setPos((x0, y0), finish=False)
            finally:
                self.constraining = False

        def constrain_box(self, *_):
            """Keeps the box inside the domain, large enough, and around the source."""
            if self.constraining or self.sim is None:
                return
            sim = self.sim
            x0, y0, side = self.box
            side = min(max(side, MIN_BOX_WAVELENGTHS * sim.wavelength), sim.size)
            sx, sy = self.source_position()
            x0 = min(max(x0, sx - side, 0.0), min(sx, sim.size - side))
            y0 = min(max(y0, sy - side, 0.0), min(sy, sim.size - side))
            if max(abs(a - b) for a, b in zip((x0, y0, side), self.box)) > 1e-9:
                self.set_box(x0, y0, side)

        def box_released(self):
            self.meep_stale = True  # solve only once the user lets go of the box

        def create_sim(self):
            super().create_sim()
            sim = self.sim
            self.roi.maxBounds = QtCore.QRectF(0, 0, sim.size, sim.size)
            side = max(DEFAULT_BOX_FRACTION * sim.size, MIN_BOX_WAVELENGTHS * sim.wavelength)
            sx, sy = self.source_position()
            self.set_box(sx - side / 2, sy - side / 2, side)
            self.constrain_box()
            self.meep_field, self.meep_box = None, None
            self.meep.reset_view(sim, self.box)

        def clamp_source(self, ix, iy):
            x0, y0, side = self.box
            pixel_size = self.sim.pixel_size
            # the pixel centers (i + 0.5) * pixel_size that lie inside the box
            ix = min(max(ix, math.ceil(x0 / pixel_size - 0.5)), math.floor((x0 + side) / pixel_size - 0.5))
            iy = min(max(iy, math.ceil(y0 / pixel_size - 0.5)), math.floor((y0 + side) / pixel_size - 0.5))
            return super().clamp_source(ix, iy)

        def apply_pending(self):
            changed = bool(self.pending)
            super().apply_pending()
            if changed:  # the wavelength sets the smallest box, a rebuild can move the source
                self.constrain_box()

        def update_meep(self, sim, mode):
            client = self.meep_client
            if self.meep_stale:  # the box or the parameters changed: (re)start a solve with the latest values
                self.meep_stale = False
                client.submit(meep_parameters(sim, self.box))
            result = client.poll()
            if result is not None:
                self.meep_field, self.meep_seconds = result
                box = tuple(client.result_params["box"])
                if box != self.meep_box:
                    self.meep_box = box
                    self.meep.reset_view(sim, box)
            if self.meep_field is not None:
                self.meep.show(self.meep_field, mode, self.phase, sim, rect=self.meep_box)
            self.meep.update_overlay(sim)
            if client.busy:
                text = "Meep (box): solving..."
            elif self.meep_seconds is not None:
                text = f"Meep (box): solved in {self.meep_seconds:.2f} s"
            else:
                text = "Meep (box)"
            self.meep.view.plot.setTitle(text, size="16pt")

    return InsetWindow


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("QtAgg")
    run_gui(make_class=make_inset_window_class)
