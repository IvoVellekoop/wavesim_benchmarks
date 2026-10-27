import time, cupy
from gui_demos.common import RealtimeSim, PIXEL_SIZE

sim = RealtimeSim(True, 256)
sim.circles = [[sim.size / 2, sim.size / 2]]
sim.n_bg = 1.0
sim.n_sphere = 2.0
sim.sphere_loss = 0.001
sim.radius = 1.5
sim.wavelength = 0.5
sim.source_pixel = (128 + int(0.75 / PIXEL_SIZE), 128)
sim.rebuild()
sim.step(50)
cupy.cuda.Device().synchronize()
t = time.perf_counter()
sim.step(200)
cupy.cuda.Device().synchronize()
print("ms/iter", (time.perf_counter() - t) / 200 * 1e3)
