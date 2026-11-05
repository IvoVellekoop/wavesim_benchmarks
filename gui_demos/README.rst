Example gallery
=====================

Real-time WaveSim GUIs
----------------------

The interactive scattering and dielectric-cylinder examples use WaveSim through
the ``wavesim_compare`` solver interface. Install the GUI dependencies from the
repository root:

.. code-block:: console

   pip install -e ".[gui]"

Then run either example from the repository root:

.. code-block:: console

   python gui_demos/spheres.py
   python gui_demos/cavity.py
   python gui_demos/cavity_simple.py
   python gui_demos/cavity_simple.py --meep   # Meep side by side (needs meep, mpi4py and mpirun)
   python gui_demos/cavity_inset.py           # WaveSim on the whole domain, Meep only on a movable box

The examples select the CuPy backend automatically when a compatible CUDA
installation is available and otherwise use the CPU backend.

Grid spacing is selected from points per wavelength using the largest absolute
complex refractive index in the simulation. The targets are configured
independently with ``WAVESIM_TARGET_PPW`` in ``common.py`` (default 8) and
``MEEP_TARGET_PPW`` in ``meep_sim.py`` (default 20). Geometry and source
positions remain in micrometers.

On WSL, the window is opened separately on the Windows desktop via WSLg; it is
not embedded in VS Code. If the window does not appear, check that WSLg is
available and that ``DISPLAY`` or ``WAYLAND_DISPLAY`` is set in the VS Code
Remote - WSL terminal.

Meep takes SUBSTANTIALLY longer to simulate. ``cavity_inset.py`` now solves only a square box with Meep (drawn as a draggable, resizable box in the WaveSim plot; minimum side ``MIN_BOX_WAVELENGTHS`` wavelengths, the pseudo-propagation distance scales with the box). The box must contain the source.