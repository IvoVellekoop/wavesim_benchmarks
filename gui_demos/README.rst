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

#TODO
* Tried implementing FPS earlier but very low values for Meep. Need to debug and then add. For now, including time for simulation instead.
* Time for WaveSim based on iterations required for ppd = twice through max size of domain. But this is probably not enough for this kind of a simulation. Need to modify.
* Time for Meep similar as above. Confirm what it is now first
* Meep takes SUBSTANTIALLY longer to simulate. Implement suggestion about instead simulating just a small part of the domain that WaveSim is simulating and showing that box in the WaveSim plot (which should be allowed to be moved as well, similar to the source).
* Code needs to be cleaned-up. The current version is really hard to track and understand. Needs to and can be simplified.