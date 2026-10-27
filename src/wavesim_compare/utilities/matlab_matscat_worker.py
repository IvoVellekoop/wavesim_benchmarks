"""Isolated MATLAB Engine process for MatScat reference-field calculations."""

import importlib
import json
import sys


def main() -> None:
    sys.path[:] = json.loads(sys.argv[2])
    matlab_engine = importlib.import_module("matlab.engine")
    import numpy as np

    request = json.loads(sys.argv[1])
    coordinates_path, result_path = sys.argv[3:5]
    with np.load(coordinates_path) as coordinates:
        x_r = coordinates["x"]
        y_r = coordinates["y"]
        z_r = coordinates["z"]

    engine = matlab_engine.start_matlab()
    try:
        engine.addpath(engine.genpath("MatScat/"))
        if request["sphere"]:
            result = engine.calcmie_nf(
                request["radius"],
                request["n_material"],
                request["n_background"],
                request["wavelength"],
                x_r,
                y_r,
                z_r,
            )
        else:
            result = engine.calccyl_nf(
                request["radius"],
                request["n_material"],
                request["n_background"],
                request["wavelength"],
                x_r,
                y_r,
                z_r,
            )
        np.save(result_path, np.asarray(result))
    finally:
        engine.quit()


if __name__ == "__main__":
    main()
