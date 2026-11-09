import pytest
import numpy as np
from preprocessing import preprocess_permittivity


@pytest.mark.parametrize("method", ["staircase", "subpixel_average"])
def test_preprocess_permittivity(method):
    sim_size = 5.0
    pixel_size = 0.5
    n_bg = 1.0
    n_film = 2.0
    film_start = 2.25
    film_end = 3.75

    # Expected output based on manual calculation
    if method == "staircase":
        expected_output = np.array([1.0, 1.0, 1.0, 1.0, 4.0, 4.0, 4.0, 4.0, 1.0, 1.0], dtype=np.float32)
    elif method == "subpixel_average":
        expected_output = np.array([1.0, 1.0, 1.0, 1.0, 2.5, 4.0, 4.0, 2.5, 1.0, 1.0], dtype=np.float32)
    else:
        raise ValueError(f"Unknown method: {method}")

    # Call the preprocess_permittivity function
    output = preprocess_permittivity(method, sim_size, pixel_size, n_bg, n_film, film_start, film_end)

    # Check if the output matches the expected output
    assert np.allclose(output, expected_output), f"Expected {expected_output}, but got {output}"


if __name__ == "__main__":
    test_preprocess_permittivity(method="staircase")
    test_preprocess_permittivity(method="subpixel_average")
    print("All tests passed!")
