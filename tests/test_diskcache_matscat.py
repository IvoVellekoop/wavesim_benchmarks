from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Lock
from types import SimpleNamespace

import numpy as np
import pytest

diskcache = pytest.importorskip("diskcache")

from wavesim_benchmarks.utilities import utilities


class FakeMatlabEngine:
    def __init__(self) -> None:
        self.calls = 0
        self.failures_remaining = 0
        self.barrier: Barrier | None = None
        self._lock = Lock()

    def genpath(self, path: str) -> str:
        return path

    def addpath(self, path: str) -> None:
        pass

    def calcmie_nf(self, *args):
        with self._lock:
            self.calls += 1
            should_fail = self.failures_remaining > 0
            if should_fail:
                self.failures_remaining -= 1

        if should_fail:
            raise RuntimeError("simulated MatScat failure")

        if self.barrier is not None:
            self.barrier.wait(timeout=10)

        return np.zeros((4, 4, 4, 3), dtype=np.complex64)

    def quit(self) -> None:
        pass


@pytest.fixture
def cached_matscat(tmp_path, monkeypatch):
    engine = FakeMatlabEngine()
    monkeypatch.setattr(utilities, "_initialize_engine", lambda: None)
    monkeypatch.setattr(utilities, "use_engine", "matlab")
    monkeypatch.setattr(utilities, "matlab_engine", SimpleNamespace(start_matlab=lambda: engine))

    with diskcache.Cache(tmp_path / "diskcache") as cache:
        function = cache.memoize()(utilities.get_matscat_solution.__wrapped__)
        yield function, engine


def _arguments(dtype=np.float64):
    coordinates = np.arange(4, dtype=dtype)
    return 1.0, 1.5, 1.0, 0.5, coordinates, coordinates, coordinates


def test_identical_matscat_call_uses_cached_result(cached_matscat) -> None:
    function, engine = cached_matscat

    first = function(*_arguments())
    second = function(*_arguments())

    assert engine.calls == 1
    np.testing.assert_array_equal(first, second)


def test_equivalent_coordinate_values_with_different_dtypes_miss_cache(cached_matscat) -> None:
    function, engine = cached_matscat

    first = function(*_arguments(np.float32))
    second = function(*_arguments(np.float64))

    assert engine.calls == 2
    np.testing.assert_array_equal(first, second)


def test_omitted_and_explicit_default_sphere_argument_are_distinct_keys(cached_matscat) -> None:
    function, engine = cached_matscat
    args = _arguments()

    function(*args)
    function(*args, sphere=True)

    assert engine.calls == 2


def test_positional_and_keyword_arguments_are_distinct_keys(cached_matscat) -> None:
    function, engine = cached_matscat
    args = _arguments()

    function(*args)
    function(*args[:4], x_r=args[4], y_r=args[5], z_r=args[6])

    assert engine.calls == 2


def test_failed_matscat_call_is_retried_instead_of_cached(cached_matscat) -> None:
    function, engine = cached_matscat
    engine.failures_remaining = 1

    with pytest.raises(RuntimeError, match="simulated MatScat failure"):
        function(*_arguments())

    function(*_arguments())
    function(*_arguments())

    assert engine.calls == 2


def test_concurrent_identical_misses_can_compute_twice(cached_matscat) -> None:
    function, engine = cached_matscat
    engine.barrier = Barrier(2)

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda _: function(*_arguments()), range(2)))

    assert engine.calls == 2
    np.testing.assert_array_equal(results[0], results[1])


def test_relative_cache_directory_depends_on_working_directory(tmp_path, monkeypatch) -> None:
    calls = []

    def calculate(value):
        calls.append(value)
        return value

    results = []
    for working_directory in (tmp_path / "first", tmp_path / "second"):
        working_directory.mkdir()
        monkeypatch.chdir(working_directory)
        with diskcache.Cache("cachedir") as cache:
            memoized = cache.memoize()(calculate)
            results.extend((memoized(1), memoized(1)))

    assert results == [1, 1, 1, 1]
    assert calls == [1, 1]
