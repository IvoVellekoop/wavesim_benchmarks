from pathlib import Path

import pytest

from wavesim_benchmarks.utilities.read_log import replace_in_log_file


def _write_wavesimpro_log(path: Path, iterations: int, total_s: float) -> None:
    path.write_text(
        "header\n"
        "grid: shape=(50,10) problem_dim=2 wavelength=3.0 pixel_size=1.0\n"
        "setup: use_gpu=1\n"
        f"finished: iterations={iterations} total_s={total_s}\n",
        encoding="utf-8",
    )


def test_replace_in_log_file_updates_every_group(tmp_path: Path) -> None:
    first = tmp_path / "first.log"
    second = tmp_path / "second.log"
    third = tmp_path / "third.log"
    _write_wavesimpro_log(first, iterations=10, total_s=0.2)
    _write_wavesimpro_log(second, iterations=10, total_s=0.4)
    _write_wavesimpro_log(third, iterations=20, total_s=0.6)

    target = tmp_path / "results.txt"
    original_lines = [
        "Solver WaveSimPro GPU; sim size (50, 10); ppw 3; pixel size 1.000; "
        "Time 8.00 s; Iterations 10; MAE 1.00e-03; RE 2.00e-03; Times [8.0]\n",
        "Solver WaveSimPro GPU; sim size (50, 10); ppw 3; pixel size 1.000; "
        "Time 9.00 s; Iterations 20; MAE 3.00e-03; RE 4.00e-03; Times [9.0]\n",
    ]
    target.write_text("".join(original_lines), encoding="utf-8")

    replace_in_log_file([str(first), str(second), str(third)], str(target))

    lines = target.read_text(encoding="utf-8").splitlines()
    assert "sim size (50, 10);" in lines[0]
    assert "sim size (50, 10);" in lines[1]
    assert "Time 0.30 s; Iterations 10;" in lines[0]
    assert "MAE 1.00e-03; RE 2.00e-03;" in lines[0]
    assert "Times [0.2, 0.4]" in lines[0]
    assert "Time 0.60 s; Iterations 20;" in lines[1]
    assert "MAE 3.00e-03; RE 4.00e-03;" in lines[1]
    assert (tmp_path / "results_backup.txt").read_text(encoding="utf-8") == "".join(original_lines)


def test_replace_in_log_file_matches_rounded_3d_sim_size(tmp_path: Path) -> None:
    source = tmp_path / "wavesimpro.log"
    source.write_text(
        "header\n"
        "grid: shape=(15,9,6) problem_dim=3 wavelength=0.999 pixel_size=0.333\n"
        "setup: use_gpu=1\n"
        "finished: iterations=30 total_s=0.5\n",
        encoding="utf-8",
    )

    target = tmp_path / "results.txt"
    original_line = (
        "Solver WaveSimPro GPU; sim size (5, 3, 2); ppw 3; pixel size 0.333; "
        "Time 8.00 s; Iterations 30; MAE 1.00e-03; RE 2.00e-03; Times [8.0]\n"
    )
    target.write_text(original_line, encoding="utf-8")

    replace_in_log_file([str(source)], str(target))

    updated_line = target.read_text(encoding="utf-8")
    assert "sim size (5, 3, 2);" in updated_line
    assert "Time 0.50 s; Iterations 30;" in updated_line
    assert "MAE 1.00e-03; RE 2.00e-03;" in updated_line


def test_replace_in_log_file_warns_and_continues_for_unmatched_group(
    tmp_path: Path,
) -> None:
    unmatched = tmp_path / "unmatched.log"
    unmatched.write_text(
        "header\n"
        "grid: shape=(20,10) problem_dim=2 wavelength=3.0 pixel_size=1.0\n"
        "setup: use_gpu=1\n"
        "finished: iterations=10 total_s=0.2\n",
        encoding="utf-8",
    )
    matching = tmp_path / "matching.log"
    _write_wavesimpro_log(matching, iterations=10, total_s=0.4)

    target = tmp_path / "results.txt"
    original_line = (
        "Solver WaveSimPro GPU; sim size (50, 10); ppw 3; pixel size 1.000; "
        "Time 8.00 s; Iterations 10; MAE 1.00e-03; RE 2.00e-03; Times [8.0]\n"
    )
    target.write_text(original_line, encoding="utf-8")

    with pytest.warns(UserWarning, match="skipping this group"):
        replace_in_log_file([str(unmatched), str(matching)], str(target))

    updated_line = target.read_text(encoding="utf-8")
    assert "Time 0.40 s; Iterations 10;" in updated_line
    assert "MAE 1.00e-03; RE 2.00e-03;" in updated_line
    assert (tmp_path / "results_backup.txt").read_text(encoding="utf-8") == original_line
