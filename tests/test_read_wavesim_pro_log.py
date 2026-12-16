from pathlib import Path

from wavesim_benchmarks.utilities.read_log import read_wavesim_pro_log


def test_read_wavesim_pro_log_finds_summary_outside_fixed_line(tmp_path: Path) -> None:
    log_path = tmp_path / "simulation.log"
    lines = [
        "header",
        "shape=(200, 40) wavelength=1.0 pixel_size=0.25 problem_dim=2",
        "use_gpu=1",
        "other log output",
        "iterations=125 total_s=0.48123",
    ]
    log_path.write_text("\n".join(lines), encoding="utf-8")

    result = read_wavesim_pro_log(str(log_path))

    assert result["time"] == 0.4812
    assert result["iterations"] == 125
    assert result["device"] == "GPU"
