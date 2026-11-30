import ast
import shutil
import warnings
from pathlib import Path


def read_wavesim_pro_log(log_file: str) -> dict:
    """Parse simulation parameters and results from a WaveSimPro log.

    Args:
        log_file: Path to the WaveSimPro log file.

    Returns:
        A dictionary containing solver, device, geometry, and run metrics.

    Raises:
        ValueError: If the log does not contain a simulation summary.
    """
    with open(log_file, encoding="utf-8") as f:
        lines = f.readlines()
    use_gpu = int(lines[2].split("use_gpu=")[1][0])
    device_used = "GPU" if use_gpu else "CPU"

    shape_text = lines[1].split("shape=", 1)[1].split(")", 1)[0] + ")"
    shape = ast.literal_eval(shape_text)
    wavelength = float(lines[1].split("wavelength=")[1].strip().split()[0])
    pixel_size = round(float(lines[1].split("pixel_size=")[1].strip().split()[0]), 3)
    ppw = int(wavelength / pixel_size)
    problem_dim = int(lines[1].split("problem_dim=")[1].strip().split()[0])
    sim_size = tuple(round(shape[i] * pixel_size, 1) for i in range(problem_dim))

    summary_line = next(
        (line for line in lines if "total_s=" in line and "iterations=" in line),
        None,
    )
    if summary_line is None:
        raise ValueError(f"Could not find a simulation summary with total_s= and iterations= in {log_file}")

    sim_time = round(float(summary_line.split("total_s=", 1)[1].strip()), 4)
    iterations = int(summary_line.split("iterations=", 1)[1].strip().split()[0])

    log_data = {
        "solver": "WaveSimPro",
        "device": device_used,
        "sim_size": sim_size,
        "ppw": ppw,
        "pixel_size": pixel_size,
        "time": sim_time,
        "iterations": iterations,
    }

    return log_data


def average_log_data(log_files: list[str], background_simulation: bool) -> str:
    """Average run times for WaveSimPro logs with matching simulation parameters.

    Args:
        log_files: Paths to the WaveSimPro log files.
        background_simulation: Whether the logs represent background simulations. In that case, the averaged time is doubled to account for both the main and background simulations.

    Returns:
        Averaged log data in the format used by the comparison logs.

    Raises:
        ValueError: If no logs are given or their simulation parameters differ.
    """
    if not log_files:
        raise ValueError("At least one WaveSimPro log file is required.")

    log_data_list = [read_wavesim_pro_log(log_file) for log_file in log_files]

    sim_params = [
        (
            log_data["sim_size"],
            log_data["ppw"],
            log_data["pixel_size"],
            log_data["iterations"] if not background_simulation else None,
        )
        for log_data in log_data_list
    ]
    if len(set(sim_params)) > 1:
        raise ValueError("Log files contain different simulation parameters. Cannot average.")

    device_used = log_data_list[0]["device"]
    sim_size = log_data_list[0]["sim_size"]
    ppw = log_data_list[0]["ppw"]
    pixel_size = log_data_list[0]["pixel_size"]

    avg_time = sum(log_data["time"] for log_data in log_data_list) / len(log_data_list)
    if background_simulation:
        avg_time *= 2  # if there are background simulations, the time is doubled to account for both the main and background simulations

    iterations = log_data_list[0]["iterations"]
    sim_time_list = [log_data["time"] for log_data in log_data_list]

    formatted_avg_time = f"{avg_time:.2e}" if avg_time < 0.01 else f"{avg_time:.2f}"
    averaged_log_data = (
        f"Solver WaveSimPro {device_used}; sim size {sim_size}; ppw {ppw}; "
        f"pixel size {pixel_size:.3f}; Time {formatted_avg_time} s; "
        f"Iterations {iterations}; Times {sim_time_list} \n"
    )

    return averaged_log_data


def replace_in_log_file(wavesimpro_log: list, original_log_file: str) -> None:
    """Replace matching result rows with averages of WaveSimPro log files.

    If the benchmark has a background simulation (e.f. if ' cylinder' or ' mie' is in the original log file name),
    then the rows match for solver, device, sim_size, ppw, and pixel_size, and most likely have a different number
    of iterations. The time of these background simulations is averaged and added to the time of the main simulation.

    Matching rows retain their original ``MAE`` and ``RE`` values. A backup of
    the original file is created before any changes are written.

    Args:
        wavesimpro_log: Paths to WaveSimPro log files to aggregate.
        original_log_file: Comparison log file to update.

    Raises:
        ValueError: If no input logs are provided or a matching row lacks
            required error metrics.
    """
    if not wavesimpro_log:
        raise ValueError("At least one WaveSimPro log file is required.")

    if "cylinder" in original_log_file or "mie" in original_log_file:
        background_simulation = True
    else:
        background_simulation = False

    grouped_log_files = {}
    for log_file in wavesimpro_log:
        log_data = read_wavesim_pro_log(log_file)
        sim_params = (
            log_data["solver"],
            log_data["device"],
            log_data["sim_size"],
            log_data["ppw"],
            log_data["pixel_size"],
            log_data["iterations"] if not background_simulation else None,
        )
        grouped_log_files.setdefault(sim_params, []).append(log_file)

    with open(original_log_file, "r", encoding="utf-8") as f:
        lines = f.readlines()

    updated_rows = False
    for sim_params, group_log_files in grouped_log_files.items():
        solver, device, sim_size, ppw, pixel_size, iterations = sim_params

        expected_solver_field = f"Solver {solver} {device}"
        matching_index = None
        original_sim_size_field = None
        for index, line in enumerate(lines):
            fields = [field.strip() for field in line.split(";")]
            if not fields or fields[0] != expected_solver_field:
                continue

            sim_size_field = next((field for field in fields if field.startswith("sim size ")), None)
            if sim_size_field is None:
                continue
            parsed_sim_size = ast.literal_eval(sim_size_field.removeprefix("sim size ").strip())
            if not isinstance(parsed_sim_size, (tuple, list)):
                continue
            if tuple(float(value) for value in parsed_sim_size) != tuple(float(value) for value in sim_size):
                continue
            if f"ppw {ppw}" not in fields:
                continue
            if f"pixel size {pixel_size:.3f}" not in fields:
                continue
            if not background_simulation:
                if f"Iterations {iterations}" not in fields:
                    continue

            matching_index = index
            original_sim_size_field = sim_size_field
            break

        if matching_index is None or original_sim_size_field is None:
            warnings.warn(
                f"No matching row found in {original_log_file} for simulation "
                f"parameters {sim_params}; skipping this group.",
                UserWarning,
                stacklevel=2,
            )
            continue

        original_fields = [field.strip() for field in lines[matching_index].split(";")]
        mae = next((field for field in original_fields if field.startswith("MAE ")), None)
        re = next((field for field in original_fields if field.startswith("RE ")), None)
        ppw = next((field for field in original_fields if field.startswith("ppw ")), None)
        iterations = next((field for field in original_fields if field.startswith("Iterations ")), None)
        pixel_size = next((field for field in original_fields if field.startswith("pixel size ")), None)
        if mae is None or re is None:
            raise ValueError(f"Matching row in {original_log_file} must contain both MAE and RE values.")

        averaged_log_data = average_log_data(group_log_files, background_simulation).strip()
        averaged_log_data = averaged_log_data.replace(f"sim size {sim_size}", original_sim_size_field, 1)
        averaged_log_data = averaged_log_data.replace(f"ppw {ppw}", ppw, 1)
        averaged_log_data = averaged_log_data.replace(f"pixel size {pixel_size}", pixel_size, 1)
        if iterations:
            averaged_log_data = averaged_log_data.replace(f"Iterations {iterations}", iterations, 1)
        averaged_log_data = averaged_log_data.replace("; Times ", f"; {mae}; {re}; Times ", 1)
        lines[matching_index] = averaged_log_data + "\n"
        updated_rows = True

    if not updated_rows:
        return

    source_path = Path(original_log_file)
    backup_path = source_path.with_name(f"{source_path.stem}_backup{source_path.suffix}")
    backup_index = 1
    while backup_path.exists():
        backup_path = source_path.with_name(f"{source_path.stem}_backup_{backup_index}{source_path.suffix}")
        backup_index += 1
    shutil.copy2(source_path, backup_path)

    with open(original_log_file, "w", encoding="utf-8") as f:
        f.writelines(lines)
