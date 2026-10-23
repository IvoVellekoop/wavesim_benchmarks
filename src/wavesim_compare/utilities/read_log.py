import ast
import shutil
import warnings
from pathlib import Path

def read_wavesim_pro_log(log_file: str) -> dict:
    """
    Read a WaveSimPro log file and return a dictionary containing the parsed data.

    Args:
        log_file (str): Path to the WaveSimPro log file.

    Returns:
        dict: A dictionary containing the parsed log data.
    """
    with open(log_file, "r", encoding="utf-8") as f:
        lines = f.readlines()


    use_gpu = int(lines[2].split("use_gpu=")[1][0])
    device_used = "GPU" if use_gpu else "CPU"

    shape = eval(lines[1].split("shape=")[1].strip().split(")")[0] + ")")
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
        raise ValueError(
            f"Could not find a simulation summary with total_s= and iterations= in {log_file}"
        )

    sim_time = round(float(summary_line.split("total_s=", 1)[1].strip()), 4)
    iterations = int(summary_line.split("iterations=", 1)[1].strip().split()[0])

    stats = f"Time {sim_time} s; Iterations {iterations}"

    log_data = {
        "solver": "WaveSimPro",
        "device": device_used,
        "sim_size": sim_size,
        "ppw": ppw,
        "pixel_size": pixel_size,
        "time": sim_time,
        "iterations": iterations
    }

    return log_data


# Load log_data from multiple WaveSimPro log files in the logs directory and average the simulation time. Ensure that the log_data from multiple files contains dictionaries with the same simulation parameters (sim_size, ppw, pixel_size, iterations) before averaging.
def average_log_data(log_files: list) -> str:
    """
    Average the log data from multiple WaveSimPro log files.

    Args:
        log_files (list): List of paths to the WaveSimPro log files.
    Returns:
        str: A string containing the averaged log data in the same format as the original log files.
    """
    log_data_list = [read_wavesim_pro_log(log_file) for log_file in log_files]

    # Ensure that all log_data dictionaries have the same simulation parameters
    sim_params = [(log_data["sim_size"], log_data["ppw"], log_data["pixel_size"], log_data["iterations"]) for log_data in log_data_list]
    if len(set(sim_params)) > 1:
        raise ValueError("Log files contain different simulation parameters. Cannot average.")

    # Format the averaged log data as a string in the same format as the original log files
    # Example format:
    # "Solver WaveSimPro GPU; sim size (50.0, 10.0); ppw 3; pixel size 0.333; Time 10.25 s; Iterations 448; MAE 1.32e-03; RE 1.95e-04; Times [10.253, 10.247, 10.251, 10.249, 10.252] \n"
    # stats = f"Time {sim_time:2.2f} s; Iterations {iterations}; MAE {mae:.2e}; RE {re:.2e}"
    # log_data = (
    #             f"Solver WaveSimPro {device_used}; sim size {sim_size}; ppw {ppw}; pixel size {pixel_size:.3f}; " 
    #             + stats
    #             + f"; Times {sim_time_list} \n"
    #         )

    # the MAE and RE values are not available in the WaveSimPro log files, so they will not be included in the averaged log data. They will be included in the original log files, so they will be extracted from the first log file in the list and included in the averaged log data.

    device_used = log_data_list[0]["device"]
    sim_size = log_data_list[0]["sim_size"]
    ppw = log_data_list[0]["ppw"]
    pixel_size = log_data_list[0]["pixel_size"]

    avg_time = sum(log_data["time"] for log_data in log_data_list) / len(log_data_list)

    iterations = log_data_list[0]["iterations"]
    sim_time_list = [log_data["time"] for log_data in log_data_list]

    # For formatting avg_time, if avg_time < 0.01, use scientific notation with 2 decimal places, otherwise use fixed-point notation with 2 decimal places.
    if avg_time < 0.01:
        save_formatting = ".2e"
    else:
        save_formatting = ".2f"
    averaged_log_data = f"Solver WaveSimPro {device_used}; sim size {sim_size}; ppw {ppw}; pixel size {pixel_size:.3f}; Time {avg_time:{save_formatting}} s; Iterations {iterations}; Times {sim_time_list} \n"

    return averaged_log_data


def replace_in_log_file(wavesimpro_log: list, original_log_file: str) -> None:
    """Average WaveSimPro logs by simulation parameters and update every matching row."""
    if not wavesimpro_log:
        raise ValueError("At least one WaveSimPro log file is required.")

    grouped_log_files = {}
    for log_file in wavesimpro_log:
        log_data = read_wavesim_pro_log(log_file)
        sim_params = (
            log_data["solver"],
            log_data["device"],
            log_data["sim_size"],
            log_data["ppw"],
            log_data["pixel_size"],
            log_data["iterations"],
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

            sim_size_field = next(
                (field for field in fields if field.startswith("sim size ")), None
            )
            if sim_size_field is None:
                continue
            parsed_sim_size = ast.literal_eval(sim_size_field.removeprefix("sim size ").strip())
            if not isinstance(parsed_sim_size, (tuple, list)):
                continue
            if tuple(float(value) for value in parsed_sim_size) != tuple(
                float(value) for value in sim_size
            ):
                continue
            if f"ppw {ppw}" not in fields:
                continue
            if f"pixel size {pixel_size:.3f}" not in fields:
                continue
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
        if mae is None or re is None:
            raise ValueError(
                f"Matching row in {original_log_file} must contain both MAE and RE values."
            )

        averaged_log_data = average_log_data(group_log_files).strip()
        averaged_log_data = averaged_log_data.replace(
            f"sim size {sim_size}", original_sim_size_field, 1
        )
        averaged_log_data = averaged_log_data.replace(
            "; Times ", f"; {mae}; {re}; Times ", 1
        )
        lines[matching_index] = averaged_log_data + "\n"
        updated_rows = True

    if not updated_rows:
        return

    source_path = Path(original_log_file)
    backup_path = source_path.with_name(f"{source_path.stem}_backup{source_path.suffix}")
    backup_index = 1
    while backup_path.exists():
        backup_path = source_path.with_name(
            f"{source_path.stem}_backup_{backup_index}{source_path.suffix}"
        )
        backup_index += 1
    shutil.copy2(source_path, backup_path)

    with open(original_log_file, "w", encoding="utf-8") as f:
        f.writelines(lines)
