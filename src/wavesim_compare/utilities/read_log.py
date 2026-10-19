import os
import shutil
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
    pixel_size = float(lines[1].split("pixel_size=")[1].strip().split()[0])
    ppw = int(wavelength / pixel_size)
    problem_dim = int(lines[1].split("problem_dim=")[1].strip().split()[0])
    sim_size = tuple(round(shape[i] * pixel_size, 1) for i in range(problem_dim))

    sim_time = round(float(lines[16].split("total_s=")[1].strip()), 4)
    iterations = int(lines[16].split("iterations=")[1].strip().split()[0])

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

    averaged_log_data = f"Solver WaveSimPro {device_used}; sim size {sim_size}; ppw {ppw}; pixel size {pixel_size:.3f}; Time {avg_time:.2f} s; Iterations {iterations}; Times {sim_time_list} \n"

    return averaged_log_data


def replace_in_log_file(log_files: list, filename: str) -> None:
    """
    Replace the log data in filename with the averaged_log_data. Ensure that the string averaged_log_data is identical to the log data in the filename (original log files) until the pixel size. If they do not match, raise a ValueError. 
    Also, once the row with the same simulation parameters is found, load the MAE and RE values from the original log file and include them in the averaged_log_data. The MAE and RE values are not available in the WaveSimPro log files, so they will be extracted from the original log file and included in the averaged_log_data.
    """
    # Get the averaged_log_data
    averaged_log_data = average_log_data(log_files)

    # Open the original log file in read and write mode
    with open(filename, "r+", encoding="utf-8") as f:
        lines = f.readlines()

        # Ensure that the string averaged_log_data is identical to the log data in the filename (original log files) until the pixel size. If they do not match, raise a ValueError.
        for i, line in enumerate(lines):
            if line.startswith(averaged_log_data.split("; Time ")[0]):
                break
        else:
            raise ValueError("Averaged log data does not match any row in the original log file.")

        # Extract the MAE and RE values from the original log file and include them in the averaged_log_data.
        mae = float(line.split("MAE ")[1].split(";")[0])
        re = float(line.split("RE ")[1].split(";")[0])
        averaged_log_data = averaged_log_data.replace("Times", f"MAE {mae:.2e}; RE {re:.2e}; Times")

        # Replace the row with the same simulation parameters as the averaged_log_data with the averaged_log_data.
        lines[i] = averaged_log_data

        # Backup the original log file before replacing the log data in the original log file with the averaged_log_data. The backup file will be named filename_backup.log. If a backup file with that name already exists, it will be named filename_backup_1.log, filename_backup_2.log, etc.
        source_path = Path(filename)
        backup_path = source_path.with_name(f"{source_path.stem}_backup{source_path.suffix}")
        backup_index = 1
        while backup_path.exists():
            backup_path = source_path.with_name(
                f"{source_path.stem}_backup_{backup_index}{source_path.suffix}"
            )
            backup_index += 1
        shutil.copy2(source_path, backup_path)

        # Move the file pointer to the beginning of the file and truncate the file to remove any remaining lines.
        f.seek(0)
        f.truncate()
        f.writelines(lines)

# # Load all WaveSimPro log files in the logs directory, average the log data, and replace the log data in the original log files with the averaged log data.
# def average_wavesim_pro_logs(log_dir: str) -> None:
#     """
#     Average the log data from all WaveSimPro log files in the logs directory and replace the log data in the original log files with the averaged log data.

#     Args:
#         log_dir (str): Path to the logs directory.
#     """
#     log_files = [f"{log_dir}/{file}" for file in os.listdir(log_dir) if file.endswith(".log")]

#     # Group log files by simulation parameters (sim_size, ppw, pixel_size, iterations)
#     grouped_log_files = {}
#     for log_file in log_files:
#         log_data = read_wavesim_pro_log(log_file)
#         sim_params = (log_data["sim_size"], log_data["ppw"], log_data["pixel_size"], log_data["iterations"])
#         if sim_params not in grouped_log_files:
#             grouped_log_files[sim_params] = []
#         grouped_log_files[sim_params].append(log_file)

#     # Average the log data for each group of log files and replace the log data in the original log files with the averaged log data.
#     for sim_params, group_log_files in grouped_log_files.items():
#         averaged_log_data = average_log_data(group_log_files)
#         for log_file in group_log_files:
#             replace_in_log_file(log_file, averaged_log_data)

# # Test the workflow

# # Load all WaveSimPro log files in the logs directory (*.log)
# log_files = [f"logs/{file}" for file in os.listdir("logs") if file.endswith(".log")]
# filename = "logs/scalar_freespace_2D_trial.txt"

# replace_in_log_file(log_files, filename)