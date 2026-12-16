"""
Update logs files wih WaveSimPro results
========================================
This script updates the log files with the WaveSimPro results for the scalar and vector examples.
The log files are saved in the logs directory and are named according to the example (and simulation size), e.g. logs/scalar_freespace_2D.txt, logs/vector_freespace.txt, etc.
"""

import os
import glob
from wavesim_benchmarks.utilities import replace_in_log_file

# # Load all WaveSimPro log files in the logs directory (*.log)
# log_files = [f"logs/{file}" for file in os.listdir("logs") if file.endswith(".log")]

# Log files are in rayfos-logs-*/benchmark_utils_*/*_Completed_*/ with the filetype .log
# log_files = glob.glob("logs/rayfos-logs-*/benchmark_utils_*/*_Completed_*/*.log")
log_files = glob.glob("logs/rayfos-logs-*/*/*_Completed_*/wavesim_*.log")
print(f"Found {len(log_files)} WaveSimPro log files to update the log files with.")

# The filename to save the averaged log data to (creates a backup before replacing the log data in the original log files)
# filename = "logs/scalar_cylinder.txt"
# filename = "logs/scalar_freespace_2D_50_10.txt"
# filename = "logs/scalar_freespace_2D_200_10.txt"
# filename = "logs/scalar_freespace_2D.txt"
# filename = "logs/vector_freespace.txt"
filename = "logs/vector_mie.txt"

replace_in_log_file(log_files, filename)
