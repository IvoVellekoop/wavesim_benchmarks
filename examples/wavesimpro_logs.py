import os
from wavesim_compare.utilities import replace_in_log_file

# Load all WaveSimPro log files in the logs directory (*.log)
log_files = [f"logs/{file}" for file in os.listdir("logs") if file.endswith(".log")]

# The filename to save the averaged log data to (creates a backup before replacing the log data in the original log files)
filename = "logs/scalar_freespace_2D.txt"
# filename = "logs/vector_freespace.txt"

replace_in_log_file(log_files, filename)
