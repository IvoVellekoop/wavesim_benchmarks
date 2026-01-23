# Copy these lines to the top of your script in case there is an error due to
# the current working directory being "examples" (happens in some IDEs)
import os

if os.path.basename(os.getcwd()) == "examples":
    os.chdir("..")
    os.makedirs("logs", exist_ok=True)
else:
    try:
        os.makedirs("logs", exist_ok=True)
    except FileNotFoundError:
        print("Directory not found. Please run the script from the 'examples' directory.")
