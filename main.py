# ## Check if correct
# # main.py — run the ADK dev UI or terminal chat from PyCharm
# import os, subprocess, sys
#
# # Choose one:
# MODE = os.environ.get("ADK_MODE", "web")  # "web" or "run"
#
# if MODE == "web":
#     cmd = ["adk", "web"]
# else:
#     cmd = ["adk", "run", "multi_tool_agent"]
#
# # Runs with whatever venv PyCharm is using for this run config.
# sys.exit(subprocess.call(cmd))

# main.py - improved version
import subprocess
import sys


def run_agent():
    """
    Run the ADK web server so you can test your agent UI in the browser.
    Equivalent to running `adk web` in the terminal.
    """
    try:
        subprocess.run([sys.executable, "-m", "google.adk.cli", "web"], check=True)
    except subprocess.CalledProcessError as e:
        print("Error while running ADK web server:", e)


if __name__ == "__main__":
    run_agent()
