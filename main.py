# main.py - improved version
import subprocess
import sys


def run_agent():
    """
    Run the ADK web server so you can test your agent UI in the browser.
    Equivalent to running `adk web` in the terminal.
    """
    try:
        subprocess.run(
            [sys.executable, "-m", "google.adk.cli", "web"],
            check=True
        )
    except subprocess.CalledProcessError as e:
        print("Error while running ADK web server:", e)


if __name__ == "__main__":
    run_agent()
