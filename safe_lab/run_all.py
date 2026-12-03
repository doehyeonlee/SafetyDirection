"""Run the whole lab in order: Lab 0, 1, 2, 3 and the checks. Pass --quick for 8 prompts per group.

    python run_all.py
"""

import subprocess
import sys

for script in ["run_lab0.py", "run_lab1.py", "run_lab2.py", "run_lab3.py", "run_checks.py"]:
    args = sys.argv[1:] if script == "run_lab0.py" else []
    print(f"\n=== {script} ===", flush=True)
    subprocess.run([sys.executable, script, *args], check=True)
