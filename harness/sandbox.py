"""Run the model's code in a separate Python process.

If the code crashes, runs forever or changes a table, our own program is not
affected: every run starts a new process with fresh copies of the tables.

This protects us from accidents, not from attacks. The code could still read
files or use the internet, so run the project in Colab or Docker.
"""
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

MAX_OUTPUT = 3000  # characters shown to the model
MAX_WARNINGS = 2   # how often each type of check may warn during one question

CHECK_HELP = (
    "These checks are automatic and can be wrong. If a problem matters for this question, "
    "correct your code. If not, give your final answer."
)

# This small program loads the tables, then runs the model's code.
RUNNER = '''
import os, pickle, sys, traceback
try:
    import resource  # not available on Windows
    resource.setrlimit(resource.RLIMIT_AS, (8 * 1024**3, 8 * 1024**3))  # 8 GB
except ImportError:
    pass
import numpy as np
import pandas as pd
pd.options.display.width = 200
pd.options.display.max_columns = 30
with open("tables.pkl", "rb") as f:
    tables = pickle.load(f)
variables = {"pd": pd, "np": np, **tables}
if os.path.exists("checks.py"):
    import checks
    checks.install(tables)
with open("code.py", encoding="utf-8") as f:
    code = f.read()
if os.path.exists("more_checks.py"):
    import more_checks
    more_checks.install()
    more_checks.check_filters(code, set(tables))
try:
    exec(compile(code, "code.py", "exec"), variables)
    if "checks" in sys.modules:
        with open("notes.txt", "w", encoding="utf-8") as f:
            f.write("\\n".join("CHECK - " + note for note in checks.notes))
except Exception as error:
    lines = [x.lineno for x in traceback.extract_tb(error.__traceback__) if x.filename == "code.py"]
    where = f" (line {lines[-1]} of your code)" if lines else ""
    print(f"ERROR{where}: {type(error).__name__}: {error}")
'''


class Sandbox:
    def __init__(self, tables, timeout=60, checks=False, more_checks=False):
        self.timeout = timeout
        self._temp = tempfile.TemporaryDirectory()  # deleted automatically
        self.folder = Path(self._temp.name)
        (self.folder / "runner.py").write_text(RUNNER, encoding="utf-8")
        with open(self.folder / "tables.pkl", "wb") as f:
            pickle.dump(tables, f)
        if checks or more_checks:
            shutil.copy(Path(__file__).with_name("checks.py"), self.folder)
        if more_checks:
            shutil.copy(Path(__file__).with_name("more_checks.py"), self.folder)

    def limit_warnings(self, notes, shown):
        """Leave out checks that already warned MAX_WARNINGS times.

        Without a limit, a warning the model cannot get rid of keeps it busy
        until it runs out of steps, even if its answer is already correct.
        """
        kinds = {note: note.split(":")[0] for note in notes}  # e.g. "CHECK - Lost rows"
        allowed = [note for note in notes if shown[kinds[note]] < MAX_WARNINGS]
        shown.update({kinds[note] for note in allowed})  # once per run
        return allowed

    def run(self, code, shown=None):
        """Run `code` and return what it printed, or a clear error message.

        `shown` counts the warnings a question has already seen. The agent keeps
        one counter per question, because many questions can share a sandbox.
        """
        (self.folder / "code.py").write_text(code, encoding="utf-8")
        notes_file = self.folder / "notes.txt"
        notes_file.unlink(missing_ok=True)
        # Pass on only harmless settings, so API keys stay out of the sandbox
        env = {k: os.environ[k] for k in ("PATH", "HOME", "SYSTEMROOT", "VIRTUAL_ENV") if k in os.environ}
        env["PYTHONIOENCODING"] = "utf-8"
        try:
            done = subprocess.run(
                [sys.executable, "-W", "ignore", "runner.py"],
                cwd=self.folder, env=env, timeout=self.timeout,
                capture_output=True, text=True, encoding="utf-8", errors="replace",
            )
        except subprocess.TimeoutExpired:
            return f"ERROR: the code was stopped after {self.timeout} seconds."

        output = done.stdout.strip()
        if done.returncode != 0:
            output += f"\nERROR: the program crashed. {done.stderr.strip()[-500:]}"
        if not output:
            return "The code ran but printed nothing. Use print() to see a result."  # nothing to check yet
        if len(output) > MAX_OUTPUT:
            output = output[:MAX_OUTPUT] + "\n... (output cut)"
        notes = notes_file.read_text(encoding="utf-8").splitlines() if notes_file.exists() else []
        notes = self.limit_warnings(notes, Counter() if shown is None else shown)
        return "\n".join([output, "", *notes, CHECK_HELP]) if notes else output
