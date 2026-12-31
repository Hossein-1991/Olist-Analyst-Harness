"""Let one version of the harness take the whole exam and save every log."""
import json
import time
from pathlib import Path

from harness.agent import run_agent, run_many


def load_logs(file, model):
    """Read the saved logs, so that an interrupted exam can continue."""
    file.parent.mkdir(parents=True, exist_ok=True)
    saved = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
    if saved and saved["model"] != getattr(model, "name", "unknown"):
        raise ValueError(f"{file} was made with {saved['model']}. Rename or delete it first.")
    return saved.get("logs", {})


def save_logs(file, version, model, logs):
    content = {"version": version, "model": getattr(model, "name", "unknown"), "logs": logs}
    file.write_text(json.dumps(content, indent=1, ensure_ascii=False), encoding="utf-8")


def run_exam(version, questions, model, sandbox, instructions, folder):
    """One question after the other. Returns {question id: log}. Saves after each
    question, so if the session stops you can run this again and it continues.
    """
    file = Path(folder) / f"{version}.json"
    logs = load_logs(file, model)
    for q in questions:
        if str(q.id) in logs:
            continue
        # Only the text goes to the model: never the trap or the answer
        logs[str(q.id)] = run_agent(q.text, model, sandbox, instructions)
        save_logs(file, version, model, logs)
        print(f"question {q.id} done: {logs[str(q.id)]['answer']}")
    return {int(k): v for k, v in logs.items()}


def run_exam_together(version, questions, model, sandbox, instructions, folder, review=False):
    """The same, but many questions at the same time, which is much faster.

    `seconds` is the time since the previous question was done. Only the sum over
    all questions is meaningful.
    """
    file = Path(folder) / f"{version}.json"
    logs = load_logs(file, model)
    todo = {str(q.id): q.text for q in questions if str(q.id) not in logs}
    last = time.time()
    for number, log in run_many(todo, model, sandbox, instructions, review=review):
        log["seconds"] = round(time.time() - last, 1)  # time since the previous one was done
        last = time.time()
        logs[number] = log
        save_logs(file, version, model, logs)
    return {int(k): v for k, v in logs.items()}
