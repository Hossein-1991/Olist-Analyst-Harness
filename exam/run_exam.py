"""Let one version of the harness take the whole exam and save every log."""
import json
from pathlib import Path

from harness.agent import run_agent


def run_exam(version, questions, model, sandbox, instructions, folder):
    """Returns {question id: log}. Saves after each question, so if the session
    stops you can run this again and it continues where it was.
    """
    file = Path(folder) / f"{version}.json"
    file.parent.mkdir(parents=True, exist_ok=True)
    saved = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
    model_name = getattr(model, "name", "unknown")
    if saved and saved["model"] != model_name:
        raise ValueError(f"{file} was made with {saved['model']}. Rename or delete it first.")
    logs = saved.get("logs", {})

    for q in questions:
        if str(q.id) in logs:
            continue
        # Only the text goes to the model: never the trap or the answer
        logs[str(q.id)] = run_agent(q.text, model, sandbox, instructions)
        file.write_text(
            json.dumps({"version": version, "model": model_name, "logs": logs}, indent=1, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"question {q.id} done: {logs[str(q.id)]['answer']}")
    return {int(k): v for k, v in logs.items()}
