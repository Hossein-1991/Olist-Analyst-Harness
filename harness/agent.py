"""The agent loop: ask the model, run its code, show it the result, repeat."""
import re
import time

CODE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)
ANSWER = re.compile(r"ANSWER\W{0,3}:\s*(.+)", re.IGNORECASE)

FORMAT_HELP = (
    "I could not read your reply. Send either one complete ```python code block, "
    "or a line that starts with ANSWER:"
)


def read_reply(text):
    """Decide what the model wants: ("code", ...), ("answer", ...) or ("unclear", None)."""
    code = CODE.search(text)
    if code:
        return "code", code.group(1)
    answer = ANSWER.search(text)
    if answer and answer.group(1).strip(" *`."):
        return "answer", answer.group(1).strip(" *`.")
    return "unclear", None


def run_agent(question, model, sandbox, instructions, max_steps=8):
    """Let the model work on one question. Returns the answer and a full log."""
    messages = [
        {"role": "system", "content": instructions},
        {"role": "user", "content": question},
    ]
    log = {"question": question, "answer": None, "steps": 0, "code_runs": 0,
           "tokens_in": 0, "tokens_out": 0}
    start = time.time()
    sandbox.new_question()

    for _ in range(max_steps):
        reply = model(messages)
        log["steps"] += 1
        log["tokens_in"] += reply.tokens_in
        log["tokens_out"] += reply.tokens_out

        kind, content = read_reply(reply.text)
        text = reply.text
        if kind == "code":
            # Drop everything after the code. The model sometimes continues
            # and invents a result before the code has even run.
            text = text[:CODE.search(text).end()]
        messages.append({"role": "assistant", "content": text})

        if kind == "answer":
            log["answer"] = content
            break
        if kind == "code":
            log["code_runs"] += 1
            result = "Result:\n" + sandbox.run(content)
        else:
            result = FORMAT_HELP
        messages.append({"role": "user", "content": result})

    log["seconds"] = round(time.time() - start, 1)
    log["messages"] = messages
    return log


def show_conversation(log, skip_instructions=True):
    """Print a log so that a person can read what happened."""
    names = {"system": "INSTRUCTIONS", "user": "HARNESS", "assistant": "MODEL"}
    for message in log["messages"][1 if skip_instructions else 0:]:
        print(f"--- {names[message['role']]} ---\n{message['content']}\n")
