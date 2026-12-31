"""The agent loop: ask the model, run its code, show it the result, repeat."""
import re
import time
from collections import Counter

CODE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)
ANSWER = re.compile(r"ANSWER\W{0,3}:\s*(.+)", re.IGNORECASE)

FORMAT_HELP = (
    "I could not read your reply. Send either one complete ```python code block, "
    "or a line that starts with ANSWER:"
)

LAST_STEP = "\n\nYou have one reply left. Give your final ANSWER line now."

REVIEW = """Before I accept this answer, check your last code once more.

The question was: {question}

1. Does the code use the table and column that the question asks about?
2. If the question uses a word from the business definitions, does the code follow that definition?
3. Does the code use a filter or a definition that the question did not ask for?
4. Was every join made on columns that contain the same kind of values?

If something is wrong, send corrected code. If everything is right, repeat your ANSWER line."""


def read_reply(text):
    """Decide what the model wants: ("code", ...), ("answer", ...) or ("unclear", None)."""
    code = CODE.search(text)
    if code:
        return "code", code.group(1)
    answer = ANSWER.search(text)
    if answer and answer.group(1).strip(" *`."):
        return "answer", answer.group(1).strip(" *`.")
    return "unclear", None


def work_on(question, sandbox, instructions, max_steps=8, review=False, announce_end=False):
    """The loop for one question, without the model itself.

    This is a generator: it yields the conversation whenever it needs the
    model's next message, waits for it, and finally returns the log. So the same
    loop works for one question or for many at the same time.
    """
    messages = [
        {"role": "system", "content": instructions},
        {"role": "user", "content": question},
    ]
    log = {"question": question, "answer": None, "steps": 0, "code_runs": 0,
           "tokens_in": 0, "tokens_out": 0}
    shown = Counter()  # which warnings this question has already seen
    thoughts = []

    for step in range(1, max_steps + 1):
        reply = yield messages
        log["steps"] += 1
        log["tokens_in"] += reply.tokens_in
        log["tokens_out"] += reply.tokens_out
        thoughts.append(reply.thoughts)

        kind, content = read_reply(reply.text)
        text = reply.text
        if kind == "code":
            # Drop everything after the code. The model sometimes continues
            # and invents a result before the code has even run.
            text = text[:CODE.search(text).end()]
        messages.append({"role": "assistant", "content": text})

        if kind == "answer":
            log["answer"] = content
            if not review:
                break
            review = False  # only one review per question
            log["answer_before_review"] = content
            result = REVIEW.format(question=question)
        elif kind == "code":
            log["code_runs"] += 1
            result = "Result:\n" + sandbox.run(content, shown)
        else:
            result = FORMAT_HELP
        if announce_end and step == max_steps - 1:
            result += LAST_STEP
        messages.append({"role": "user", "content": result})

    log["messages"] = messages
    if any(thoughts):
        log["thoughts"] = thoughts  # saved for us, but not sent back to the model
    return log


def run_agent(question, model, sandbox, instructions, **settings):
    """Let the model work on one question. Returns the answer and a full log.

    `settings` are the options of work_on, such as review=True.
    """
    start = time.time()
    work = work_on(question, sandbox, instructions, **settings)
    messages = next(work)
    while True:
        try:
            messages = work.send(model(messages))
        except StopIteration as end:
            return {**end.value, "seconds": round(time.time() - start, 1)}


def run_many(questions, model, sandbox, instructions, **settings):
    """Work on many questions at the same time. Yields (id, log) when one is done.

    `questions` is a dict: id -> text. In every round, the model answers all open
    conversations in batches, then the sandbox runs the code of each one.
    """
    open_work = {i: work_on(text, sandbox, instructions, **settings) for i, text in questions.items()}
    waiting = {i: next(work) for i, work in open_work.items()}
    start = time.time()
    while waiting:
        # conversations of similar length together waste less memory
        ids = sorted(waiting, key=lambda i: sum(len(m["content"]) for m in waiting[i]))
        for i, reply in zip(ids, model.batch([waiting[i] for i in ids])):
            try:
                waiting[i] = open_work[i].send(reply)
            except StopIteration as end:
                del waiting[i]
                yield i, {**end.value, "seconds": 0.0}
        print(f"  {len(questions) - len(waiting)} of {len(questions)} done after {(time.time() - start) / 60:.0f} minutes")


def show_conversation(log, skip_instructions=True):
    """Print a log so that a person can read what happened."""
    names = {"system": "INSTRUCTIONS", "user": "HARNESS", "assistant": "MODEL"}
    for message in log["messages"][1 if skip_instructions else 0:]:
        print(f"--- {names[message['role']]} ---\n{message['content']}\n")
