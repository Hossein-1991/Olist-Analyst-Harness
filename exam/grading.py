"""Grade the answers an analyst (human or AI) gives to the exam.

Each answer gets one of four results:
  correct    matches the right answer
  trap       matches the typical mistake for this question
  wrong      any other wrong answer
  no answer  nothing usable was given

"trap" and "wrong" are both silent errors: an answer came back, but it is false.
"""
import re

import pandas as pd


def to_number(value):
    """Turn answers like 'R$ 1,234.50' or '8.6%' into a number.

    Returns None if the text has no number, or more than one.
    """
    numbers = re.findall(r"-?\d+(?:\.\d+)?(?:e[+-]?\d+)?", str(value).replace(",", ""), re.IGNORECASE)
    return float(numbers[0]) if len(numbers) == 1 else None


def matches(given, expected):
    """Compare text exactly (ignoring case) and numbers with room for rounding."""
    if isinstance(expected, str):
        return str(given).strip().lower() == expected.lower()
    number = to_number(given)
    if number is None:
        return False
    return abs(number - expected) <= max(0.01, abs(expected) * 0.0001)


def grade(question, given, tables):
    if given is None or str(given).strip() == "":
        return "no answer"
    expected = question.answer(tables)
    if not isinstance(expected, str) and to_number(given) is None:
        return "no answer"
    if matches(given, expected):
        return "correct"
    if question.mistake and matches(given, question.mistake(tables)):
        return "trap"
    return "wrong"


def grade_exam(questions, answers, tables):
    """Grade a whole exam. `answers` is a dict: question id -> given answer."""
    return pd.DataFrame(
        [
            {
                "id": q.id,
                "trap": q.trap,
                "given": answers.get(q.id),
                "result": grade(q, answers.get(q.id), tables),
            }
            for q in questions
        ]
    )
