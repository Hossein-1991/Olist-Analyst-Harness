"""Test the grader with a made-up question, so no download is needed."""
from collections import Counter

import pytest

from exam.final_questions import FINAL_QUESTIONS
from exam.grading import grade
from exam.questions import QUESTIONS, Question
from exam.second_final_questions import SECOND_FINAL_QUESTIONS

NUMBER = Question(1, "double counting", "Total paid?", lambda t: 1234.5, lambda t: 2469.0)
TEXT = Question(2, "none", "Which month?", lambda t: "2017-01")


@pytest.mark.parametrize(
    "given, result",
    [
        (1234.5, "correct"),
        ("R$ 1,234.50", "correct"),
        (1234.501, "correct"),  # rounding
        ("1234.50 reais", "correct"),
        (2469, "trap"),
        (1300, "wrong"),
        (None, "no answer"),
        ("I could not find it", "no answer"),
    ],
)
def test_number_answers(given, result):
    assert grade(NUMBER, given, tables=None) == result


def test_text_answers():
    assert grade(TEXT, " 2017-01 ", tables=None) == "correct"
    assert grade(TEXT, "2016-12", tables=None) == "wrong"


def test_exam_is_complete():
    assert [q.id for q in QUESTIONS] == list(range(1, 21))
    for q in QUESTIONS:
        assert (q.mistake is None) == (q.trap == "none")


def test_final_exam_has_new_questions_and_the_same_mix():
    assert [q.id for q in FINAL_QUESTIONS] == list(range(21, 41))
    assert not {q.text for q in QUESTIONS} & {q.text for q in FINAL_QUESTIONS}
    assert Counter(q.trap for q in FINAL_QUESTIONS) == Counter(q.trap for q in QUESTIONS)
    for q in FINAL_QUESTIONS:
        assert (q.mistake is None) == (q.trap == "none")


def test_second_final_exam_has_40_new_questions_and_the_same_mix():
    assert [q.id for q in SECOND_FINAL_QUESTIONS] == list(range(41, 81))
    old = {q.text for q in QUESTIONS + FINAL_QUESTIONS}
    assert not old & {q.text for q in SECOND_FINAL_QUESTIONS}
    old_mix = Counter(q.trap for q in QUESTIONS + FINAL_QUESTIONS)
    assert Counter(q.trap for q in SECOND_FINAL_QUESTIONS) == old_mix
    for q in SECOND_FINAL_QUESTIONS:
        assert (q.mistake is None) == (q.trap == "none")
