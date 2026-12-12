"""Both semantic graders must distinguish failed votes from low scores."""

from __future__ import annotations

import sys
from unittest.mock import Mock

import pytest

from amplihack_eval.core import grader as direct
from amplihack_eval.eval import grader as portable


@pytest.fixture(params=[direct, portable], ids=["direct", "portable"])
def grader(request, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "unused")
    monkeypatch.setitem(sys.modules, "anthropic", Mock())
    return request.param


def grade(grader, monkeypatch, scores):
    votes = [TimeoutError() if score is None else grader.GradeResult(score, "ok") for score in scores]
    call = Mock(side_effect=votes)
    monkeypatch.setattr(grader, "_single_grade_call", call)
    return grader.grade_answer("question", "expected", "answer", "L1", num_votes=len(votes))


@pytest.mark.parametrize("scores", [[None, 1.0, None], [1.0, None, 0.5, None], [None, 0.5]])
def test_requires_strict_majority(grader, monkeypatch, scores):
    with pytest.raises(RuntimeError, match="Insufficient grading votes"):
        grade(grader, monkeypatch, scores)


def test_partial_success_reports_actual_count(grader, monkeypatch):
    result = grade(grader, monkeypatch, [0.0, None, 1.0])
    assert result.vote_scores == [0.0, 1.0]
    assert result.score == 0.5
    assert result.reasoning == "[2-vote median, 1 failed] ok"


def test_full_success_and_failure(grader, monkeypatch):
    assert grade(grader, monkeypatch, [0.5]).reasoning == "ok"
    assert grade(grader, monkeypatch, [1.0, 0.5, 0.0]).reasoning == "[3-vote median] ok"
    with pytest.raises(RuntimeError, match="All grading votes failed"):
        grade(grader, monkeypatch, [None, None, None])
