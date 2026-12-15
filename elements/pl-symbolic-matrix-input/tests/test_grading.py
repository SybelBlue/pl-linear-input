from __future__ import annotations

import copy
import importlib

import lxml.html
import prairielearn as pl
import pytest
import sympy as sp
from plutil.tests.helpers import question_data

matrix = importlib.import_module("pl-symbolic-matrix-input")


def source(method: str, count: int = 3) -> str:
    return (
        f'<pl-symbolic-matrix-input rows="1" columns="{count}" '
        f'aria-label="Vector" grading-method="{method}">'
        + "".join(
            f'<pl-symbolic-matrix-cell answers-name="a{i}" formula-editor="true" '
            'variables="x" weight="2" show-score="true"></pl-symbolic-matrix-cell>'
            for i in range(count)
        )
        + "</pl-symbolic-matrix-input>"
    )


def symbolic(values: list[str | int]) -> dict[str, object]:
    encoded = {}
    for index, value in enumerate(values):
        expression = sp.sympify(value)
        assert isinstance(expression, sp.Expr)
        encoded[f"a{index}"] = pl.sympy_to_json(expression, allow_trig_functions=True)
    return encoded


@pytest.mark.parametrize(
    "method,expected",
    [("component", [1, 0, 1]), ("total", [0, 0, 0])],
)
def test_component_and_total_grades_preserve_weights(
    monkeypatch: pytest.MonkeyPatch, method: str, expected: list[int]
) -> None:
    # Start from native cell grades; integration checks exercise the delegate.
    monkeypatch.setattr(matrix, "_native_cells", lambda *args: None)
    data = question_data(
        partial_scores={
            "a0": {"score": 1, "weight": 1},
            "a1": {"score": 0, "weight": 3},
            "a2": {"score": 1, "weight": 2},
        }
    )
    matrix.grade(source(method), data)
    assert [part["score"] for part in data["partial_scores"].values()] == expected
    assert [part.get("weight") for part in data["partial_scores"].values()] == [1, 3, 2]


@pytest.mark.parametrize(
    "correct,submitted,expected",
    [
        ([1, 0, 2], [3, 0, 6], 1),
        ([1, 0, 2], [-2, 0, -4], 1),
        ([1, 0, 2], [0, 0, 0], 0),
        ([1, 0, 2], [2, 0, 6], 0),
        ([1, 0, 2], [2, 1, 4], 0),
        ([0, 0, 0], [0, 0, 0], 1),
        ([0, 0, 0], [0, 1, 0], 0),
        (["x", "x**2", 1], ["2*x", "2*x**2", 2], 1),
        (["x", "x**2", 1], ["2*x**2", "2*x", 2], 0),
        ([1, 0, 2], ["oo", 0, "oo"], 0),
        ([2], [-7], 1),
        ([2], [0], 0),
    ],
)
def test_colinear_requires_one_common_nonzero_multiplier(
    monkeypatch: pytest.MonkeyPatch,
    correct: list[str | int],
    submitted: list[str | int],
    expected: int,
) -> None:
    monkeypatch.setattr(matrix, "_native_cells", lambda *args: None)
    data = question_data(
        correct_answers=symbolic(correct),
        submitted_answers=symbolic(submitted),
        partial_scores={
            f"a{i}": {"score": 0, "weight": 2} for i in range(len(correct))
        },
    )
    matrix.grade(source("colinear", len(correct)), data)
    assert all(part["score"] == expected for part in data["partial_scores"].values())
    assert all(part.get("weight") == 2 for part in data["partial_scores"].values())


def test_colinear_does_not_award_credit_for_parse_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(matrix, "_native_cells", lambda *args: None)
    data = question_data(
        correct_answers=symbolic([1, 0, 2]),
        submitted_answers=symbolic([2, 0, 4]),
        format_errors={"a1": "Invalid expression"},
        partial_scores={f"a{i}": {"score": 0, "weight": 1} for i in range(3)},
    )
    matrix.grade(source("colinear"), data)
    assert all(part["score"] == 0 for part in data["partial_scores"].values())


@pytest.mark.parametrize("panel", ["question", "submission"])
@pytest.mark.parametrize(
    "scores,expected", [([1, 1, 1], "100%"), ([0, 0, 0], "0%"), ([1, 0, 1], "50%")]
)
def test_one_weighted_badge_at_the_end_of_the_flow(
    panel: str, scores: list[int], expected: str
) -> None:
    data = {
        "panel": panel,
        "partial_scores": {
            f"a{i}": {"score": value, "weight": weight}
            for i, (value, weight) in enumerate(zip(scores, [1, 3, 2]))
        },
    }
    before = copy.deepcopy(data)
    rendered = lxml.html.fragment_fromstring(matrix.render(source("component"), data))
    badges = rendered.xpath(
        './/span[contains(concat(" ", normalize-space(@class), " "), " badge ")]'
    )
    assert len(badges) == 1
    assert badges[0].text_content().strip() == expected
    assert (
        "pl-symbolic-matrix-input-score"
        in rendered.find("span")[-1].get("class").split()
    )
    assert all(
        cell.get("show-score") == "false"
        for cell in rendered.findall(".//pl-symbolic-input")
    )
    assert data == before


@pytest.mark.parametrize("panel", ["question", "answer"])
def test_no_badge_before_grading_or_in_correct_answer_panel(panel: str) -> None:
    partial_scores = (
        {} if panel == "question" else {f"a{i}": {"score": 1} for i in range(3)}
    )
    rendered = lxml.html.fragment_fromstring(
        matrix.render(
            source("component"), {"panel": panel, "partial_scores": partial_scores}
        )
    )
    assert not rendered.xpath('.//span[contains(@class, "badge")]')


def test_rejects_unknown_grading_method() -> None:
    with pytest.raises(ValueError, match="grading-method"):
        matrix.prepare(source("unknown"), {})


@pytest.mark.parametrize("method", ["total", "colinear"])
def test_grouped_grading_requires_managed_cells(method: str) -> None:
    with pytest.raises(ValueError, match="pl-symbolic-matrix-cell"):
        matrix.prepare(
            source(method).replace("pl-symbolic-matrix-cell", "pl-symbolic-input"), {}
        )


def test_invalid_native_tests_can_omit_cell_scores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(matrix, "_native_cells", lambda *args: None)
    data = {"test_type": "invalid", "partial_scores": {}}
    matrix.test(source("total"), data)
    assert data["partial_scores"] == {
        f"a{i}": {"score": 0.0, "weight": 2} for i in range(3)
    }
