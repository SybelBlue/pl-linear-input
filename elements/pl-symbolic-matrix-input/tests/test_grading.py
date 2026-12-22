from __future__ import annotations

import copy
import importlib
from collections.abc import Sequence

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


def scalar_source(
    method: str, *, suffix: bool = False, operation: str = "multiply"
) -> str:
    markup = source(method, 2)
    position = "suffix" if suffix else "prefix"
    scalar = (
        f'<pl-symbolic-matrix-scalar position="{position}" operation="{operation}" answers-name="c" '
        'formula-editor="true" weight="3"></pl-symbolic-matrix-scalar>'
    )
    needle = "</pl-symbolic-matrix-input>" if suffix else "<pl-symbolic-matrix-cell"
    return markup.replace(needle, scalar + needle, 1)


def vector_term_source(
    method: str, *, variables: str = "P,R,t", vector_variables: str = "P,R"
) -> str:
    markup = source(method, 2)
    term = (
        '<pl-symbolic-matrix-term position="suffix" operation="add" '
        f'value-type="vector" answers-name="point" formula-editor="true" '
        f'variables="{variables}" vector-variables="{vector_variables}">'
        "</pl-symbolic-matrix-term>"
    )
    return markup.replace(
        "</pl-symbolic-matrix-input>", term + "</pl-symbolic-matrix-input>"
    )


def dual_scalar_source(method: str, left_operation: str, right_operation: str) -> str:
    return scalar_source(method, operation=left_operation).replace(
        "</pl-symbolic-matrix-input>",
        f'<pl-symbolic-matrix-scalar position="suffix" operation="{right_operation}" '
        'answers-name="d" formula-editor="true"></pl-symbolic-matrix-scalar>'
        "</pl-symbolic-matrix-input>",
    )


def symbolic(values: Sequence[str | int]) -> dict[str, object]:
    encoded = {}
    for index, value in enumerate(values):
        expression = sp.sympify(value)
        assert isinstance(expression, sp.Expr)
        encoded[f"a{index}"] = pl.sympy_to_json(expression, allow_trig_functions=True)
    return encoded


@pytest.mark.parametrize(
    "method,expected",
    [("component", [1, 0, 1]), ("exact", [0, 0, 0]), ("total", [0, 0, 0])],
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
    "method,submitted,expected",
    [
        ("component", [2, 1, 4], [1, 1, 0]),
        ("exact", [1, 2, 4], [0, 0, 0]),
        ("total", [1, 2, 4], [1, 1, 1]),
        ("total", [1, 2, 5], [0, 0, 0]),
        ("colinear", [1, 4, 8], [1, 1, 1]),
        ("colinear", [0, 2, 4], [0, 0, 0]),
    ],
)
def test_scalar_grading_methods(
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    submitted: list[int],
    expected: list[int],
) -> None:
    monkeypatch.setattr(matrix, "_native_cells", lambda *args: None)
    scores = {
        name: int(value == reference)
        for name, value, reference in zip(["c", "a0", "a1"], submitted, [2, 1, 2])
    }
    data = question_data(
        correct_answers={"c": symbolic([2])["a0"], **symbolic([1, 2])},
        submitted_answers={
            "c": symbolic([submitted[0]])["a0"],
            **symbolic(submitted[1:]),
        },
        partial_scores={
            name: {"score": score, "weight": 3 if name == "c" else 2}
            for name, score in scores.items()
        },
    )
    matrix.grade(scalar_source(method), data)
    assert [
        data["partial_scores"][name]["score"] for name in ["c", "a0", "a1"]
    ] == expected
    assert [
        data["partial_scores"][name].get("weight") for name in ["c", "a0", "a1"]
    ] == [
        3,
        2,
        2,
    ]


@pytest.mark.parametrize("method", ["total", "colinear"])
def test_zero_scalar_product_and_missing_scalar(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    monkeypatch.setattr(matrix, "_native_cells", lambda *args: None)
    reference = {"c": symbolic([0])["a0"], **symbolic([1, 2])}
    response = {"c": symbolic([0])["a0"], **symbolic([9, 8])}
    data = question_data(
        correct_answers=reference,
        submitted_answers=response,
        partial_scores={name: {"score": 0, "weight": 1} for name in reference},
    )
    matrix.grade(scalar_source(method, suffix=True), data)
    assert all(part["score"] == 1 for part in data["partial_scores"].values())

    data["submitted_answers"].pop("c")
    matrix.grade(scalar_source(method, suffix=True), data)
    assert all(part["score"] == 0 for part in data["partial_scores"].values())


def test_two_scalars_multiply_matrix_for_total(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(matrix, "_native_cells", lambda *args: None)
    markup = dual_scalar_source("total", "multiply", "multiply")
    correct = {"c": symbolic([2])["a0"], "d": symbolic([3])["a0"], **symbolic([1, 2])}
    submitted = {"c": symbolic([1])["a0"], "d": symbolic([2])["a0"], **symbolic([3, 6])}
    data = question_data(
        correct_answers=correct,
        submitted_answers=submitted,
        partial_scores={name: {"score": 0, "weight": 1} for name in correct},
    )
    matrix.grade(markup, data)
    assert all(part["score"] == 1 for part in data["partial_scores"].values())


@pytest.mark.parametrize("suffix", [False, True])
def test_additive_scalar_broadcasts_to_every_entry(
    monkeypatch: pytest.MonkeyPatch, suffix: bool
) -> None:
    monkeypatch.setattr(matrix, "_native_cells", lambda *args: None)
    reference = {"c": symbolic([2])["a0"], **symbolic([1, 2])}
    response = {"c": symbolic([1])["a0"], **symbolic([2, 3])}
    data = question_data(
        correct_answers=reference,
        submitted_answers=response,
        partial_scores={name: {"score": 0, "weight": 1} for name in reference},
    )
    matrix.grade(scalar_source("total", suffix=suffix, operation="add"), data)
    assert all(part["score"] == 1 for part in data["partial_scores"].values())


@pytest.mark.parametrize(
    "method,correct_point,submitted_point,correct_cells,submitted_cells,expected",
    [
        ("total", "P", "P", [2, 4], [1, 2], 0),
        ("total", "P", "R", [1, 2], [1, 2], 0),
        ("total", "P + t*R", "t*R + P", [1, 2], [1, 2], 1),
        ("total", "P + t*R", "P + (t+1)*R", [1, 2], [1, 2], 0),
        ("colinear", "P", "2*P", [1, 2], [2, 4], 1),
        ("colinear", "P", "P", [1, 2], [2, 4], 0),
    ],
)
def test_vector_term_grades_result(
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    correct_point: str,
    submitted_point: str,
    correct_cells: list[int],
    submitted_cells: list[int],
    expected: int,
) -> None:
    monkeypatch.setattr(matrix, "_native_cells", lambda *args: None)
    correct = {"point": symbolic([correct_point])["a0"], **symbolic(correct_cells)}
    submitted = {
        "point": symbolic([submitted_point])["a0"],
        **symbolic(submitted_cells),
    }
    data = question_data(
        correct_answers=correct,
        submitted_answers=submitted,
        partial_scores={name: {"score": 0, "weight": 1} for name in correct},
    )
    matrix.grade(vector_term_source(method), data)
    assert all(part["score"] == expected for part in data["partial_scores"].values())


@pytest.mark.parametrize("expression", ["P*R", "P+1", "sin(P)"])
def test_vector_term_rejects_nonlinear_or_scalar_offsets(
    monkeypatch: pytest.MonkeyPatch, expression: str
) -> None:
    monkeypatch.setattr(matrix, "_native_cells", lambda *args: None)
    correct = {"point": symbolic(["P"])["a0"], **symbolic([1, 2])}
    submitted = {"point": symbolic([expression])["a0"], **symbolic([1, 2])}
    data = question_data(
        correct_answers=correct,
        submitted_answers=submitted,
        partial_scores={name: {"score": 1, "weight": 1} for name in correct},
    )
    matrix.grade(vector_term_source("total"), data)
    assert all(part["score"] == 0 for part in data["partial_scores"].values())


def test_total_combines_vector_terms_across_both_sides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(matrix, "_native_cells", lambda *args: None)
    markup = source("total", 2)
    prefix = (
        '<pl-symbolic-matrix-term position="prefix" operation="add" '
        'value-type="vector" answers-name="left" formula-editor="true" '
        'variables="P,R,t" vector-variables="P,R"></pl-symbolic-matrix-term>'
    )
    suffix = prefix.replace('position="prefix"', 'position="suffix"').replace(
        'answers-name="left"', 'answers-name="right"'
    )
    markup = markup.replace(
        "<pl-symbolic-matrix-cell", prefix + "<pl-symbolic-matrix-cell", 1
    )
    markup = markup.replace(
        "</pl-symbolic-matrix-input>", suffix + "</pl-symbolic-matrix-input>"
    )
    correct = {
        "left": symbolic(["P"])["a0"],
        "right": symbolic(["t*R"])["a0"],
        **symbolic([1, 2]),
    }
    submitted = {
        "left": symbolic(["P+t*R"])["a0"],
        "right": symbolic([0])["a0"],
        **symbolic([1, 2]),
    }
    data = question_data(
        correct_answers=correct,
        submitted_answers=submitted,
        partial_scores={name: {"score": 0, "weight": 1} for name in correct},
    )
    matrix.grade(markup, data)
    assert all(part["score"] == 1 for part in data["partial_scores"].values())


@pytest.mark.parametrize(
    "left_operation,right_operation,submitted_left,submitted_right,submitted_cells",
    [
        ("add", "add", 1, 2, [3, 4]),
        ("add", "multiply", 1, 1, [4, 7]),
        ("multiply", "add", 1, 1, [4, 6]),
        ("multiply", "multiply", 1, 2, [3, 6]),
    ],
)
def test_two_scalar_operations_use_ordinary_precedence(
    monkeypatch: pytest.MonkeyPatch,
    left_operation: str,
    right_operation: str,
    submitted_left: int,
    submitted_right: int,
    submitted_cells: list[int],
) -> None:
    monkeypatch.setattr(matrix, "_native_cells", lambda *args: None)
    reference = {
        "c": symbolic([2])["a0"],
        "d": symbolic([3])["a0"],
        **symbolic([1, 2]),
    }
    response = {
        "c": symbolic([submitted_left])["a0"],
        "d": symbolic([submitted_right])["a0"],
        **symbolic(submitted_cells),
    }
    data = question_data(
        correct_answers=reference,
        submitted_answers=response,
        partial_scores={name: {"score": 0, "weight": 1} for name in reference},
    )
    markup = dual_scalar_source("total", left_operation, right_operation)
    matrix.grade(markup, data)
    assert all(part["score"] == 1 for part in data["partial_scores"].values())

    data["submitted_answers"]["a1"] = symbolic([submitted_cells[1] + 1])["a0"]
    matrix.grade(markup, data)
    assert all(part["score"] == 0 for part in data["partial_scores"].values())


def test_colinear_compares_result_after_addition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(matrix, "_native_cells", lambda *args: None)
    reference = {"c": symbolic([2])["a0"], **symbolic([1, 2])}
    response = {"c": symbolic([4])["a0"], **symbolic([2, 4])}
    data = question_data(
        correct_answers=reference,
        submitted_answers=response,
        partial_scores={name: {"score": 0, "weight": 1} for name in reference},
    )
    matrix.grade(scalar_source("colinear", operation="add"), data)
    assert all(part["score"] == 1 for part in data["partial_scores"].values())


@pytest.mark.parametrize("method", ["total", "colinear"])
def test_additive_scalar_zero_result_and_nonfinite_response(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    monkeypatch.setattr(matrix, "_native_cells", lambda *args: None)
    reference = {"c": symbolic([1])["a0"], **symbolic([-1, -1])}
    response = {"c": symbolic([2])["a0"], **symbolic([-2, -2])}
    data = question_data(
        correct_answers=reference,
        submitted_answers=response,
        partial_scores={name: {"score": 0, "weight": 1} for name in reference},
    )
    markup = scalar_source(method, operation="add")
    matrix.grade(markup, data)
    assert all(part["score"] == 1 for part in data["partial_scores"].values())

    data["submitted_answers"]["c"] = symbolic(["oo"])["a0"]
    matrix.grade(markup, data)
    assert all(part["score"] == 0 for part in data["partial_scores"].values())


def test_scalar_format_error_blocks_total_credit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(matrix, "_native_cells", lambda *args: None)
    data = question_data(
        format_errors={"c": "Invalid expression"},
        correct_answers={"c": symbolic([2])["a0"], **symbolic([1, 2])},
        submitted_answers={"c": symbolic([1])["a0"], **symbolic([2, 4])},
        partial_scores={name: {"score": 1, "weight": 1} for name in ["c", "a0", "a1"]},
    )
    matrix.grade(scalar_source("total"), data)
    assert all(part["score"] == 0 for part in data["partial_scores"].values())


def test_scalar_weight_contributes_to_shared_badge() -> None:
    rendered = lxml.html.fragment_fromstring(
        matrix.render(
            scalar_source("component"),
            {
                "partial_scores": {
                    "c": {"score": 1, "weight": 3},
                    "a0": {"score": 0, "weight": 2},
                    "a1": {"score": 1, "weight": 2},
                }
            },
        )
    )
    badges = rendered.xpath(
        './/span[contains(concat(" ", normalize-space(@class), " "), " badge ")]'
    )
    assert len(badges) == 1
    assert badges[0].text_content().strip() == "71%"


@pytest.mark.parametrize("method", ["total", "colinear"])
@pytest.mark.parametrize("operation", ["add", "multiply"])
def test_generated_incorrect_response_has_nonzero_result_for_zero_reference(
    monkeypatch: pytest.MonkeyPatch, method: str, operation: str
) -> None:
    monkeypatch.setattr(matrix, "_native_cells", lambda *args: None)
    reference_cells = [0, 0] if operation == "add" else [1, 2]
    data = {
        "test_type": "incorrect",
        "correct_answers": {"c": symbolic([0])["a0"], **symbolic(reference_cells)},
        "raw_submitted_answers": {},
        "partial_scores": {},
    }
    matrix.test(scalar_source(method, operation=operation), data)
    assert data["raw_submitted_answers"] == {
        "c": "0" if operation == "add" else "1",
        "a0": "1",
        "a1": "0",
    }
    assert all(part["score"] == 0 for part in data["partial_scores"].values())


def test_generated_incorrect_response_uses_mixed_operation_identities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(matrix, "_native_cells", lambda *args: None)
    data = {
        "test_type": "incorrect",
        "correct_answers": {
            "c": symbolic([2])["a0"],
            "d": symbolic([3])["a0"],
            **symbolic([1, 2]),
        },
        "raw_submitted_answers": {},
        "partial_scores": {},
    }
    matrix.test(dual_scalar_source("total", "add", "multiply"), data)
    assert data["raw_submitted_answers"] == {
        "c": "0",
        "a0": "0",
        "a1": "0",
        "d": "1",
    }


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


@pytest.mark.parametrize("method", ["exact", "total", "colinear"])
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
