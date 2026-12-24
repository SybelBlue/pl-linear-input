from __future__ import annotations

import importlib
from typing import cast

import lxml.html
import prairielearn as pl
import pytest
import sympy as sp
from pl_linear_input import matrix_to_json
from plutil.tests.helpers import question_data

linear = importlib.import_module("pl-linear-input")


def vector(
    name: str,
    *,
    length: int = 2,
    orientation: str = "column",
    mode: str = "components",
    variables: str = "",
) -> str:
    attrs = f' answers-name="{name}" length="{length}" orientation="{orientation}" mode="{mode}"'
    if variables:
        attrs += f' variables="{variables}"'
    return f"<pl-vector{attrs}></pl-vector>"


def root(children: str, method: str = "total") -> str:
    return f'<pl-linear-input aria-label="Vector v" grading-method="{method}">{children}</pl-linear-input>'


def summand(operand: str, prefix: str = "", suffix: str = "") -> str:
    return f"<pl-summand>{prefix}{operand}{suffix}</pl-summand>"


def scalar(name: str) -> str:
    return f'<pl-scalar answers-name="{name}"></pl-scalar>'


def symbolic(value: str | int | sp.Expr) -> object:
    expression = sp.sympify(value)
    assert isinstance(expression, sp.Expr)
    return pl.sympy_to_json(expression, allow_complex=True)


def data_for(
    correct: dict[str, object], submitted: dict[str, object]
) -> pl.QuestionData:
    return question_data(
        correct_answers=correct,
        submitted_answers=submitted,
        partial_scores={name: {"score": 0, "weight": 1} for name in correct},
    )


def test_direct_vector_generates_grid_with_one_public_name() -> None:
    source = root(vector("v", length=3), "component")
    config = linear._Config.parse(source)
    assert len(config.summands) == 1
    assert [field.name for field in config.native_fields] == [
        "__pl_linear_v_r1_c1",
        "__pl_linear_v_r2_c1",
        "__pl_linear_v_r3_c1",
    ]
    rendered = lxml.html.fragment_fromstring(
        linear.render(source, {"panel": "question"})
    )
    fields = rendered.findall(".//pl-symbolic-input")
    assert len(fields) == 3
    assert fields[-1].get("show-help-text") == "true"
    assert all(field.get("formula-editor") == "true" for field in fields)


def test_multiple_summands_render_in_authored_order() -> None:
    source = root(
        summand(vector("v"), scalar("a"), scalar("b"))
        + summand(vector("point", mode="expression", variables="P"))
    )
    rendered = lxml.html.fragment_fromstring(linear.render(source, {}))
    fields = rendered.findall(".//pl-symbolic-input")
    assert [field.get("answers-name") for field in fields] == [
        "a",
        "__pl_linear_v_r1_c1",
        "__pl_linear_v_r2_c1",
        "b",
        "point",
    ]
    assert [field.get("initial-value") for field in fields] == [
        "1",
        None,
        None,
        "1",
        None,
    ]
    assert len(rendered.xpath('.//span[@class="pl-linear-input-operator"]')) == 1
    assert [field.get("show-help-text") for field in fields] == ["false"] * 4 + ["true"]


@pytest.mark.parametrize(
    "brackets,expected",
    [
        ("square", r"\begin{bmatrix}1 & 2 \\ 3 & 4\end{bmatrix}"),
        ("round", r"\begin{pmatrix}1 & 2 \\ 3 & 4\end{pmatrix}"),
        (
            "angle",
            r"\left\langle \begin{matrix}1 & 2 \\ 3 & 4\end{matrix}\right\rangle",
        ),
        ("bar", r"\begin{vmatrix}1 & 2 \\ 3 & 4\end{vmatrix}"),
        ("barbar", r"\begin{Vmatrix}1 & 2 \\ 3 & 4\end{Vmatrix}"),
        ("none", r"\begin{matrix}1 & 2 \\ 3 & 4\end{matrix}"),
    ],
)
def test_answer_panel_renders_latex_matrix(brackets: str, expected: str) -> None:
    source = (
        f'<pl-linear-input aria-label="Matrix A" brackets="{brackets}">'
        '<pl-matrix answers-name="A" rows="2" columns="2"></pl-matrix>'
        "</pl-linear-input>"
    )
    data = data_for({"A": matrix_to_json([[1, 2], [3, 4]])}, {})
    data["panel"] = "answer"
    data["format_errors"]["__pl_linear_A_r1_c1"] = "Invalid submission"
    rendered = lxml.html.fragment_fromstring(linear.render(source, data))
    assert rendered.find(".//pl-symbolic-input") is None
    assert rendered.find(".//span[@class='pl-linear-input-rendered-answer']").text == (
        rf"\({expected}\)"
    )


def test_submission_panel_renders_submitted_latex_combination() -> None:
    source = root(
        summand(vector("v"), scalar("a"))
        + summand(vector("point", mode="expression", variables="P,R"))
    )
    data = data_for(
        {"a": symbolic(1), "v": matrix_to_json([9, 9]), "point": symbolic("P")},
        {"a": symbolic(2), "v": matrix_to_json([1, 2]), "point": symbolic("P+R")},
    )
    data["panel"] = "submission"
    rendered = lxml.html.fragment_fromstring(linear.render(source, data))
    latex = rendered.find(".//span[@class='pl-linear-input-rendered-answer']")
    assert latex is not None
    assert latex.text == (r"\(2\,\begin{bmatrix}1 \\ 2\end{bmatrix} + P + R\)")
    assert rendered.find(".//pl-symbolic-input") is None


def test_invalid_submission_keeps_native_field_feedback() -> None:
    source = root(vector("v"))
    data = data_for({"v": matrix_to_json([1, 2])}, {"v": matrix_to_json([1, 2])})
    data["panel"] = "submission"
    data["format_errors"]["__pl_linear_v_r1_c1"] = "Invalid expression"
    rendered = lxml.html.fragment_fromstring(linear.render(source, data))
    assert rendered.find(".//span[@class='pl-linear-input-rendered-answer']") is None
    assert len(rendered.findall(".//pl-symbolic-input")) == 2


@pytest.mark.parametrize(
    "children,match",
    [
        (vector("v") + vector("w"), "one direct"),
        (summand(vector("v"), scalar("a") + scalar("b")), "at most one prefix"),
        (summand(vector("v"), suffix=scalar("a") + scalar("b")), "at most one prefix"),
        (summand(vector("v")) + summand(vector("v")), "Duplicate"),
        (summand(vector("v")) + summand(vector("w", length=3)), "same kind and shape"),
        (summand(scalar("a")), "exactly one"),
        (vector("v", mode="expression"), "basis-variables"),
    ],
)
def test_invalid_structure(children: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        linear._Config.parse(root(children))


def test_grouped_prepare_and_parse(monkeypatch: pytest.MonkeyPatch) -> None:
    source = root(vector("v"), "component")
    data = data_for({"v": matrix_to_json([2, 3])}, {})
    seen: list[str] = []

    def native(phase, fields, data):
        seen.append(phase)
        if phase == "parse":
            data["submitted_answers"][fields[0].name] = symbolic(2)
            data["submitted_answers"][fields[1].name] = symbolic(3)

    monkeypatch.setattr(linear, "_native", native)
    linear.prepare(source, data)
    assert all(
        field in data["correct_answers"]
        for field in ("__pl_linear_v_r1_c1", "__pl_linear_v_r2_c1")
    )
    linear.parse(source, data)
    assert data["submitted_answers"]["v"] == matrix_to_json([2, 3])
    assert seen == ["prepare", "parse"]


def test_invalid_component_does_not_publish_grouped_submission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = root(vector("v"), "component")
    data = data_for({"v": matrix_to_json([2, 3])}, {"v": matrix_to_json([2, 3])})

    def native(phase, fields, data):
        data["submitted_answers"][fields[0].name] = symbolic(2)
        data["format_errors"][fields[1].name] = "Invalid expression"

    monkeypatch.setattr(linear, "_native", native)
    linear.parse(source, data)
    assert "v" not in data["submitted_answers"]
    assert "v" in data["format_errors"]


def test_component_aggregates_cell_scores(monkeypatch: pytest.MonkeyPatch) -> None:
    source = root(vector("v"), "component")
    data = data_for({"v": matrix_to_json([1, 2])}, {"v": matrix_to_json([1, 9])})

    def native(phase, fields, data):
        data["partial_scores"][fields[0].name] = {"score": 1, "weight": 1}
        data["partial_scores"][fields[1].name] = {"score": 0, "weight": 1}

    monkeypatch.setattr(linear, "_native", native)
    linear.grade(source, data)
    assert data["partial_scores"]["v"]["score"] == 0.5
    assert not any(name.startswith("__pl_linear") for name in data["partial_scores"])


def test_total_combines_independent_summands(monkeypatch: pytest.MonkeyPatch) -> None:
    source = root(
        summand(vector("v"), scalar("a"), scalar("b"))
        + summand(vector("point", mode="expression", variables="P,t"), scalar("c"))
    )
    correct = {
        "a": symbolic(2),
        "b": symbolic(3),
        "v": matrix_to_json([1, 2]),
        "c": symbolic(1),
        "point": symbolic("P"),
    }
    submitted = {
        "a": symbolic(1),
        "b": symbolic(2),
        "v": matrix_to_json([3, 6]),
        "c": symbolic(2),
        "point": symbolic("P/2"),
    }
    data = data_for(correct, submitted)
    monkeypatch.setattr(linear, "_native", lambda *args: None)
    linear.grade(source, data)
    assert all(data["partial_scores"][name]["score"] == 1 for name in correct)
    data["submitted_answers"]["point"] = symbolic("P")
    linear.grade(source, data)
    assert all(data["partial_scores"][name]["score"] == 0 for name in correct)


def test_matrix_expression_and_colinear(monkeypatch: pytest.MonkeyPatch) -> None:
    markup = '<pl-matrix answers-name="A" rows="2" columns="2" mode="expression" variables="M"></pl-matrix>'
    source = root(markup, "colinear")
    data = data_for({"A": symbolic("M")}, {"A": symbolic("2*M")})
    monkeypatch.setattr(linear, "_native", lambda *args: None)
    linear.grade(source, data)
    assert data["partial_scores"]["A"]["score"] == 1
    data["submitted_answers"]["A"] = symbolic(0)
    linear.grade(source, data)
    assert data["partial_scores"]["A"]["score"] == 0


def test_expression_rejects_nonlinear_submission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = root(vector("point", mode="expression", variables="P,Q"))
    data = data_for(
        {"point": symbolic("P")},
        {"point": pl.sympy_to_json(sp.Symbol("P") * sp.Symbol("Q"))},
    )
    monkeypatch.setattr(linear, "_native", lambda *args: None)
    linear.grade(source, data)
    assert data["partial_scores"]["point"]["score"] == 0


def test_expression_accepts_scalar_coefficients_outside_basis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    operand = '<pl-vector answers-name="point" length="2" mode="expression" variables="P,Q,t" basis-variables="P,Q"></pl-vector>'
    source = root(operand)
    P, Q, t = sp.symbols("P Q t")
    data = data_for({"point": symbolic(P + t * Q)}, {"point": symbolic(t * Q + P)})
    monkeypatch.setattr(linear, "_native", lambda *args: None)
    linear.prepare(source, data)
    linear.grade(source, data)
    assert data["partial_scores"]["point"]["score"] == 1


def test_exact_requires_each_field_even_when_total_matches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = root(summand(vector("v"), scalar("a")), "exact")
    data = data_for(
        {"a": symbolic(2), "v": matrix_to_json([1, 2])},
        {"a": symbolic(1), "v": matrix_to_json([2, 4])},
    )
    monkeypatch.setattr(linear, "_native", lambda *args: None)
    linear.grade(source, data)
    assert data["partial_scores"]["a"]["score"] == 0
    assert data["partial_scores"]["v"]["score"] == 0


def test_zero_expression_reference_generates_linear_incorrect_submission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = root(vector("point", mode="expression", variables="P"))
    data = data_for({"point": symbolic(0)}, {})
    test_data = cast(pl.ElementTestData, data)
    test_data["test_type"] = "incorrect"
    monkeypatch.setattr(linear, "_native", lambda *args: None)
    linear.test(source, test_data)
    assert test_data["raw_submitted_answers"]["point"] == "P"


def test_total_requires_scalar_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    source = root(summand(vector("v"), scalar("a")))
    data = data_for({"v": matrix_to_json([1, 2])}, {})
    monkeypatch.setattr(linear, "_native", lambda *args: None)
    with pytest.raises(
        ValueError, match="requires a finite symbolic correct answer for a"
    ):
        linear.prepare(source, data)


def test_total_matches_symbols_across_fields_despite_assumptions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t_real = sp.Symbol("t", real=True)
    t_plain = sp.Symbol("t")
    source = root(summand(vector("v"), scalar("a")))
    data = data_for(
        {"a": symbolic(t_real), "v": matrix_to_json([1, 2])},
        {"a": symbolic(1), "v": matrix_to_json([t_plain, 2 * t_plain])},
    )
    monkeypatch.setattr(linear, "_native", lambda *args: None)
    linear.grade(source, data)
    assert data["partial_scores"]["a"]["score"] == 1
    assert data["partial_scores"]["v"]["score"] == 1


def test_expression_reference_accepts_assumed_basis_symbol(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = root(vector("point", mode="expression", variables="P"))
    data = data_for({"point": symbolic(sp.Symbol("P", real=True))}, {})
    monkeypatch.setattr(linear, "_native", lambda *args: None)
    linear.prepare(source, data)


def test_component_name_is_registered_and_conflicts_are_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = root(vector("v"), "component")
    data = data_for({"v": matrix_to_json([1, 2])}, {})
    monkeypatch.setattr(linear, "_native", lambda *args: None)
    linear.prepare(source, data)
    assert data["answers_names"]["v"] is True
    duplicate = data_for({"v": matrix_to_json([1, 2])}, {})
    duplicate["answers_names"]["v"] = True
    with pytest.raises(KeyError, match="Duplicate"):
        linear.prepare(source, duplicate)


def test_component_without_reference_allows_custom_grading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = root(vector("v"), "component")
    data = data_for({}, {})
    monkeypatch.setattr(linear, "_native", lambda *args: None)
    linear.prepare(source, data)
    assert "v" in data["answers_names"]
    assert not any(
        name.startswith("__pl_linear_v_") for name in data["correct_answers"]
    )


def test_expression_inline_correct_answer_is_checked_after_native_prepare(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = root(
        '<pl-vector answers-name="v" length="2" mode="expression" variables="P" correct-answer="P"></pl-vector>'
    )
    data = data_for({}, {})

    def native(phase, fields, data):
        assert phase == "prepare"
        data["correct_answers"]["v"] = symbolic("P")

    monkeypatch.setattr(linear, "_native", native)
    linear.prepare(source, data)


def test_invalid_component_case_includes_public_format_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = root(vector("v"), "component")
    test_data = cast(pl.ElementTestData, data_for({"v": matrix_to_json([1, 2])}, {}))
    test_data["test_type"] = "invalid"

    def native(phase, fields, data):
        data["format_errors"][fields[0].name] = "Invalid expression"

    monkeypatch.setattr(linear, "_native", native)
    linear.test(source, test_data)
    assert "v" in test_data["format_errors"]


def test_timeout_error_reaches_rendered_native_field(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = root(vector("v"))
    data = data_for({"v": matrix_to_json([1, 2])}, {"v": matrix_to_json([1, 2])})
    monkeypatch.setattr(linear, "_native", lambda *args: None)
    monkeypatch.setattr(linear, "_result_correct", lambda *args: False)

    class TimedOut:
        state = linear.TimeoutState.TIMED_OUT

        def __init__(self, seconds):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(linear, "SignalTimeout", TimedOut)
    linear.grade(source, data)
    message = data["format_errors"]["v"]
    assert "converge" in message
    assert data["format_errors"]["__pl_linear_v_r1_c1"] == message
