from __future__ import annotations

import math
import os
import sys
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Literal, cast

import chevron
import lxml.html
import prairielearn as pl
import prairielearn.sympy_utils as psu
import sympy as sp
from plutil import eq, vectors
from prairielearn.internal import question_phases
from prairielearn.timeout_utils import SignalTimeout, TimeoutState

TEMPLATE_PATH = Path(__file__).with_suffix(".mustache")
SUBSCRIPT_DIGITS = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


class _GradingMethod(Enum):
    COMPONENT = "component"
    EXACT = "exact"
    TOTAL = "total"
    COLINEAR = "colinear"


@dataclass(frozen=True, slots=True)
class _Field:
    name: str
    element: lxml.html.HtmlElement
    weight: int = 1


@dataclass(frozen=True, slots=True)
class _Operand:
    element: lxml.html.HtmlElement
    kind: Literal["vector", "matrix"]
    mode: Literal["components", "expression"]
    rows: int
    columns: int
    fields: tuple[_Field, ...]

    @property
    def name(self) -> str:
        return pl.get_string_attrib(self.element, "answers-name")

    @property
    def weight(self) -> int:
        return pl.get_integer_attrib(self.element, "weight", 1)

    @property
    def shape(self) -> tuple[int, int]:
        return self.rows, self.columns

    @property
    def basis_symbols(self) -> tuple[sp.Symbol, ...]:
        declared = pl.get_string_attrib(self.element, "basis-variables", None)
        if declared is None:
            declared = pl.get_string_attrib(self.element, "variables", None)
        return tuple(sp.Symbol(name) for name in psu.get_items_list(declared))


@dataclass(frozen=True, slots=True)
class _Summand:
    operand: _Operand
    prefix: _Field | None = None
    suffix: _Field | None = None

    @property
    def fields(self) -> tuple[_Field, ...]:
        return (
            *((self.prefix,) if self.prefix is not None else ()),
            *self.operand.fields,
            *((self.suffix,) if self.suffix is not None else ()),
        )


def _children(element: lxml.html.HtmlElement) -> list[lxml.html.HtmlElement]:
    if (element.text or "").strip() or any(
        (child.tail or "").strip() for child in element
    ):
        raise ValueError("Put instructions outside pl-linear-input.")
    return [child for child in element if isinstance(child.tag, str)]


def _field_element(
    element: lxml.html.HtmlElement, name: str, *, initial: str | None = None
) -> lxml.html.HtmlElement:
    native = deepcopy(element)
    native.tag = "pl-symbolic-input"
    for attribute in (
        "length",
        "orientation",
        "rows",
        "columns",
        "mode",
        "basis-variables",
    ):
        native.attrib.pop(attribute, None)
    native.set("answers-name", name)
    native.set("formula-editor", "true")
    if initial is not None and "initial-value" not in native.attrib:
        native.set("initial-value", initial)
    return native


def _scalar(element: lxml.html.HtmlElement) -> _Field:
    if element.tag != "pl-scalar" or _children(element):
        raise ValueError("A scalar must be an empty pl-scalar element.")
    name = pl.get_string_attrib(element, "answers-name", "").strip()
    if not name:
        raise ValueError("Every scalar needs an answers-name.")
    if name.startswith("__pl_linear_"):
        raise ValueError("answers-name uses a reserved prefix.")
    weight = pl.get_integer_attrib(element, "weight", 1)
    if weight < 0:
        raise ValueError("weight must be nonnegative.")
    return _Field(name, _field_element(element, name, initial="1"), weight)


def _operand(element: lxml.html.HtmlElement) -> _Operand:
    if element.tag not in {"pl-vector", "pl-matrix"}:
        raise ValueError("A summand needs one pl-vector or pl-matrix.")
    name = pl.get_string_attrib(element, "answers-name", "").strip()
    if not name:
        raise ValueError("Every vector or matrix needs an answers-name.")
    if name.startswith("__pl_linear_"):
        raise ValueError("answers-name uses a reserved prefix.")
    mode = pl.get_string_attrib(element, "mode", "components")
    if mode not in {"components", "expression"}:
        raise ValueError("mode must be components or expression.")
    kind: Literal["vector", "matrix"] = (
        "vector" if element.tag == "pl-vector" else "matrix"
    )
    if kind == "vector":
        length = pl.get_integer_attrib(element, "length")
        orientation = pl.get_string_attrib(element, "orientation", "column")
        if length < 1 or orientation not in {"row", "column"}:
            raise ValueError(
                "A vector needs a positive length and row or column orientation."
            )
        rows, columns = (1, length) if orientation == "row" else (length, 1)
        if "rows" in element.attrib or "columns" in element.attrib:
            raise ValueError("Use length and orientation on pl-vector.")
    else:
        rows = pl.get_integer_attrib(element, "rows")
        columns = pl.get_integer_attrib(element, "columns")
        if rows < 1 or columns < 1:
            raise ValueError("A matrix needs positive rows and columns.")
        if "length" in element.attrib or "orientation" in element.attrib:
            raise ValueError("Use rows and columns on pl-matrix.")
    weight = pl.get_integer_attrib(element, "weight", 1)
    if weight < 0:
        raise ValueError("weight must be nonnegative.")
    if _children(element):
        raise ValueError(
            "pl-vector and pl-matrix generate their editors; do not add cell children."
        )
    if mode == "expression":
        names = psu.get_items_list(pl.get_string_attrib(element, "variables", None))
        basis = (
            psu.get_items_list(pl.get_string_attrib(element, "basis-variables", None))
            if "basis-variables" in element.attrib
            else names
        )
        if not basis or len(basis) != len(set(basis)) or not set(basis).issubset(names):
            raise ValueError(
                "Expression operands need distinct basis-variables included in variables."
            )
        fields = (_Field(name, _field_element(element, name), weight),)
    else:
        if "basis-variables" in element.attrib:
            raise ValueError("basis-variables is only for expression mode.")
        fields_list = []
        for index in range(rows * columns):
            field_name = (
                f"__pl_linear_{name}_r{index // columns + 1}_c{index % columns + 1}"
            )
            native = _field_element(element, field_name)
            native.attrib.pop("weight", None)
            fields_list.append(_Field(field_name, native, 0))
        fields = tuple(fields_list)
    return _Operand(
        element,
        kind,
        cast(Literal["components", "expression"], mode),
        rows,
        columns,
        fields,
    )


def _summand(element: lxml.html.HtmlElement) -> _Summand:
    children = _children(element)
    if not children or len(children) > 3:
        raise ValueError(
            "A summand needs one operand and at most one scalar on each side."
        )
    operands = [
        index
        for index, child in enumerate(children)
        if child.tag in {"pl-vector", "pl-matrix"}
    ]
    if len(operands) != 1:
        raise ValueError("A summand needs exactly one vector or matrix operand.")
    index = operands[0]
    if (
        index > 1
        or len(children) - index - 1 > 1
        or any(
            child.tag != "pl-scalar" for i, child in enumerate(children) if i != index
        )
    ):
        raise ValueError("A summand allows at most one prefix and one suffix scalar.")
    return _Summand(
        _operand(children[index]),
        _scalar(children[0]) if index == 1 else None,
        _scalar(children[-1]) if index < len(children) - 1 else None,
    )


@dataclass(frozen=True, slots=True)
class _Config:
    element: lxml.html.HtmlElement
    summands: tuple[_Summand, ...]

    @classmethod
    def parse(cls, html: str) -> _Config:
        element = lxml.html.fragment_fromstring(html)
        pl.check_attribs(
            element,
            required_attribs=["aria-label"],
            optional_attribs=[
                "label",
                "suffix",
                "latex-leader",
                "latex-follower",
                "display",
                "show-help-text",
                "brackets",
                "placeholder",
                "grading-method",
            ],
        )
        if (
            element.tag != "pl-linear-input"
            or not pl.get_string_attrib(element, "aria-label").strip()
        ):
            raise ValueError("pl-linear-input needs a nonblank aria-label.")
        if pl.get_string_attrib(element, "display", "inline") not in {
            "inline",
            "block",
        }:
            raise ValueError("display must be inline or block.")
        if pl.get_string_attrib(element, "brackets", "square") not in {
            "square",
            "round",
            "angle",
            "bar",
            "barbar",
            "none",
        }:
            raise ValueError("Invalid brackets.")
        pl.get_boolean_attrib(element, "show-help-text", True)
        pl.get_enum_attrib(
            element, "grading-method", _GradingMethod, _GradingMethod.COMPONENT
        )
        children = _children(element)
        if len(children) == 1 and children[0].tag in {"pl-vector", "pl-matrix"}:
            summands = (_Summand(_operand(children[0])),)
        elif children and all(child.tag == "pl-summand" for child in children):
            summands = tuple(_summand(child) for child in children)
        else:
            raise ValueError(
                "Use one direct operand or one or more pl-summand children."
            )
        shape = summands[0].operand.shape
        kind = summands[0].operand.kind
        names: set[str] = set()
        for summand in summands:
            if summand.operand.shape != shape or summand.operand.kind != kind:
                raise ValueError(
                    "All summand operands must have the same kind and shape."
                )
            for name in (
                summand.operand.name,
                *(
                    field.name
                    for field in (summand.prefix, summand.suffix)
                    if field is not None
                ),
            ):
                if name in names:
                    raise ValueError(f"Duplicate answers-name {name!r}.")
                names.add(name)
        return cls(element, summands)

    @property
    def native_fields(self) -> tuple[_Field, ...]:
        return tuple(field for summand in self.summands for field in summand.fields)

    @property
    def public_fields(self) -> tuple[_Field | _Operand, ...]:
        return tuple(
            field
            for summand in self.summands
            for field in (summand.prefix, summand.operand, summand.suffix)
            if field is not None
        )

    @property
    def method(self) -> _GradingMethod:
        return pl.get_enum_attrib(
            self.element, "grading-method", _GradingMethod, _GradingMethod.COMPONENT
        )


def _native(
    phase: Literal["prepare", "parse", "grade", "test"],
    fields: Sequence[_Field],
    data: pl.QuestionData | pl.ElementTestData,
) -> None:
    markup = "".join(
        cast(
            str, lxml.html.tostring(field.element, encoding="unicode", with_tail=False)
        )
        for field in fields
    )
    context: question_phases.RenderContext = {
        "html": markup,
        "elements": {
            "pl-symbolic-input": {
                "name": "pl-symbolic-input",
                "controller": "pl-symbolic-input.py",
                "type": "core",
            }
        },
        "element_extensions": {},
        "course_path": str(TEMPLATE_PATH.parents[2]),
    }
    directory, search_path = Path.cwd(), sys.path.copy()
    options = data["options"].copy()
    extensions = data.get("extensions")
    try:
        question_phases.process(phase, cast(dict[str, Any], data), context)
    finally:
        os.chdir(directory)
        sys.path[:] = search_path
        data["options"].clear()
        data["options"].update(options)
        if extensions is None:
            data.pop("extensions", None)
        else:
            data["extensions"] = extensions


def _expression(element: lxml.html.HtmlElement, value: Any) -> sp.Expr | None:
    if value is None or value == "":
        return None
    try:
        if isinstance(value, str):
            result = psu.convert_string_to_sympy(
                value,
                psu.get_items_list(pl.get_string_attrib(element, "variables", None)),
                allow_complex=pl.get_boolean_attrib(element, "allow-complex", False),
                allow_trig_functions=pl.get_boolean_attrib(
                    element, "allow-trig-functions", True
                ),
                custom_functions=psu.get_items_list(
                    pl.get_string_attrib(element, "custom-functions", None)
                ),
                simplify_expression=pl.get_boolean_attrib(
                    element, "display-simplified-expression", True
                ),
            )
        else:
            result = psu.json_to_sympy(
                value,
                allow_complex=pl.get_boolean_attrib(element, "allow-complex", False),
                allow_trig_functions=pl.get_boolean_attrib(
                    element, "allow-trig-functions", True
                ),
                simplify_expression=pl.get_boolean_attrib(
                    element, "display-simplified-expression", True
                ),
            )
    except (TypeError, ValueError, psu.BaseSympyError):
        return None
    if not isinstance(result, sp.Expr) or result.has(sp.nan, sp.oo, -sp.oo, sp.zoo):
        return None
    # Native inputs may restore per-field SymPy assumptions. A symbol has one
    # meaning throughout the combined expression, regardless of which field
    # supplied it. Preserve Dummy coordinates created later for basis symbols.
    return cast(
        sp.Expr,
        result.xreplace(
            {
                symbol: sp.Symbol(symbol.name)
                for symbol in result.free_symbols
                if type(symbol) is sp.Symbol
            }
        ),
    )


def _grouped(operand: _Operand, value: Any) -> list[sp.Expr] | None:
    if (
        not isinstance(value, dict)
        or value.get("_type") != "symbolic_matrix"
        or type(value.get("_version")) is not int
        or value["_version"] != 1
        or value.get("_shape") != [operand.rows, operand.columns]
    ):
        return None
    rows = value.get("_value")
    if not isinstance(rows, list) or len(rows) != operand.rows:
        return None
    values = []
    for row in rows:
        if not isinstance(row, list) or len(row) != operand.columns:
            return None
        for entry in row:
            expression = _expression(operand.element, entry)
            if expression is None:
                return None
            values.append(expression)
    return values


def _linear_components(
    operand: _Operand,
    expression: sp.Expr,
    symbols: dict[sp.Symbol, tuple[sp.Dummy, ...]],
) -> list[sp.Expr] | None:
    basis = operand.basis_symbols
    try:
        polynomial = sp.Poly(expression, *basis)
    except sp.PolynomialError:
        return None
    if polynomial.total_degree() > 1 or polynomial.coeff_monomial(1) != 0:
        return None
    values: list[sp.Expr] = [sp.S.Zero] * (operand.rows * operand.columns)
    for symbol in basis:
        coefficient = polynomial.coeff_monomial(symbol)
        coordinates = symbols.setdefault(symbol, tuple(sp.Dummy() for _ in values))
        values = [
            value + coefficient * coordinate
            for value, coordinate in zip(values, coordinates)
        ]
    return values


def _operand_values(
    operand: _Operand,
    answers: dict[str, Any],
    symbols: dict[sp.Symbol, tuple[sp.Dummy, ...]],
) -> list[sp.Expr] | None:
    if operand.mode == "components":
        return _grouped(operand, answers.get(operand.name))
    expression = _expression(operand.element, answers.get(operand.name))
    return (
        None if expression is None else _linear_components(operand, expression, symbols)
    )


def _effective(
    config: _Config,
    answers: dict[str, Any],
    symbols: dict[sp.Symbol, tuple[sp.Dummy, ...]],
) -> list[sp.Expr] | None:
    total: list[sp.Expr] = [sp.S.Zero] * (
        config.summands[0].operand.rows * config.summands[0].operand.columns
    )
    for summand in config.summands:
        values = _operand_values(summand.operand, answers, symbols)
        if values is None:
            return None
        factor = sp.S.One
        for scalar in (summand.prefix, summand.suffix):
            if scalar is not None:
                value = _expression(scalar.element, answers.get(scalar.name))
                if value is None:
                    return None
                factor *= value
        total = [result + factor * value for result, value in zip(total, values)]
    return (
        None
        if any(value.has(sp.nan, sp.oo, -sp.oo, sp.zoo) for value in total)
        else total
    )


def _split_correct(config: _Config, data: pl.QuestionData | pl.ElementTestData) -> None:
    answers = data["correct_answers"]
    for summand in config.summands:
        operand = summand.operand
        if operand.mode != "components":
            continue
        if operand.name not in answers:
            if config.method is _GradingMethod.COMPONENT:
                continue
            raise ValueError(
                f"{config.method.value} grading requires a correct answer for {operand.name}."
            )
        values = _grouped(operand, answers[operand.name])
        if values is None:
            raise ValueError(f"Invalid grouped correct answer for {operand.name}.")
        for field, value in zip(operand.fields, values):
            answers[field.name] = pl.sympy_to_json(value, allow_complex=True)


def _validate_correct(
    config: _Config, data: pl.QuestionData | pl.ElementTestData
) -> None:
    answers = data["correct_answers"]
    for summand in config.summands:
        operand = summand.operand
        if operand.mode == "expression" and operand.name in answers:
            expression = _expression(operand.element, answers[operand.name])
            if (
                expression is None
                or _linear_components(operand, expression, {}) is None
            ):
                raise ValueError(
                    f"Expression answer for {operand.name} must be linear in basis-variables."
                )
        for scalar in (summand.prefix, summand.suffix):
            if (
                scalar is not None
                and config.method is not _GradingMethod.COMPONENT
                and _expression(scalar.element, answers.get(scalar.name)) is None
            ):
                raise ValueError(
                    f"{config.method.value} grading requires a finite symbolic correct answer for {scalar.name}."
                )
        if (
            operand.mode == "expression"
            and operand.name not in answers
            and config.method is not _GradingMethod.COMPONENT
        ):
            raise ValueError(
                f"{config.method.value} grading requires a correct answer for {operand.name}."
            )


def prepare(element_html: str, data: pl.QuestionData) -> None:
    config = _Config.parse(element_html)
    for summand in config.summands:
        if summand.operand.mode == "components":
            pl.check_answers_names(data, summand.operand.name)
    _split_correct(config, data)
    _native("prepare", config.native_fields, data)
    _validate_correct(config, data)


def parse(element_html: str, data: pl.QuestionData) -> None:
    config = _Config.parse(element_html)
    _native("parse", config.native_fields, data)
    for summand in config.summands:
        operand = summand.operand
        if operand.mode != "components":
            continue
        data["format_errors"].pop(operand.name, None)
        values = [
            _expression(field.element, data["submitted_answers"].get(field.name))
            for field in operand.fields
        ]
        if any(value is None for value in values) or any(
            field.name in data["format_errors"] for field in operand.fields
        ):
            data["submitted_answers"].pop(operand.name, None)
            if any(field.name in data["format_errors"] for field in operand.fields):
                data["format_errors"][operand.name] = (
                    "One or more components are invalid."
                )
            continue
        rows = [
            values[i : i + operand.columns]
            for i in range(0, len(values), operand.columns)
        ]
        data["submitted_answers"][operand.name] = {
            "_type": "symbolic_matrix",
            "_version": 1,
            "_shape": [operand.rows, operand.columns],
            "_value": [
                [
                    pl.sympy_to_json(cast(sp.Expr, value), allow_complex=True)
                    for value in row
                ]
                for row in rows
            ],
        }


def _result_correct(config: _Config, data: pl.QuestionData) -> bool:
    symbols: dict[sp.Symbol, tuple[sp.Dummy, ...]] = {}
    correct = _effective(config, data["correct_answers"], symbols)
    submitted = _effective(config, data["submitted_answers"], symbols)
    if correct is None or submitted is None:
        return False
    if config.method is _GradingMethod.TOTAL:
        return all(eq(a, b) for a, b in zip(correct, submitted))
    if vectors.is_zero(correct):
        return vectors.is_zero(submitted)
    return vectors.are_parallel(correct, submitted)


def _public_scores(config: _Config, data: pl.QuestionData | pl.ElementTestData) -> None:
    for summand in config.summands:
        operand = summand.operand
        if operand.mode == "components":
            parts = [
                data["partial_scores"].pop(field.name, None) for field in operand.fields
            ]
            score = sum(
                float(part.get("score") or 0) for part in parts if part is not None
            ) / len(parts)
            data["partial_scores"][operand.name] = {
                "score": score,
                "weight": operand.weight,
            }


def _uniform_score(
    config: _Config, data: pl.QuestionData | pl.ElementTestData, correct: bool
) -> None:
    for field in config.public_fields:
        data["partial_scores"].setdefault(
            field.name, {"score": 0.0, "weight": field.weight}
        )["score"] = float(correct)


def grade(element_html: str, data: pl.QuestionData) -> None:
    config = _Config.parse(element_html)
    _native("grade", config.native_fields, data)
    _public_scores(config, data)
    if config.method is _GradingMethod.COMPONENT:
        return
    has_error = any(
        field.name in data["format_errors"] for field in config.native_fields
    ) or any(field.name in data["format_errors"] for field in config.public_fields)
    correct = not has_error and all(
        data["partial_scores"].get(field.name, {}).get("score") == 1
        for field in config.public_fields
    )
    if (
        config.method in {_GradingMethod.TOTAL, _GradingMethod.COLINEAR}
        and not has_error
    ):
        with SignalTimeout(3) as timeout:
            correct = _result_correct(config, data)
        if timeout.state == TimeoutState.TIMED_OUT:
            message = "Your answer did not converge; try simpler expressions."
            data["format_errors"][config.public_fields[0].name] = message
            data["format_errors"][config.native_fields[0].name] = message
            correct = False
    _uniform_score(config, data, correct)


def test(element_html: str, data: pl.ElementTestData) -> None:
    config = _Config.parse(element_html)
    _split_correct(config, data)
    _native("test", config.native_fields, data)
    _validate_correct(config, data)
    for summand in config.summands:
        operand = summand.operand
        if operand.mode == "components":
            # The component inputs are private; the test harness tracks the
            # grouped public answer name.
            data["raw_submitted_answers"][operand.name] = "grouped components"
            if data["test_type"] == "invalid":
                data["format_errors"][operand.name] = (
                    "One or more components are invalid."
                )
    if data["test_type"] == "incorrect" and config.method in {
        _GradingMethod.TOTAL,
        _GradingMethod.COLINEAR,
    }:
        reference = _effective(config, data["correct_answers"], {})
        reference_zero = reference is not None and vectors.is_zero(reference)
        first_operand = config.summands[0].operand
        first_name = first_operand.fields[0].name
        for field in config.native_fields:
            is_scalar = any(
                field is scalar
                for summand in config.summands
                for scalar in (summand.prefix, summand.suffix)
            )
            if is_scalar:
                raw = "1"
            elif reference_zero and field.name == first_name:
                raw = (
                    first_operand.basis_symbols[0].name
                    if first_operand.mode == "expression"
                    else "1"
                )
            else:
                raw = "0"
            data["raw_submitted_answers"][field.name] = raw
            data["raw_submitted_answers"].pop(f"{field.name}-latex", None)
    _public_scores(config, data)
    _uniform_score(config, data, data["test_type"] == "correct")


def _score_badge(config: _Config, data: pl.QuestionData) -> dict[str, Any] | None:
    if data.get("panel") == "answer":
        return None
    weighted, total = 0.0, 0.0
    for field in config.public_fields:
        part = data.get("partial_scores", {}).get(field.name)
        if part is None or part.get("score") is None:
            return None
        score, weight = (
            float(part["score"] or 0),
            float(part.get("weight", field.weight) or 0),
        )
        if not math.isfinite(score) or not math.isfinite(weight) or weight < 0:
            return None
        weighted += score * weight
        total += weight
    if total <= 0:
        return None
    key, value = pl.determine_score_params(weighted / total)
    return {key: value}


def _response_latex(config: _Config, data: pl.QuestionData) -> str | None:
    panel = data.get("panel")
    if panel not in {"answer", "submission"}:
        return None
    if panel == "submission" and any(
        field.name in data.get("format_errors", {})
        for field in (*config.native_fields, *config.public_fields)
    ):
        return None
    answers = (
        data["correct_answers"] if panel == "answer" else data["submitted_answers"]
    )
    brackets = pl.get_string_attrib(config.element, "brackets", "square")
    environment = {
        "square": "bmatrix",
        "round": "pmatrix",
        "angle": "matrix",
        "bar": "vmatrix",
        "barbar": "Vmatrix",
        "none": "matrix",
    }[brackets]
    terms = []
    for summand in config.summands:
        operand = summand.operand
        if operand.mode == "components":
            values = _grouped(operand, answers.get(operand.name))
            if values is None:
                return None
            rows = [
                " & ".join(sp.latex(value) for value in values[i : i + operand.columns])
                for i in range(0, len(values), operand.columns)
            ]
            matrix = (
                rf"\begin{{{environment}}}"
                + r" \\ ".join(rows)
                + rf"\end{{{environment}}}"
            )
            operand_latex = (
                rf"\left\langle {matrix}\right\rangle"
                if brackets == "angle"
                else matrix
            )
        else:
            expression = _expression(operand.element, answers.get(operand.name))
            if expression is None:
                return None
            operand_latex = sp.latex(expression)
            if expression.is_Add and (summand.prefix or summand.suffix):
                operand_latex = rf"\left({operand_latex}\right)"
        factors = []
        for scalar in (summand.prefix, summand.suffix):
            if scalar is None:
                factors.append(None)
                continue
            value = _expression(scalar.element, answers.get(scalar.name))
            if value is None:
                return None
            latex = sp.latex(value)
            factors.append(rf"\left({latex}\right)" if value.is_Add else latex)
        terms.append(
            r"\,".join(part for part in (factors[0], operand_latex, factors[1]) if part)
        )
    return " + ".join(terms)


def render(element_html: str, data: pl.QuestionData) -> str:
    config = _Config.parse(element_html)
    question = data.get("panel", "question") == "question"
    inline = pl.get_string_attrib(config.element, "display", "inline") == "inline"
    help_text = pl.get_boolean_attrib(config.element, "show-help-text", True)
    label = pl.get_string_attrib(config.element, "aria-label")
    root_placeholder = pl.get_string_attrib(config.element, "placeholder", None)
    last = config.native_fields[-1].name

    def rendered(
        field: _Field, description: str, placeholder: str | None = None
    ) -> dict[str, Any]:
        native = deepcopy(field.element)
        size = pl.get_integer_attrib(native, "size", 14)
        native.set("display", "inline")
        native.set("size", str(size))
        native.set("show-score", "false")
        help_source = field.name == last
        native.set("show-help-text", str(help_text and help_source).lower())
        if not native.get("aria-label", "").strip():
            native.set("aria-label", f"{label}, {description}")
        if placeholder is not None and "placeholder" not in native.attrib:
            native.set("placeholder", placeholder)
        return {
            "input": lxml.html.tostring(native, encoding="unicode", with_tail=False),
            "min_width": f"max(6rem, {size}ch)" if question else "0",
            "help_source": help_source,
        }

    summands = []
    for ordinal, summand in enumerate(config.summands, 1):
        operand = summand.operand
        prefix = (
            rendered(summand.prefix, f"summand {ordinal}, prefix scalar")
            if summand.prefix
            else None
        )
        suffix = (
            rendered(summand.suffix, f"summand {ordinal}, suffix scalar")
            if summand.suffix
            else None
        )
        if operand.mode == "expression":
            expression = rendered(
                operand.fields[0], f"summand {ordinal}, {operand.kind} expression"
            )
            grid = None
        else:
            cells = []
            for index, field in enumerate(operand.fields):
                row, column = divmod(index, operand.columns)
                indices = [
                    str(i)
                    for i, n in ((row + 1, operand.rows), (column + 1, operand.columns))
                    if n > 1
                ]
                placeholder = root_placeholder or (
                    "v" if operand.kind == "vector" else "a"
                ) + " ".join(indices).translate(SUBSCRIPT_DIGITS)
                placeholder = placeholder.replace("[[row]]", str(row + 1)).replace(
                    "[[col]]", str(column + 1)
                )
                cells.append(
                    rendered(
                        field,
                        f"summand {ordinal}, row {row + 1} of {operand.rows}, column {column + 1} of {operand.columns}",
                        placeholder,
                    )
                )
            grid = {
                "cells": cells,
                "brackets": pl.get_string_attrib(config.element, "brackets", "square"),
                "grid_columns": f"repeat({operand.columns}, {'minmax(10rem, 1fr)' if question and not inline else 'max-content'})",
            }
            expression = None
        summands.append(
            {
                "plus": ordinal > 1,
                "prefix": prefix,
                "suffix": suffix,
                "grid": grid,
                "expression": expression,
            }
        )
    control_id = f"pl-linear-input-{pl.get_uuid()}"
    with TEMPLATE_PATH.open(encoding="utf-8") as template:
        return chevron.render(
            template,
            {
                "control_id": control_id,
                "aria_label": label,
                "inline": inline,
                "question": question,
                "show_label": bool(pl.get_string_attrib(config.element, "label", "")),
                "label": pl.get_string_attrib(config.element, "label", ""),
                "show_suffix": bool(pl.get_string_attrib(config.element, "suffix", "")),
                "suffix": pl.get_string_attrib(config.element, "suffix", ""),
                "suffix_id": f"{control_id}-suffix",
                "latex_leader": pl.get_string_attrib(
                    config.element, "latex-leader", ""
                ),
                "latex_follower": pl.get_string_attrib(
                    config.element, "latex-follower", ""
                ),
                "response_latex": _response_latex(config, data),
                "summands": summands,
                "show_keyboard": question and data.get("editable", True),
                "show_help": question and help_text,
                "show_actions": question and (data.get("editable", True) or help_text),
                "stack_actions": len(config.native_fields) > 1,
                "score_badge": _score_badge(config, data),
            },
        ).strip()
