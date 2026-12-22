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
LABEL_DEFAULT = ""
SUFFIX_DEFAULT = ""
LATEX_LEADER_DEFAULT = ""
LATEX_FOLLOWER_DEFAULT = ""
PLACEHOLDER_DEFAULT: str | None = None
SHOW_HELP_TEXT_DEFAULT = True
DISPLAY_DEFAULT = "inline"
BRACKETS_DEFAULT = "square"


class _TermOperation(Enum):
    ADD = "add"
    MULTIPLY = "multiply"

    @property
    def identity(self) -> str:
        return "0" if self is _TermOperation.ADD else "1"


class _TermValueType(Enum):
    SCALAR = "scalar"
    VECTOR = "vector"


class _GradingMethod(Enum):
    COMPONENT = "component"
    EXACT = "exact"
    TOTAL = "total"
    COLINEAR = "colinear"


GRADING_METHOD_DEFAULT = _GradingMethod.COMPONENT


def _validate_child(element: lxml.html.HtmlElement) -> None:
    if not pl.get_string_attrib(element, "answers-name").strip():
        raise ValueError("Each field needs a distinct, nonempty answers-name.")
    # Parsing traverses the authored children, so this must be explicit in
    # the source, not enabled only in the rendered controls.
    if not pl.get_boolean_attrib(element, "formula-editor", False):
        raise ValueError('Each field must set formula-editor="true".')
    if pl.get_integer_attrib(element, "size", 14) < 1:
        raise ValueError("Field size must be a positive integer.")
    if "label" in element.attrib or "suffix" in element.attrib:
        raise ValueError(
            "Put labels and suffixes on the matrix, not on individual fields."
        )


@dataclass(frozen=True, slots=True)
class _CellConfig:
    element: lxml.html.HtmlElement

    @classmethod
    def parse(cls, element: lxml.html.HtmlElement) -> _CellConfig:
        _validate_child(element)
        return cls(element)

    @property
    def name(self) -> str:
        return pl.get_string_attrib(self.element, "answers-name")

    @property
    def is_managed(self) -> bool:
        return self.element.tag == "pl-symbolic-matrix-cell"

    @property
    def weight(self) -> int:
        return pl.get_integer_attrib(self.element, "weight", 1)

    def native_element(self) -> lxml.html.HtmlElement:
        native = deepcopy(self.element)
        native.tag = "pl-symbolic-input"
        return native


@dataclass(frozen=True, slots=True)
class _TermConfig:
    element: lxml.html.HtmlElement

    @classmethod
    def parse(cls, element: lxml.html.HtmlElement) -> _TermConfig:
        _validate_child(element)
        term = cls(element)
        if term.position not in {"prefix", "suffix"}:
            raise ValueError("Term position must be prefix or suffix.")
        try:
            operation = term.operation
        except ValueError as exc:
            raise ValueError(f"Term operation: {exc}") from exc
        try:
            value_type = term.value_type
        except ValueError as exc:
            raise ValueError(f"Term value-type: {exc}") from exc
        if (
            element.tag == "pl-symbolic-matrix-scalar"
            and "value-type" in element.attrib
        ):
            raise ValueError("Use pl-symbolic-matrix-term for value-type.")
        if value_type is _TermValueType.VECTOR and operation is not _TermOperation.ADD:
            raise ValueError('A vector term must use operation="add".')
        if value_type is _TermValueType.VECTOR:
            names = term.vector_variable_names
            if not names:
                raise ValueError("A vector term needs vector variables.")
            if len(names) != len(set(names)):
                raise ValueError("Vector variables must be distinct.")
            variables = psu.get_items_list(
                pl.get_string_attrib(element, "variables", None)
            )
            if not set(names).issubset(variables):
                raise ValueError("vector-variables must also appear in variables.")
        elif "vector-variables" in element.attrib:
            raise ValueError("vector-variables is only for vector terms.")
        return term

    @property
    def name(self) -> str:
        return pl.get_string_attrib(self.element, "answers-name")

    @property
    def is_managed(self) -> bool:
        return True

    @property
    def position(self) -> str:
        return pl.get_string_attrib(self.element, "position", "")

    @property
    def operation(self) -> _TermOperation:
        return pl.get_enum_attrib(self.element, "operation", _TermOperation)

    @property
    def value_type(self) -> _TermValueType:
        if self.element.tag == "pl-symbolic-matrix-scalar":
            return _TermValueType.SCALAR
        return pl.get_enum_attrib(self.element, "value-type", _TermValueType)

    @property
    def vector_variable_names(self) -> tuple[str, ...]:
        declared = pl.get_string_attrib(self.element, "vector-variables", None)
        if declared is None:
            declared = pl.get_string_attrib(self.element, "variables", None)
        return tuple(name for name in psu.get_items_list(declared) if name)

    @property
    def vector_symbols(self) -> tuple[sp.Symbol, ...]:
        return tuple(sp.Symbol(name) for name in self.vector_variable_names)

    @property
    def weight(self) -> int:
        return pl.get_integer_attrib(self.element, "weight", 1)

    def native_element(self) -> lxml.html.HtmlElement:
        native = deepcopy(self.element)
        if (
            self.value_type is _TermValueType.SCALAR
            and "initial-value" not in native.attrib
        ):
            native.set("initial-value", self.operation.identity)
        native.tag = "pl-symbolic-input"
        native.attrib.pop("position", None)
        native.attrib.pop("operation", None)
        native.attrib.pop("value-type", None)
        native.attrib.pop("vector-variables", None)
        return native


@dataclass(frozen=True, slots=True)
class _Config:
    element: lxml.html.HtmlElement
    rows: int
    columns: int
    cells: tuple[_CellConfig, ...]
    prefix_term: _TermConfig | None
    suffix_term: _TermConfig | None

    @classmethod
    def parse(cls, element_html: str) -> _Config:
        element = lxml.html.fragment_fromstring(element_html)
        pl.check_attribs(
            element,
            required_attribs=["rows", "columns", "aria-label"],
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
        rows = pl.get_integer_attrib(element, "rows")
        columns = pl.get_integer_attrib(element, "columns")
        if rows < 1 or columns < 1:
            raise ValueError("rows and columns must be positive integers.")
        if not pl.get_string_attrib(element, "aria-label").strip():
            raise ValueError("aria-label must not be blank.")
        brackets = pl.get_string_attrib(element, "brackets", BRACKETS_DEFAULT)
        if brackets not in {"square", "round", "angle", "bar", "barbar", "none"}:
            raise ValueError(
                "brackets must be square, round, angle, bar, barbar, or none."
            )
        if pl.get_string_attrib(element, "display", DISPLAY_DEFAULT) not in {
            "inline",
            "block",
        }:
            raise ValueError("display must be inline or block.")
        pl.get_boolean_attrib(element, "show-help-text", SHOW_HELP_TEXT_DEFAULT)
        try:
            grading_method = pl.get_enum_attrib(
                element, "grading-method", _GradingMethod, GRADING_METHOD_DEFAULT
            )
        except ValueError as exc:
            raise ValueError(f"Invalid grading-method: {exc}") from exc

        children = [child for child in element if isinstance(child.tag, str)]
        if any(
            child.tag
            not in {
                "pl-symbolic-input",
                "pl-symbolic-matrix-cell",
                "pl-symbolic-matrix-scalar",
                "pl-symbolic-matrix-term",
            }
            for child in children
        ):
            raise ValueError(
                "Only pl-symbolic-input, pl-symbolic-matrix-cell, pl-symbolic-matrix-scalar, or pl-symbolic-matrix-term children are allowed."
            )
        fields: list[_CellConfig | _TermConfig] = []
        cells: list[_CellConfig] = []
        prefix_term: _TermConfig | None = None
        suffix_term: _TermConfig | None = None
        for child in children:
            if child.tag in {"pl-symbolic-matrix-scalar", "pl-symbolic-matrix-term"}:
                term = _TermConfig.parse(child)
                if (
                    term.value_type is _TermValueType.VECTOR
                    and rows > 1
                    and columns > 1
                ):
                    raise ValueError(
                        "A vector term requires a one-row or one-column matrix."
                    )
                if term.position == "prefix":
                    if prefix_term is not None:
                        raise ValueError("Supply at most one prefix term.")
                    prefix_term = term
                else:
                    if suffix_term is not None:
                        raise ValueError("Supply at most one suffix term.")
                    suffix_term = term
                fields.append(term)
            else:
                cell = _CellConfig.parse(child)
                cells.append(cell)
                fields.append(cell)
        if len(cells) != rows * columns:
            raise ValueError("Supply exactly rows * columns symbolic input cells.")
        if grading_method is not _GradingMethod.COMPONENT and any(
            cell.element.tag != "pl-symbolic-matrix-cell" for cell in cells
        ):
            raise ValueError(
                "Use pl-symbolic-matrix-cell children for total or colinear grading."
            )
        if (element.text or "").strip() or any(
            (child.tail or "").strip() for child in element
        ):
            raise ValueError("Put instructions outside pl-symbolic-matrix-input.")

        names: dict[str, int] = {}
        for index, field in enumerate(fields):
            if field.name in names:
                raise ValueError(
                    f'Duplicate answers-name "{field.name}" at child index {index}; '
                    f"first used at child index {names[field.name]}."
                )
            names[field.name] = index
        return cls(element, rows, columns, tuple(cells), prefix_term, suffix_term)

    @property
    def term_fields(self) -> tuple[_TermConfig, ...]:
        return (
            *((self.prefix_term,) if self.prefix_term is not None else ()),
            *((self.suffix_term,) if self.suffix_term is not None else ()),
        )

    @property
    def fields(self) -> tuple[_CellConfig | _TermConfig, ...]:
        return (
            *((self.prefix_term,) if self.prefix_term is not None else ()),
            *self.cells,
            *((self.suffix_term,) if self.suffix_term is not None else ()),
        )

    @property
    def aria_label(self) -> str:
        return pl.get_string_attrib(self.element, "aria-label")

    @property
    def label(self) -> str:
        return pl.get_string_attrib(self.element, "label", LABEL_DEFAULT)

    @property
    def suffix(self) -> str:
        return pl.get_string_attrib(self.element, "suffix", SUFFIX_DEFAULT)

    @property
    def latex_leader(self) -> str:
        return pl.get_string_attrib(self.element, "latex-leader", LATEX_LEADER_DEFAULT)

    @property
    def latex_follower(self) -> str:
        return pl.get_string_attrib(
            self.element, "latex-follower", LATEX_FOLLOWER_DEFAULT
        )

    @property
    def placeholder(self) -> str | None:
        return pl.get_string_attrib(self.element, "placeholder", PLACEHOLDER_DEFAULT)

    @property
    def show_help_text(self) -> bool:
        return pl.get_boolean_attrib(
            self.element, "show-help-text", SHOW_HELP_TEXT_DEFAULT
        )

    @property
    def inline(self) -> bool:
        return (
            pl.get_string_attrib(self.element, "display", DISPLAY_DEFAULT)
            == DISPLAY_DEFAULT
        )

    @property
    def brackets(self) -> str:
        return pl.get_string_attrib(self.element, "brackets", BRACKETS_DEFAULT)

    @property
    def grading_method(self) -> _GradingMethod:
        return pl.get_enum_attrib(
            self.element, "grading-method", _GradingMethod, GRADING_METHOD_DEFAULT
        )


def _native_cells(
    phase: Literal["prepare", "parse", "grade", "test"],
    fields: Sequence[_CellConfig | _TermConfig],
    data: pl.QuestionData | pl.ElementTestData,
) -> None:
    """Run managed fields through PrairieLearn's own symbolic-input lifecycle.

    The passive tags let the matrix finish grading after its fields, rather
    than having child traversal overwrite the matrix's grouped score.
    Rendering still emits native inputs so PrairieLearn collects their assets.
    """
    managed = [cell for cell in fields if cell.is_managed]
    if not managed:
        return
    markup = []
    for cell in managed:
        native = cell.native_element()
        markup.append(lxml.html.tostring(native, encoding="unicode", with_tail=False))
    context: question_phases.RenderContext = {
        "html": "".join(markup),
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
        if extensions is not None:
            data["extensions"] = extensions
        else:
            data.pop("extensions", None)


def prepare(element_html: str, data: pl.QuestionData) -> None:
    config = _Config.parse(element_html)
    fields = config.fields
    _native_cells("prepare", fields, data)
    method = config.grading_method
    if method is not _GradingMethod.COMPONENT:
        for cell in fields:
            name = cell.name
            if name not in data["correct_answers"]:
                raise ValueError(
                    f"{method.value} grading requires a correct answer for {name}."
                )
            expression = _expression(cell.element, data["correct_answers"][name])
            if (
                isinstance(cell, _TermConfig)
                and cell.value_type is _TermValueType.VECTOR
                and (
                    expression is None
                    or _vector_components(cell, expression, len(config.cells), {})
                    is None
                )
            ):
                raise ValueError(
                    "A vector term's correct answer must be linear in its vector variables."
                )
            if (
                method in {_GradingMethod.TOTAL, _GradingMethod.COLINEAR}
                and (config.term_fields or method is _GradingMethod.COLINEAR)
                and expression is None
            ):
                raise ValueError(
                    f"{method.value} grading requires finite symbolic expressions."
                )


def parse(element_html: str, data: pl.QuestionData) -> None:
    config = _Config.parse(element_html)
    _native_cells("parse", config.fields, data)


def _expression(cell: lxml.html.HtmlElement, value: Any) -> sp.Expr | None:
    if value is None or value == "":
        return None
    allow_complex = pl.get_boolean_attrib(cell, "allow-complex", False)
    allow_trig = pl.get_boolean_attrib(cell, "allow-trig-functions", True)
    simplify = pl.get_boolean_attrib(cell, "display-simplified-expression", True)
    if isinstance(value, str):
        expression = psu.convert_string_to_sympy(
            value,
            psu.get_items_list(pl.get_string_attrib(cell, "variables", None)),
            allow_complex=allow_complex,
            allow_trig_functions=allow_trig,
            custom_functions=psu.get_items_list(
                pl.get_string_attrib(cell, "custom-functions", None)
            ),
            simplify_expression=simplify,
        )
    else:
        expression = psu.json_to_sympy(
            value,
            allow_complex=allow_complex,
            allow_trig_functions=allow_trig,
            simplify_expression=simplify,
        )
    if not isinstance(expression, sp.Expr) or expression.has(
        sp.nan, sp.oo, -sp.oo, sp.zoo
    ):
        return None
    return expression


def _vector_components(
    term: _TermConfig,
    expression: sp.Expr,
    length: int,
    vector_symbols: dict[sp.Symbol, tuple[sp.Dummy, ...]],
) -> list[sp.Expr] | None:
    symbols = term.vector_symbols
    try:
        polynomial = sp.Poly(expression, *symbols)
    except sp.PolynomialError:
        return None
    if polynomial.total_degree() > 1 or polynomial.coeff_monomial(1) != 0:
        return None
    components: list[sp.Expr] = [sp.S.Zero] * length
    for symbol in symbols:
        coefficient = polynomial.coeff_monomial(symbol)
        if coefficient == 0:
            continue
        coordinates = vector_symbols.setdefault(
            symbol, tuple(sp.Dummy() for _ in range(length))
        )
        components = [
            component + coefficient * coordinate
            for component, coordinate in zip(components, coordinates)
        ]
    return components


def _effective_vector(
    cells: Sequence[_CellConfig],
    terms: Sequence[_TermConfig],
    answers: dict[str, Any],
    vector_symbols: dict[sp.Symbol, tuple[sp.Dummy, ...]],
) -> list[sp.Expr] | None:
    factor = sp.S.One
    scalar_offset = sp.S.Zero
    vector_offset: list[sp.Expr] = [sp.S.Zero] * len(cells)
    for term in terms:
        value = _expression(term.element, answers.get(term.name))
        if value is None:
            return None
        if term.value_type is _TermValueType.VECTOR:
            components = _vector_components(term, value, len(cells), vector_symbols)
            if components is None:
                return None
            vector_offset = [
                offset + component
                for offset, component in zip(vector_offset, components)
            ]
        elif term.operation is _TermOperation.MULTIPLY:
            factor *= value
        else:
            scalar_offset += value
    vector = []
    for cell, offset in zip(cells, vector_offset):
        value = _expression(cell.element, answers.get(cell.name))
        if value is None:
            return None
        result = factor * value + scalar_offset + offset
        if result.has(sp.nan, sp.oo, -sp.oo, sp.zoo):
            return None
        vector.append(result)
    return vector


def _result_correct(
    cells: Sequence[_CellConfig],
    terms: Sequence[_TermConfig],
    data: pl.QuestionData,
    method: _GradingMethod,
) -> bool:
    vector_symbols: dict[sp.Symbol, tuple[sp.Dummy, ...]] = {}
    correct = _effective_vector(cells, terms, data["correct_answers"], vector_symbols)
    submitted = _effective_vector(
        cells, terms, data["submitted_answers"], vector_symbols
    )
    if correct is None or submitted is None:
        return False
    if method is _GradingMethod.TOTAL:
        return all(
            eq(reference, response) for reference, response in zip(correct, submitted)
        )
    if vectors.is_zero(correct):
        return vectors.is_zero(submitted)
    return vectors.are_parallel(correct, submitted)


def _uniform_score(
    cells: Sequence[_CellConfig | _TermConfig],
    data: pl.QuestionData | pl.ElementTestData,
    correct: bool,
) -> None:
    for cell in cells:
        name = cell.name
        part = data["partial_scores"].setdefault(
            name, {"score": 0.0, "weight": cell.weight}
        )
        part["score"] = float(correct)


def grade(element_html: str, data: pl.QuestionData) -> None:
    config = _Config.parse(element_html)
    fields = config.fields
    _native_cells("grade", fields, data)
    method = config.grading_method
    if method is _GradingMethod.COMPONENT:
        return
    names = [field.name for field in fields]
    has_format_error = any(name in data["format_errors"] for name in names)
    correct = (
        all(data["partial_scores"].get(name, {}).get("score") == 1 for name in names)
        and not has_format_error
    )
    if (
        method is _GradingMethod.COLINEAR
        or (method is _GradingMethod.TOTAL and config.term_fields)
    ) and not has_format_error:
        with SignalTimeout(3) as timeout:
            correct = _result_correct(config.cells, config.term_fields, data, method)
        if timeout.state == TimeoutState.TIMED_OUT:
            data["format_errors"][names[0]] = (
                "Your answer did not converge; try simpler expressions."
            )
            correct = False
    _uniform_score(fields, data, correct)


def test(element_html: str, data: pl.ElementTestData) -> None:
    config = _Config.parse(element_html)
    fields = config.fields
    _native_cells("test", fields, data)
    method = config.grading_method
    if method is _GradingMethod.COMPONENT:
        return
    if (
        method is _GradingMethod.COLINEAR
        or (method is _GradingMethod.TOTAL and config.term_fields)
    ) and data["test_type"] == "incorrect":
        vector_symbols: dict[sp.Symbol, tuple[sp.Dummy, ...]] = {}
        reference = _effective_vector(
            config.cells, config.term_fields, data["correct_answers"], vector_symbols
        )
        reference_is_zero = reference is not None and vectors.is_zero(reference)
        for term in config.term_fields:
            name = term.name
            data["raw_submitted_answers"][name] = (
                "0"
                if term.value_type is _TermValueType.VECTOR
                else term.operation.identity
            )
            data["raw_submitted_answers"].pop(f"{name}-latex", None)
        for index, cell in enumerate(config.cells):
            name = cell.name
            data["raw_submitted_answers"][name] = (
                "1" if reference_is_zero and index == 0 else "0"
            )
            data["raw_submitted_answers"].pop(f"{name}-latex", None)
    _uniform_score(fields, data, data["test_type"] == "correct")


def _score_badge(
    cells: Sequence[_CellConfig | _TermConfig], data: pl.QuestionData
) -> dict[str, Any] | None:
    if data.get("panel", "question") == "answer":
        return None
    weighted_score, total_weight = 0.0, 0.0
    for cell in cells:
        part = data.get("partial_scores", {}).get(cell.name)
        if part is None:
            return None
        value = part.get("score")
        if value is None:
            return None
        score, weight = float(value), float(part.get("weight", 1))
        if not math.isfinite(score) or not math.isfinite(weight) or weight < 0:
            return None
        weighted_score += score * weight
        total_weight += weight
    if total_weight <= 0:
        return None
    key, value = pl.determine_score_params(weighted_score / total_weight)
    return {key: value}


def render(element_html: str, data: pl.QuestionData) -> str:
    config = _Config.parse(element_html)
    accessible_label = config.aria_label
    latex_leader = config.latex_leader
    latex_follower = config.latex_follower
    placeholder = config.placeholder
    default_placeholder_prefix = "a" if config.rows > 1 and config.columns > 1 else "v"
    show_help = config.show_help_text
    question = data.get("panel", "question") == "question"
    inline = config.inline
    show_keyboard = question and data.get("editable", True)
    control_id = f"pl-symbolic-matrix-input-{pl.get_uuid()}"
    rendered_cells = []
    for index, authored_cell in enumerate(config.cells):
        cell = authored_cell.native_element()
        row_index, column_index = divmod(index, config.columns)
        row, column = row_index + 1, column_index + 1
        size = pl.get_integer_attrib(cell, "size", 14)
        cell.set("display", "inline")
        cell.set("size", str(size))
        cell.set("show-score", "false")
        cell_placeholder = pl.get_string_attrib(cell, "placeholder", placeholder)
        if cell_placeholder is None:
            indices = [
                str(position)
                for position, dimension in (
                    (row, config.rows),
                    (column, config.columns),
                )
                if dimension > 1
            ]
            cell_placeholder = default_placeholder_prefix + " ".join(indices).translate(
                SUBSCRIPT_DIGITS
            )
        else:
            cell_placeholder = cell_placeholder.replace("[[row]]", str(row)).replace(
                "[[col]]", str(column)
            )
        cell.set("placeholder", cell_placeholder)
        # The client moves this native popover button to the final help slot
        # after PrairieLearn finishes rendering the child controls.
        help_source = index == len(config.cells) - 1 and config.suffix_term is None
        cell.set("show-help-text", str(show_help and help_source).lower())
        if not cell.get("aria-label", "").strip():
            cell.set(
                "aria-label",
                f"{accessible_label}, row {row} of {config.rows}, column {column} of {config.columns}",
            )
        min_width = (
            (f"max(10rem, {size}ch)" if inline else "10rem") if question else "0"
        )
        rendered_cells.append(
            {
                "min_width": min_width,
                "input": lxml.html.tostring(cell, encoding="unicode", with_tail=False),
                "help_source": help_source,
            }
        )

    rendered_terms = {}
    for position, authored_term in (
        ("prefix", config.prefix_term),
        ("suffix", config.suffix_term),
    ):
        if authored_term is None:
            continue
        term = authored_term.native_element()
        size = pl.get_integer_attrib(term, "size", 8)
        add = authored_term.operation is _TermOperation.ADD
        term.set("display", "inline")
        term.set("size", str(size))
        term.set("show-score", "false")
        help_source = position == "suffix"
        term.set("show-help-text", str(show_help and help_source).lower())
        if not term.get("aria-label", "").strip():
            term.set(
                "aria-label",
                f"{accessible_label}, {position} {authored_term.value_type.value}",
            )
        rendered_terms[position] = {
            "min_width": f"max(6rem, {size}ch)" if question else "0",
            "input": lxml.html.tostring(term, encoding="unicode", with_tail=False),
            "help_source": help_source,
            "add": add,
        }

    grid_column_width = (
        "minmax(10rem, 1fr)" if question and not inline else "max-content"
    )

    # PrairieLearn renders the native children next and collects their assets;
    # all other lifecycle phases traverse the original children directly.
    with TEMPLATE_PATH.open(encoding="utf-8") as template:
        return chevron.render(
            template,
            {
                "aria_label": accessible_label,
                "control_id": control_id,
                "show_label": bool(config.label),
                "label": config.label,
                "show_suffix": bool(config.suffix),
                "suffix": config.suffix,
                "suffix_id": f"{control_id}-suffix",
                "latex_leader": latex_leader if latex_leader.strip() else "",
                "latex_follower": latex_follower if latex_follower.strip() else "",
                "inline": inline,
                "question": question,
                "show_keyboard": show_keyboard,
                "show_help": question and show_help,
                "show_actions": show_keyboard or (question and show_help),
                "stack_actions": len(config.fields) > 1,
                "score_badge": _score_badge(config.fields, data),
                "brackets": config.brackets,
                "columns": config.columns,
                "grid_columns": f"repeat({config.columns}, {grid_column_width})",
                "cells": rendered_cells,
                "prefix_term": rendered_terms.get("prefix"),
                "suffix_term": rendered_terms.get("suffix"),
            },
        ).strip()
