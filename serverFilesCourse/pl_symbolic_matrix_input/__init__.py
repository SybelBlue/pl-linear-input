"""Write and read grouped answers for pl-symbolic-matrix-input."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from html import escape
from typing import Any, Literal, TypedDict, TypeGuard

import numpy as np
import prairielearn as pl
import prairielearn.sympy_utils as psu
import sympy as sp


class SymbolicMatrixJson(TypedDict):
    """Version 1 JSON representation of a symbolic matrix."""

    _type: Literal["symbolic_matrix"]
    _version: Literal[1]
    _shape: list[int]
    _value: list[list[psu.SympyJson]]


type MatrixOutput = (
    sp.MatrixBase | np.ndarray | list[list[sp.Expr]] | SymbolicMatrixJson
)


@dataclass(frozen=True, slots=True)
class MatrixTerm:
    """An editable term placed before or after the matrix."""

    value: object
    value_type: Literal["scalar", "vector"] = "scalar"
    operation: Literal["add", "multiply"] = "add"
    variables: tuple[str, ...] | None = None
    vector_variables: tuple[str, ...] | None = None


def is_symbolic_matrix_json(value: object) -> TypeGuard[SymbolicMatrixJson]:
    """Check the version 1 JSON structure; decoding validates the expressions."""
    if (
        not isinstance(value, dict)
        or set(value) != {"_type", "_version", "_shape", "_value"}
        or value.get("_type") != "symbolic_matrix"
        or type(value.get("_version")) is not int
        or value["_version"] != 1
    ):
        return False
    shape = value["_shape"]
    if (
        not isinstance(shape, list)
        or len(shape) != 2
        or any(type(dimension) is not int or dimension < 1 for dimension in shape)
    ):
        return False
    rows = value["_value"]
    return (
        isinstance(rows, list)
        and len(rows) == shape[0]
        and all(
            isinstance(row, list)
            and len(row) == shape[1]
            and all(
                psu.is_sympy_json(entry)
                and all(isinstance(name, str) for name in entry["_variables"])
                for entry in row
            )
            for row in rows
        )
    )


def _html_attrs(attributes: Sequence[tuple[str, str]]) -> str:
    return " ".join(
        f'{name}="{escape(value, quote=True)}"' for name, value in attributes
    )


def _is_sequence(value: object) -> TypeGuard[Sequence[Any]]:
    return isinstance(value, Sequence) and not isinstance(
        value, str | bytes | bytearray
    )


def _rows(value: object, orientation: Literal["row", "column"]) -> list[list[Any]]:
    if isinstance(value, sp.MatrixBase):
        rows = [[value[i, j] for j in range(value.cols)] for i in range(value.rows)]
    elif isinstance(value, np.ndarray):
        if value.ndim == 2:
            rows = value.tolist()
        elif value.ndim == 1:
            entries = value.tolist()
            rows = [entries] if orientation == "row" else [[entry] for entry in entries]
        else:
            raise ValueError("A NumPy matrix answer must have one or two dimensions.")
    elif _is_sequence(value):
        entries = list(value)
        nested = [_is_sequence(entry) for entry in entries]
        if any(nested) and not all(nested):
            raise ValueError("Matrix rows must all be sequences of the same length.")
        if all(nested):
            rows = [list(entry) for entry in entries]
        else:
            rows = [entries] if orientation == "row" else [[entry] for entry in entries]
    else:
        raise TypeError(
            "Matrix answer must be a sequence, SymPy matrix, or NumPy array."
        )

    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("Matrix answer must be nonempty and rectangular.")
    return rows


def _expression(value: object, row: int, column: int) -> sp.Expr:
    try:
        expression = sp.sympify(value)
    except (TypeError, ValueError, sp.SympifyError) as exc:
        raise ValueError(
            f"Invalid matrix entry at row {row}, column {column}."
        ) from exc
    if not isinstance(expression, sp.Expr) or expression.has(
        sp.nan, sp.oo, -sp.oo, sp.zoo
    ):
        raise ValueError(f"Invalid matrix entry at row {row}, column {column}.")
    return expression


def _term_data(
    name: str,
    position: Literal["prefix", "suffix"],
    term: MatrixTerm,
    shape: tuple[int, int],
) -> tuple[dict[str, str], psu.SympyJson]:
    if not isinstance(term, MatrixTerm):
        raise TypeError(f"{position}_term must be a MatrixTerm.")
    if term.value_type not in {"scalar", "vector"}:
        raise ValueError(f"Invalid {position} term value_type.")
    if term.operation not in {"add", "multiply"}:
        raise ValueError(f"Invalid {position} term operation.")
    for field_name, names in (
        ("variables", term.variables),
        ("vector_variables", term.vector_variables),
    ):
        if names is not None and (
            not isinstance(names, tuple)
            or any(
                not isinstance(variable, str) or not variable or "," in variable
                for variable in names
            )
        ):
            raise ValueError(f"{field_name} must be a tuple of symbol names.")
    try:
        expression = sp.sympify(term.value)
    except (TypeError, ValueError, sp.SympifyError) as exc:
        raise ValueError(f"Invalid {position} term expression.") from exc
    if not isinstance(expression, sp.Expr) or expression.has(
        sp.nan, sp.oo, -sp.oo, sp.zoo
    ):
        raise ValueError(f"Invalid {position} term expression.")

    answer = pl.sympy_to_json(expression, allow_complex=True)
    variables = tuple(sorted(set(answer["_variables"]) | set(term.variables or ())))
    vector_variables: tuple[str, ...] = ()
    if term.value_type == "vector":
        if term.operation != "add":
            raise ValueError("A vector term must use operation='add'.")
        if shape[0] > 1 and shape[1] > 1:
            raise ValueError("A vector term requires a one-row or one-column matrix.")
        vector_variables = (
            variables if term.vector_variables is None else term.vector_variables
        )
        if (
            not vector_variables
            or len(vector_variables) != len(set(vector_variables))
            or any(variable not in variables for variable in vector_variables)
        ):
            raise ValueError(
                "vector_variables must contain distinct symbols from the term expression."
            )
        try:
            polynomial = sp.Poly(
                expression, *(sp.Symbol(variable) for variable in vector_variables)
            )
        except sp.PolynomialError as exc:
            raise ValueError(
                "A vector term must be linear in its vector variables."
            ) from exc
        if polynomial.total_degree() > 1 or polynomial.coeff_monomial(1) != 0:
            raise ValueError("A vector term must be linear in its vector variables.")
    elif term.vector_variables is not None:
        raise ValueError("vector_variables is only for vector terms.")

    term_name = f"{name}_{position}"
    custom_functions = ",".join(sorted(answer.get("_custom_functions", [])))
    allow_complex = (
        "true" if expression.has(sp.I) or expression.is_real is False else "false"
    )
    attributes = [
        ("position", position),
        ("operation", term.operation),
        ("value-type", term.value_type),
        ("answers-name", term_name),
        ("formula-editor", "true"),
    ]
    if variables:
        attributes.append(("variables", ",".join(variables)))
    if vector_variables:
        attributes.append(("vector-variables", ",".join(vector_variables)))
    if custom_functions:
        attributes.append(("custom-functions", custom_functions))
    attributes.append(("allow-complex", allow_complex))
    return (
        {
            "answers_name": term_name,
            "position": position,
            "operation": term.operation,
            "value_type": term.value_type,
            "variables": ",".join(variables),
            "vector_variables": ",".join(vector_variables),
            "custom_functions": custom_functions,
            "allow_complex": allow_complex,
            "attrs": _html_attrs(attributes),
        },
        answer,
    )


def matrix_to_json(
    value: object,
    *,
    vector_orientation: Literal["row", "column"] = "column",
) -> SymbolicMatrixJson:
    """Encode a matrix as versioned JSON with one native SymPy value per cell."""
    if vector_orientation not in {"row", "column"}:
        raise ValueError("vector_orientation must be 'row' or 'column'.")
    rows = _rows(value, vector_orientation)
    encoded = [
        [
            pl.sympy_to_json(_expression(entry, row_index, column_index))
            for column_index, entry in enumerate(row, start=1)
        ]
        for row_index, row in enumerate(rows, start=1)
    ]
    return {
        "_type": "symbolic_matrix",
        "_version": 1,
        "_shape": [len(rows), len(rows[0])],
        "_value": encoded,
    }


def json_to_matrix(value: object) -> sp.Matrix:
    """Validate and decode a version 1 symbolic matrix JSON value."""
    if not isinstance(value, dict):
        raise TypeError("Symbolic matrix JSON must be a dictionary.")
    if value.get("_type") != "symbolic_matrix":
        raise ValueError('Symbolic matrix JSON must have _type "symbolic_matrix".')
    if type(value.get("_version")) is not int or value["_version"] != 1:
        raise ValueError("Symbolic matrix JSON must have _version 1.")
    if set(value) != {"_type", "_version", "_shape", "_value"}:
        raise ValueError("Symbolic matrix JSON has unexpected fields.")
    shape = value["_shape"]
    if (
        not isinstance(shape, list)
        or len(shape) != 2
        or any(type(dimension) is not int or dimension < 1 for dimension in shape)
    ):
        raise ValueError("Symbolic matrix JSON must have a positive 2D shape.")
    rows = value["_value"]
    if (
        not isinstance(rows, list)
        or len(rows) != shape[0]
        or any(not isinstance(row, list) or len(row) != shape[1] for row in rows)
    ):
        raise ValueError("Symbolic matrix JSON value does not match its shape.")

    decoded: list[list[sp.Expr]] = []
    for row_index, row in enumerate(rows, start=1):
        decoded_row = []
        for column_index, entry in enumerate(row, start=1):
            if not psu.is_sympy_json(entry) or not all(
                isinstance(name, str) for name in entry["_variables"]
            ):
                raise ValueError(
                    f"Invalid matrix entry at row {row_index}, column {column_index}."
                )
            try:
                expression = pl.json_to_sympy(entry)
                decoded_row.append(_expression(expression, row_index, column_index))
            except (TypeError, ValueError, psu.BaseSympyError) as exc:
                raise ValueError(
                    f"Invalid matrix entry at row {row_index}, column {column_index}."
                ) from exc
        decoded.append(decoded_row)
    return sp.Matrix(decoded)


def set_matrix_answer(
    data: pl.QuestionData,
    name: str,
    value: object,
    *,
    vector_orientation: Literal["row", "column"] = "column",
    cell_variables: Sequence[str] = (),
    prefix_term: MatrixTerm | None = None,
    suffix_term: MatrixTerm | None = None,
) -> None:
    """Publish one matrix answer as native symbolic cells and rendering params.

    A one-dimensional sequence becomes a column vector unless ``vector_orientation``
    is ``"row"``. Two-dimensional and versioned JSON inputs retain their shape.
    ``cell_variables`` makes additional symbols available in every cell.
    Question templates should iterate over ``params[name].cells`` in row-major
    order and render optional ``prefix_term`` and ``suffix_term`` sections.
    The ``attrs`` values are HTML-escaped attribute lists for triple-Mustache
    insertion. Each term has a separate native symbolic answer.
    """
    if (
        not isinstance(name, str)
        or re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name) is None
    ):
        raise ValueError(
            "Matrix name must start with a letter and contain only letters, digits, or underscores."
        )
    if vector_orientation not in {"row", "column"}:
        raise ValueError("vector_orientation must be 'row' or 'column'.")
    if isinstance(cell_variables, str | bytes | bytearray) or any(
        not isinstance(variable, str) or not variable or "," in variable
        for variable in cell_variables
    ):
        raise ValueError("cell_variables must contain nonempty symbol names.")
    rows = _rows(
        json_to_matrix(value) if isinstance(value, dict) else value,
        vector_orientation,
    )
    params = data["params"]
    answers = data["correct_answers"]
    if name in params:
        raise ValueError(f"Matrix params already contain {name!r}.")

    cells: list[dict[str, str]] = []
    encoded: dict[str, Any] = {}
    for row_index, row in enumerate(rows, start=1):
        for column_index, entry in enumerate(row, start=1):
            expression = _expression(entry, row_index, column_index)
            cell_name = f"{name}_r{row_index}_c{column_index}"
            if cell_name in answers:
                raise ValueError(f"Correct answers already contain {cell_name!r}.")
            answer = pl.sympy_to_json(expression, allow_complex=True)
            encoded[cell_name] = answer
            variables = ",".join(
                sorted(set(answer["_variables"]) | set(cell_variables))
            )
            custom_functions = ",".join(sorted(answer.get("_custom_functions", [])))
            allow_complex = (
                "true"
                if expression.has(sp.I) or expression.is_real is False
                else "false"
            )
            attributes = [
                ("answers-name", cell_name),
                ("formula-editor", "true"),
            ]
            if variables:
                attributes.append(("variables", variables))
            if custom_functions:
                attributes.append(("custom-functions", custom_functions))
            attributes.append(("allow-complex", allow_complex))
            cells.append(
                {
                    "answers_name": cell_name,
                    "variables": variables,
                    "custom_functions": custom_functions,
                    "allow_complex": allow_complex,
                    "attrs": _html_attrs(attributes),
                }
            )

    term_params: dict[str, dict[str, str]] = {}
    for position in ("prefix", "suffix"):
        term = prefix_term if position == "prefix" else suffix_term
        if term is None:
            continue
        term_metadata, answer = _term_data(
            name, position, term, (len(rows), len(rows[0]))
        )
        term_name = term_metadata["answers_name"]
        if term_name in answers:
            raise ValueError(f"Correct answers already contain {term_name!r}.")
        encoded[term_name] = answer
        term_params[f"{position}_term"] = term_metadata

    params[name] = {
        "_version": 1,
        "rows": len(rows),
        "columns": len(rows[0]),
        "attrs": _html_attrs(
            [("rows", str(len(rows))), ("columns", str(len(rows[0])))]
        ),
        "cells": cells,
        **term_params,
    }
    answers.update(encoded)


def _matrix_metadata(data: pl.QuestionData, name: str) -> dict[str, Any]:
    metadata = data["params"].get(name)
    if metadata is None:
        raise ValueError(f"No matrix params found for {name!r}.")
    if not isinstance(metadata, dict):
        raise TypeError(f"Invalid matrix params for {name!r}.")
    if "_version" in metadata and (
        type(metadata["_version"]) is not int or metadata["_version"] != 1
    ):
        raise ValueError(f"Unsupported matrix params version for {name!r}.")
    return metadata


def get_matrix_answer(
    data: pl.QuestionData,
    name: str,
    *,
    source: Literal["submitted_answers", "correct_answers"] = "submitted_answers",
    output: Literal["sympy", "numpy", "list", "json"] = "sympy",
) -> MatrixOutput | None:
    """Rebuild a matrix from cell answers, or return ``None`` if incomplete.

    NumPy output uses object dtype to preserve exact SymPy values. Native parse
    errors remain in ``data["format_errors"]`` for callers to inspect.
    """
    if source not in {"submitted_answers", "correct_answers"}:
        raise ValueError("source must be 'submitted_answers' or 'correct_answers'.")
    if output not in {"sympy", "numpy", "list", "json"}:
        raise ValueError("output must be 'sympy', 'numpy', 'list', or 'json'.")
    metadata = _matrix_metadata(data, name)
    rows = metadata.get("rows")
    columns = metadata.get("columns")
    cells = metadata.get("cells")
    if (
        type(rows) is not int
        or type(columns) is not int
        or rows < 1
        or columns < 1
        or not isinstance(cells, list)
        or len(cells) != rows * columns
    ):
        raise ValueError(f"Invalid matrix params for {name!r}.")

    answers = data[source]
    errors = data.get("format_errors", {}) if source == "submitted_answers" else {}
    values: list[sp.Expr] = []
    for index, cell in enumerate(cells):
        expected_name = f"{name}_r{index // columns + 1}_c{index % columns + 1}"
        if not isinstance(cell, dict) or cell.get("answers_name") != expected_name:
            raise ValueError(f"Invalid matrix cell params for {name!r}.")
        value = answers.get(expected_name)
        if expected_name in errors or value is None or value == "":
            return None
        expression = pl.from_json(value)
        if not isinstance(expression, sp.Expr):
            raise TypeError(f"Invalid symbolic answer for {expected_name!r}.")
        values.append(expression)

    nested = [
        values[index : index + columns] for index in range(0, len(values), columns)
    ]
    if output == "list":
        return nested
    if output == "numpy":
        return np.array(nested, dtype=object)
    if output == "json":
        return matrix_to_json(nested)
    return sp.Matrix(nested)


def get_matrix_term_answer(
    data: pl.QuestionData,
    name: str,
    position: Literal["prefix", "suffix"],
    *,
    source: Literal["submitted_answers", "correct_answers"] = "submitted_answers",
) -> sp.Expr | None:
    """Read one term, or return ``None`` when absent or incomplete."""
    if position not in {"prefix", "suffix"}:
        raise ValueError("position must be 'prefix' or 'suffix'.")
    if source not in {"submitted_answers", "correct_answers"}:
        raise ValueError("source must be 'submitted_answers' or 'correct_answers'.")
    metadata = _matrix_metadata(data, name)
    term = metadata.get(f"{position}_term")
    if term is None:
        return None
    expected_name = f"{name}_{position}"
    if (
        not isinstance(term, dict)
        or term.get("answers_name") != expected_name
        or term.get("position") != position
        or term.get("value_type") not in {"scalar", "vector"}
        or term.get("operation") not in {"add", "multiply"}
    ):
        raise ValueError(f"Invalid {position} term params for {name!r}.")
    if source == "submitted_answers" and expected_name in data.get("format_errors", {}):
        return None
    value = data[source].get(expected_name)
    if value is None or value == "":
        return None
    expression = pl.from_json(value)
    if not isinstance(expression, sp.Expr):
        raise TypeError(f"Invalid symbolic answer for {expected_name!r}.")
    return expression


__all__ = [
    "MatrixTerm",
    "SymbolicMatrixJson",
    "get_matrix_answer",
    "get_matrix_term_answer",
    "is_symbolic_matrix_json",
    "json_to_matrix",
    "matrix_to_json",
    "set_matrix_answer",
]
