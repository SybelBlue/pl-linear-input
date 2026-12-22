"""Write and read grouped answers for pl-symbolic-matrix-input."""

from __future__ import annotations

import re
from collections.abc import Sequence
from html import escape
from typing import Any, Literal, TypeGuard

import numpy as np
import prairielearn as pl
import sympy as sp

type MatrixOutput = sp.MatrixBase | np.ndarray | list[list[sp.Expr]]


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


def set_matrix_answer(
    data: pl.QuestionData,
    name: str,
    value: object,
    *,
    vector_orientation: Literal["row", "column"] = "column",
) -> None:
    """Publish one matrix answer as native symbolic cells and rendering params.

    A one-dimensional sequence becomes a column vector unless ``vector_orientation``
    is ``"row"``. Two-dimensional inputs retain their shape. Question templates
    should iterate over ``params[name].cells`` in row-major order. The ``attrs``
    values are HTML-escaped attribute lists for triple-Mustache insertion.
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
    rows = _rows(value, vector_orientation)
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
            variables = ",".join(sorted(answer["_variables"]))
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

    params[name] = {
        "rows": len(rows),
        "columns": len(rows[0]),
        "attrs": _html_attrs(
            [("rows", str(len(rows))), ("columns", str(len(rows[0])))]
        ),
        "cells": cells,
    }
    answers.update(encoded)


def get_matrix_answer(
    data: pl.QuestionData,
    name: str,
    *,
    source: Literal["submitted_answers", "correct_answers"] = "submitted_answers",
    output: Literal["sympy", "numpy", "list"] = "sympy",
) -> MatrixOutput | None:
    """Rebuild a matrix from cell answers, or return ``None`` if incomplete.

    NumPy output uses object dtype to preserve exact SymPy values. Native parse
    errors remain in ``data["format_errors"]`` for callers to inspect.
    """
    if source not in {"submitted_answers", "correct_answers"}:
        raise ValueError("source must be 'submitted_answers' or 'correct_answers'.")
    if output not in {"sympy", "numpy", "list"}:
        raise ValueError("output must be 'sympy', 'numpy', or 'list'.")
    metadata = data["params"].get(name)
    if metadata is None:
        raise ValueError(f"No matrix params found for {name!r}.")
    if not isinstance(metadata, dict):
        raise TypeError(f"Invalid matrix params for {name!r}.")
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
    return sp.Matrix(nested)


__all__ = ["get_matrix_answer", "set_matrix_answer"]
