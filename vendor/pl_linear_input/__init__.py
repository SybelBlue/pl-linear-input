"""Grouped symbolic vector and matrix answers for pl-linear-input."""

from __future__ import annotations

import re
from collections.abc import Sequence
from html import escape
from typing import Any, Literal, TypedDict, TypeGuard

import numpy as np
import prairielearn as pl
import prairielearn.sympy_utils as psu
import sympy as sp


class SymbolicMatrixJson(TypedDict):
    _type: Literal["symbolic_matrix"]
    _version: Literal[1]
    _shape: list[int]
    _value: list[list[psu.SympyJson]]


type MatrixOutput = (
    sp.MatrixBase | np.ndarray | list[list[sp.Expr]] | SymbolicMatrixJson
)


def is_symbolic_matrix_json(value: object) -> TypeGuard[SymbolicMatrixJson]:
    if not isinstance(value, dict) or set(value) != {
        "_type",
        "_version",
        "_shape",
        "_value",
    }:
        return False
    if (
        value.get("_type") != "symbolic_matrix"
        or type(value.get("_version")) is not int
        or value["_version"] != 1
    ):
        return False
    shape = value["_shape"]
    if (
        not isinstance(shape, list)
        or len(shape) != 2
        or any(type(n) is not int or n < 1 for n in shape)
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


def _rows(value: object, orientation: Literal["row", "column"]) -> list[list[Any]]:
    if isinstance(value, sp.MatrixBase):
        rows = value.tolist()
    elif isinstance(value, np.ndarray):
        if value.ndim == 2:
            rows = value.tolist()
        elif value.ndim == 1:
            entries = value.tolist()
            rows = [entries] if orientation == "row" else [[entry] for entry in entries]
        else:
            raise ValueError("A NumPy answer must have one or two dimensions.")
    elif isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        entries = list(value)
        nested = [
            isinstance(entry, Sequence)
            and not isinstance(entry, str | bytes | bytearray)
            for entry in entries
        ]
        if any(nested) and not all(nested):
            raise ValueError("Matrix rows must all be sequences.")
        rows = (
            [list(entry) for entry in entries]
            if all(nested)
            else ([entries] if orientation == "row" else [[entry] for entry in entries])
        )
    else:
        raise TypeError("Answer must be a sequence, SymPy matrix, or NumPy array.")
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("Matrix answer must be nonempty and rectangular.")
    return rows


def _expression(value: object, row: int, column: int) -> sp.Expr:
    try:
        expression = sp.sympify(value)
    except (TypeError, ValueError, sp.SympifyError) as exc:
        raise ValueError(f"Invalid entry at row {row}, column {column}.") from exc
    if not isinstance(expression, sp.Expr) or expression.has(
        sp.nan, sp.oo, -sp.oo, sp.zoo
    ):
        raise ValueError(f"Invalid entry at row {row}, column {column}.")
    return expression


def matrix_to_json(
    value: object, *, vector_orientation: Literal["row", "column"] = "column"
) -> SymbolicMatrixJson:
    if vector_orientation not in {"row", "column"}:
        raise ValueError("vector_orientation must be 'row' or 'column'.")
    rows = _rows(value, vector_orientation)
    encoded = [
        [
            pl.sympy_to_json(_expression(entry, i, j), allow_complex=True)
            for j, entry in enumerate(row, 1)
        ]
        for i, row in enumerate(rows, 1)
    ]
    return {
        "_type": "symbolic_matrix",
        "_version": 1,
        "_shape": [len(rows), len(rows[0])],
        "_value": encoded,
    }


def json_to_matrix(value: object) -> sp.Matrix:
    if not is_symbolic_matrix_json(value):
        raise ValueError("Invalid version 1 symbolic matrix JSON.")
    rows: list[list[sp.Expr]] = []
    for i, row in enumerate(value["_value"], 1):
        decoded = []
        for j, entry in enumerate(row, 1):
            try:
                decoded.append(_expression(pl.json_to_sympy(entry), i, j))
            except (TypeError, ValueError, psu.BaseSympyError) as exc:
                raise ValueError(f"Invalid entry at row {i}, column {j}.") from exc
        rows.append(decoded)
    return sp.Matrix(rows)


def _name(name: str) -> None:
    if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name) is None:
        raise ValueError(
            "Answer name must start with a letter and contain only letters, digits, or underscores."
        )


def _publish(
    data: pl.QuestionData,
    name: str,
    value: object,
    kind: Literal["vector", "matrix"],
    orientation: Literal["row", "column"],
    cell_variables: Sequence[str],
) -> None:
    _name(name)
    if isinstance(cell_variables, str | bytes | bytearray) or any(
        not isinstance(v, str) or not v or "," in v for v in cell_variables
    ):
        raise ValueError("cell_variables must contain nonempty symbol names.")
    encoded = (
        value
        if is_symbolic_matrix_json(value)
        else matrix_to_json(value, vector_orientation=orientation)
    )
    matrix = json_to_matrix(encoded)
    if kind == "vector" and matrix.rows != 1 and matrix.cols != 1:
        raise ValueError("A vector answer must have one row or one column.")
    if name in data["params"] or name in data["correct_answers"]:
        raise ValueError(f"Answer name {name!r} is already used.")
    variables = set(cell_variables)
    custom_functions: set[str] = set()
    allow_complex = False
    for row in encoded["_value"]:
        for entry in row:
            variables.update(entry["_variables"])
            custom_functions.update(entry.get("_custom_functions", []))
            allow_complex |= bool(pl.json_to_sympy(entry).has(sp.I))
    attributes = [("answers-name", name)]
    if kind == "vector":
        vector_orientation = (
            orientation
            if matrix.shape == (1, 1)
            else "row"
            if matrix.rows == 1
            else "column"
        )
        attributes.extend(
            [
                ("length", str(max(matrix.shape))),
                ("orientation", vector_orientation),
            ]
        )
    else:
        attributes.extend([("rows", str(matrix.rows)), ("columns", str(matrix.cols))])
    if variables:
        attributes.append(("variables", ",".join(sorted(variables))))
    if custom_functions:
        attributes.append(("custom-functions", ",".join(sorted(custom_functions))))
    attributes.append(("allow-complex", str(allow_complex).lower()))
    data["params"][name] = {
        "kind": kind,
        "rows": matrix.rows,
        "columns": matrix.cols,
        "attrs": " ".join(
            f'{key}="{escape(value, quote=True)}"' for key, value in attributes
        ),
    }
    data["correct_answers"][name] = encoded


def set_vector_answer(
    data: pl.QuestionData,
    name: str,
    value: object,
    *,
    orientation: Literal["row", "column"] = "column",
    cell_variables: Sequence[str] = (),
) -> None:
    """Set one grouped vector answer and its HTML attributes."""
    if orientation not in {"row", "column"}:
        raise ValueError("orientation must be 'row' or 'column'.")
    _publish(data, name, value, "vector", orientation, cell_variables)


def set_matrix_answer(
    data: pl.QuestionData,
    name: str,
    value: object,
    *,
    cell_variables: Sequence[str] = (),
) -> None:
    """Set one grouped matrix answer and its HTML attributes."""
    _publish(data, name, value, "matrix", "column", cell_variables)


def _read(
    data: pl.QuestionData,
    name: str,
    source: Literal["submitted_answers", "correct_answers"],
    output: Literal["sympy", "numpy", "list", "json"],
    kind: Literal["vector", "matrix"],
) -> MatrixOutput | None:
    if source not in {"submitted_answers", "correct_answers"}:
        raise ValueError("Invalid answer source.")
    if output not in {"sympy", "numpy", "list", "json"}:
        raise ValueError("Invalid answer output.")
    metadata = data["params"].get(name)
    if not isinstance(metadata, dict) or metadata.get("kind") != kind:
        raise ValueError(f"No {kind} answer metadata found for {name!r}.")
    if source == "submitted_answers" and name in data.get("format_errors", {}):
        return None
    value = data[source].get(name)
    if value is None or value == "":
        return None
    matrix = json_to_matrix(value)
    if matrix.shape != (metadata["rows"], metadata["columns"]):
        raise ValueError("Answer shape does not match metadata.")
    if output == "json":
        return value
    if output == "list":
        return matrix.tolist()
    if output == "numpy":
        return np.array(matrix.tolist(), dtype=object)
    return matrix


def get_vector_answer(
    data: pl.QuestionData,
    name: str,
    *,
    source: Literal["submitted_answers", "correct_answers"] = "submitted_answers",
    output: Literal["sympy", "numpy", "list", "json"] = "sympy",
) -> MatrixOutput | None:
    return _read(data, name, source, output, "vector")


def get_matrix_answer(
    data: pl.QuestionData,
    name: str,
    *,
    source: Literal["submitted_answers", "correct_answers"] = "submitted_answers",
    output: Literal["sympy", "numpy", "list", "json"] = "sympy",
) -> MatrixOutput | None:
    return _read(data, name, source, output, "matrix")


__all__ = [
    "MatrixOutput",
    "SymbolicMatrixJson",
    "get_matrix_answer",
    "get_vector_answer",
    "is_symbolic_matrix_json",
    "json_to_matrix",
    "matrix_to_json",
    "set_matrix_answer",
    "set_vector_answer",
]
