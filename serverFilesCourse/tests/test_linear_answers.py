from __future__ import annotations

import json
from copy import deepcopy
from typing import cast

import lxml.html
import prairielearn as pl
import pytest
import sympy as sp
from pl_linear_input import (
    get_matrix_answer,
    get_vector_answer,
    is_symbolic_matrix_json,
    json_to_matrix,
    matrix_to_json,
    set_matrix_answer,
    set_vector_answer,
)


def data() -> pl.QuestionData:
    return cast(
        pl.QuestionData,
        {
            "params": {},
            "correct_answers": {},
            "submitted_answers": {},
            "format_errors": {},
        },
    )


def test_grouped_vector_round_trip_and_attributes() -> None:
    state = data()
    set_vector_answer(state, "v", [sp.Symbol("t"), 2], orientation="row")
    assert list(state["correct_answers"]) == ["v"]
    assert state["params"]["v"]["kind"] == "vector"
    tag = lxml.html.fragment_fromstring(
        f"<pl-vector {state['params']['v']['attrs']}></pl-vector>"
    )
    assert tag.get("length") == "2"
    assert tag.get("orientation") == "row"
    assert tag.get("variables") == "t"
    assert get_vector_answer(state, "v", source="correct_answers") == sp.Matrix(
        [[sp.Symbol("t"), 2]]
    )
    state["submitted_answers"] = deepcopy(state["correct_answers"])
    assert get_vector_answer(state, "v") == sp.Matrix([[sp.Symbol("t"), 2]])
    json.dumps(state["correct_answers"])


def test_matrix_json_and_helper_preserve_shape() -> None:
    state = data()
    set_matrix_answer(state, "A", [[1, 2], [3, 4]])
    assert get_matrix_answer(state, "A", source="correct_answers") == sp.Matrix(
        [[1, 2], [3, 4]]
    )
    encoded = matrix_to_json([[1, 2], [3, 4]])
    assert is_symbolic_matrix_json(encoded)
    assert json_to_matrix(encoded) == sp.Matrix([[1, 2], [3, 4]])
    assert state["params"]["A"]["rows"] == 2
    assert state["params"]["A"]["columns"] == 2


def test_single_entry_vector_keeps_requested_orientation() -> None:
    state = data()
    set_vector_answer(state, "v", [1])
    assert 'orientation="column"' in state["params"]["v"]["attrs"]


def test_incomplete_and_invalid_answers() -> None:
    state = data()
    set_vector_answer(state, "v", [1, 2])
    assert get_vector_answer(state, "v") is None
    state["submitted_answers"]["v"] = deepcopy(state["correct_answers"]["v"])
    state["format_errors"]["v"] = "bad component"
    assert get_vector_answer(state, "v") is None
    state["format_errors"].clear()
    state["submitted_answers"]["v"]["_shape"] = [3, 1]
    with pytest.raises(ValueError):
        get_vector_answer(state, "v")


def test_rejects_invalid_shape_and_collisions_without_partial_write() -> None:
    state = data()
    with pytest.raises(ValueError):
        set_vector_answer(state, "v", [[1, 2], [3, 4]])
    assert state["params"] == state["correct_answers"] == {}
    set_matrix_answer(state, "A", [[1]])
    with pytest.raises(ValueError, match="already used"):
        set_matrix_answer(state, "A", [[2]])
    assert get_matrix_answer(state, "A", source="correct_answers") == sp.Matrix([[1]])
