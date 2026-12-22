from __future__ import annotations

import json
from copy import deepcopy
from typing import Literal, cast

import lxml.html
import numpy as np
import prairielearn as pl
import pytest
import sympy as sp
from pl_symbolic_matrix_input import (
    get_matrix_answer,
    is_symbolic_matrix_json,
    json_to_matrix,
    matrix_to_json,
    set_matrix_answer,
)


def question_data() -> pl.QuestionData:
    return cast(
        pl.QuestionData,
        {
            "params": {},
            "correct_answers": {},
            "submitted_answers": {},
            "format_errors": {},
        },
    )


@pytest.mark.parametrize(
    "value,orientation,expected",
    [
        ([[1, 2], [3, 4]], "column", sp.Matrix([[1, 2], [3, 4]])),
        ((sp.Symbol("t"), 2), "column", sp.Matrix([sp.Symbol("t"), 2])),
        ([1, 2, 3], "row", sp.Matrix([[1, 2, 3]])),
        (sp.Matrix([[1], [2]]), "row", sp.Matrix([[1], [2]])),
        (np.array([[1, 2], [3, 4]]), "column", sp.Matrix([[1, 2], [3, 4]])),
        (np.array([1, 2]), "row", sp.Matrix([[1, 2]])),
    ],
)
def test_writes_json_safe_cells_and_reads_each_matrix_type(
    value: object, orientation: Literal["row", "column"], expected: sp.MatrixBase
) -> None:
    data = question_data()
    set_matrix_answer(data, "A", value, vector_orientation=orientation)
    metadata = data["params"]["A"]
    assert metadata["_version"] == 1
    assert (metadata["rows"], metadata["columns"]) == expected.shape
    assert [cell["answers_name"] for cell in metadata["cells"]] == [
        f"A_r{row + 1}_c{column + 1}"
        for row in range(expected.rows)
        for column in range(expected.cols)
    ]
    matrix_tag = lxml.html.fragment_fromstring(
        f"<pl-symbolic-matrix-input {metadata['attrs']}></pl-symbolic-matrix-input>"
    )
    assert matrix_tag.attrib == {
        "rows": str(expected.rows),
        "columns": str(expected.cols),
    }
    for cell in metadata["cells"]:
        cell_tag = lxml.html.fragment_fromstring(
            f"<pl-symbolic-matrix-cell {cell['attrs']}></pl-symbolic-matrix-cell>"
        )
        assert cell_tag.get("answers-name") == cell["answers_name"]
        assert cell_tag.get("formula-editor") == "true"
        assert cell_tag.get("variables") == (cell["variables"] or None)
        assert cell_tag.get("custom-functions") == (cell["custom_functions"] or None)
        assert cell_tag.get("allow-complex") == cell["allow_complex"]
    json.dumps(data["params"])
    json.dumps(data["correct_answers"])

    data["submitted_answers"] = deepcopy(data["correct_answers"])
    assert get_matrix_answer(data, "A") == expected
    assert get_matrix_answer(data, "A", source="correct_answers") == expected
    assert get_matrix_answer(data, "A", output="list") == expected.tolist()
    array = get_matrix_answer(data, "A", output="numpy")
    assert isinstance(array, np.ndarray)
    assert array.dtype == object
    assert array.shape == expected.shape
    assert array.tolist() == expected.tolist()
    assert get_matrix_answer(data, "A", output="json") == matrix_to_json(expected)


def test_versioned_json_round_trip_and_setter_input() -> None:
    x = sp.Symbol("x", positive=True)
    expected = sp.Matrix([[sp.Function("f")(x), sp.I], [x + 1, sp.Rational(1, 3)]])
    encoded = matrix_to_json(expected)
    assert encoded["_type"] == "symbolic_matrix"
    assert encoded["_version"] == 1
    assert encoded["_shape"] == [2, 2]
    assert all(cell["_type"] == "sympy" for row in encoded["_value"] for cell in row)
    assert encoded["_value"][0][0].get("_custom_functions") == ["f"]
    assert encoded["_value"][0][0].get("_assumptions", {})["x"]["positive"] is True

    restored = json.loads(json.dumps(encoded))
    assert is_symbolic_matrix_json(restored)
    assert json_to_matrix(restored) == expected
    data = question_data()
    set_matrix_answer(data, "A", restored, vector_orientation="row")
    assert (data["params"]["A"]["rows"], data["params"]["A"]["columns"]) == (
        2,
        2,
    )
    assert get_matrix_answer(data, "A", source="correct_answers") == expected
    assert (
        get_matrix_answer(data, "A", source="correct_answers", output="json") == encoded
    )


@pytest.mark.parametrize(
    "value,orientation,shape",
    [
        ([1, 2], "column", [2, 1]),
        ([1, 2], "row", [1, 2]),
        (np.array([1, 2]), "row", [1, 2]),
        (np.array([[1], [2]]), "row", [2, 1]),
    ],
)
def test_json_serializer_vector_orientation(
    value: object, orientation: Literal["row", "column"], shape: list[int]
) -> None:
    encoded = matrix_to_json(value, vector_orientation=orientation)
    assert encoded["_shape"] == shape
    assert list(json_to_matrix(encoded).shape) == shape


def test_symbolic_metadata_and_incomplete_submission() -> None:
    x = sp.Symbol("x")
    data = question_data()
    set_matrix_answer(data, "M", [[sp.Function("f")(x), sp.I]])
    cells = data["params"]["M"]["cells"]
    assert cells[0]["variables"] == "x"
    assert cells[0]["custom_functions"] == "f"
    assert cells[1]["allow_complex"] == "true"
    data["submitted_answers"] = deepcopy(data["correct_answers"])
    assert get_matrix_answer(data, "M") == sp.Matrix([[sp.Function("f")(x), sp.I]])

    data["submitted_answers"].pop("M_r1_c2")
    assert get_matrix_answer(data, "M") is None
    assert get_matrix_answer(data, "M", output="json") is None
    data["submitted_answers"] = deepcopy(data["correct_answers"])
    data["submitted_answers"]["M_r1_c2"] = ""
    assert get_matrix_answer(data, "M") is None
    data["submitted_answers"] = deepcopy(data["correct_answers"])
    data["format_errors"]["M_r1_c1"] = "Invalid expression"
    assert get_matrix_answer(data, "M") is None
    assert get_matrix_answer(data, "M", source="correct_answers") is not None


def test_generated_attrs_escape_symbol_names() -> None:
    symbol_name = 'x" data-injected="yes & <tag>'
    data = question_data()
    set_matrix_answer(data, "A", [[sp.Symbol(symbol_name)]])
    attrs = data["params"]["A"]["cells"][0]["attrs"]
    assert "&quot;" in attrs
    assert "&amp;" in attrs
    assert "&lt;" in attrs
    field = lxml.html.fragment_fromstring(
        f"<pl-symbolic-matrix-cell {attrs}></pl-symbolic-matrix-cell>"
    )
    assert field.get("variables") == symbol_name
    assert field.get("data-injected") is None


@pytest.mark.parametrize(
    "value,error",
    [
        ([], ValueError),
        ([[]], ValueError),
        ([[1, 2], [3]], ValueError),
        ([[1], 2], ValueError),
        (np.array(1), ValueError),
        (np.ones((1, 1, 1)), ValueError),
        ([[sp.oo]], ValueError),
        (3, TypeError),
    ],
)
def test_rejects_invalid_shape_or_entry_without_writing(
    value: object, error: type[Exception]
) -> None:
    data = question_data()
    with pytest.raises(error):
        set_matrix_answer(data, "A", value)
    assert data["params"] == {}
    assert data["correct_answers"] == {}


def test_rejects_name_collisions_and_corrupt_metadata() -> None:
    data = question_data()
    data["correct_answers"]["A_r1_c1"] = "existing"
    with pytest.raises(ValueError, match="already contain"):
        set_matrix_answer(data, "A", [[1]])
    assert data["params"] == {}
    assert data["correct_answers"]["A_r1_c1"] == "existing"

    data["correct_answers"].clear()
    set_matrix_answer(data, "A", [[1]])
    data["params"]["A"]["cells"][0]["answers_name"] = "another_answer"
    with pytest.raises(ValueError, match="cell params"):
        get_matrix_answer(data, "A", source="correct_answers")


def test_reads_versionless_metadata_and_rejects_unsupported_version() -> None:
    data = question_data()
    set_matrix_answer(data, "A", [[1]])
    metadata = data["params"]["A"]
    metadata.pop("_version")
    assert get_matrix_answer(data, "A", source="correct_answers") == sp.Matrix([[1]])
    for version in (2, True, None):
        metadata["_version"] = version
        with pytest.raises(ValueError, match="Unsupported matrix params version"):
            get_matrix_answer(data, "A", source="correct_answers")


@pytest.mark.parametrize(
    "change,error,structurally_valid",
    [
        ({"_type": "sympy_matrix"}, ValueError, False),
        ({"_version": 2}, ValueError, False),
        ({"_version": True}, ValueError, False),
        ({"_shape": [0, 1]}, ValueError, False),
        ({"_shape": [True, 1]}, ValueError, False),
        ({"_shape": [1, 2]}, ValueError, False),
        ({"_value": [[None]]}, ValueError, False),
        ({"_value": [[pl.sympy_to_json(sp.oo)]]}, ValueError, True),
    ],
)
def test_rejects_invalid_json_without_writing(
    change: dict[str, object], error: type[Exception], structurally_valid: bool
) -> None:
    invalid = dict(matrix_to_json([[1]])) | change
    assert is_symbolic_matrix_json(invalid) is structurally_valid
    data = question_data()
    with pytest.raises(error):
        json_to_matrix(invalid)
    with pytest.raises(error):
        set_matrix_answer(data, "A", invalid)
    assert data["params"] == {}
    assert data["correct_answers"] == {}


def test_rejects_non_object_json_and_unexpected_fields() -> None:
    assert not is_symbolic_matrix_json([1])
    with pytest.raises(TypeError, match="dictionary"):
        json_to_matrix([1])
    invalid = dict(matrix_to_json([[1]]))
    invalid["extra"] = 1
    assert not is_symbolic_matrix_json(invalid)
    with pytest.raises(ValueError, match="unexpected fields"):
        json_to_matrix(invalid)
