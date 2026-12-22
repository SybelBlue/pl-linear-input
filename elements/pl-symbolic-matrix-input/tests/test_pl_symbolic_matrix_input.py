from __future__ import annotations

import copy
import importlib

import lxml.html
import pytest
from prairielearn.internal.traverse import traverse_and_replace

matrix = importlib.import_module("pl-symbolic-matrix-input")
SOURCE = (
    '<pl-symbolic-matrix-input rows="2" columns="2" aria-label="Matrix A" label="\\(A=\\)">'
    + "".join(
        f'<pl-symbolic-input answers-name="a{index}" formula-editor="true" '
        'variables="x" size="18" weight="2"></pl-symbolic-input>'
        for index in range(4)
    )
    + "</pl-symbolic-matrix-input>"
)


@pytest.mark.parametrize("panel", ["question", "submission", "answer"])
def test_native_cells_keep_answer_configuration_and_row_order(panel: str) -> None:
    data = {
        "panel": panel,
        "raw_submitted_answers": {"a0-latex": "x^2"},
        "format_errors": {"a2": "Invalid expression"},
        "partial_scores": {"a0": {"score": 1}},
    }
    before = copy.deepcopy(data)
    matrix.prepare(SOURCE, data)
    rendered = lxml.html.fragment_fromstring(matrix.render(SOURCE, data))
    assert data == before
    assert rendered.get("role") == "group"
    assert rendered.get("aria-label") == "Matrix A"
    cells = rendered.findall(".//pl-symbolic-input")
    assert [cell.get("answers-name") for cell in cells] == ["a0", "a1", "a2", "a3"]
    assert [cell.get("show-help-text") for cell in cells] == [
        "false",
        "false",
        "false",
        "true",
    ]
    for index, cell in enumerate(cells):
        assert cell.get("variables") == "x"
        assert cell.get("weight") == "2"
        assert cell.get("formula-editor") == "true"
        assert cell.get("display") == "inline"
        assert cell.get("aria-label") == (
            f"Matrix A, row {index // 2 + 1} of 2, column {index % 2 + 1} of 2"
        )


@pytest.mark.parametrize("cell_tag", ["pl-symbolic-input", "pl-symbolic-matrix-cell"])
def test_cell_placeholders_override_matrix_template(cell_tag: str) -> None:
    source = SOURCE.replace("pl-symbolic-input", cell_tag)
    source = source.replace(
        " label=", r' placeholder="\(\alpha_{[[row]],[[col]]}\)" label=', 1
    )
    source = source.replace(
        'answers-name="a1"',
        r'answers-name="a1" placeholder="\(\frac{[[col]]}{[[row]]}\) [[unknown]] {row}"',
    )
    source = source.replace('answers-name="a2"', 'answers-name="a2" placeholder=""')

    rendered = lxml.html.fragment_fromstring(matrix.render(source, {}))
    assert [
        cell.get("placeholder") for cell in rendered.findall(".//pl-symbolic-input")
    ] == [
        r"\(\alpha_{1,1}\)",
        r"\(\frac{2}{1}\) [[unknown]] {row}",
        "",
        r"\(\alpha_{2,2}\)",
    ]


@pytest.mark.parametrize(
    "rows,columns,attribute,expected",
    [
        (2, 2, "", ["a₁ ₁", "a₁ ₂", "a₂ ₁", "a₂ ₂"]),
        (1, 2, "", ["v₁", "v₂"]),
        (2, 1, "", ["v₁", "v₂"]),
        (1, 1, "", ["v"]),
        (
            2,
            3,
            ' placeholder="[[row]],[[col]]"',
            ["1,1", "1,2", "1,3", "2,1", "2,2", "2,3"],
        ),
        (1, 2, ' placeholder="[[row]],[[col]]"', ["1,1", "1,2"]),
        (2, 1, ' placeholder="[[row]],[[col]]"', ["1,1", "2,1"]),
        (1, 1, ' placeholder="[[row]],[[col]]"', ["1,1"]),
        (1, 1, ' placeholder=""', [""]),
    ],
)
def test_matrix_placeholders_by_dimensions(
    rows: int, columns: int, attribute: str, expected: list[str]
) -> None:
    source = (
        f'<pl-symbolic-matrix-input rows="{rows}" columns="{columns}" '
        f'aria-label="Matrix"{attribute}>'
        + "".join(
            f'<pl-symbolic-input answers-name="a{index}" formula-editor="true"></pl-symbolic-input>'
            for index in range(rows * columns)
        )
        + "</pl-symbolic-matrix-input>"
    )
    rendered = lxml.html.fragment_fromstring(matrix.render(source, {}))
    cells = rendered.findall(".//pl-symbolic-input")
    assert [cell.get("placeholder") for cell in cells] == expected


def test_render_traversal_collects_native_input_dependencies() -> None:
    processed = []

    def replace(element: lxml.html.HtmlElement):
        if element.tag == "pl-symbolic-matrix-input":
            return matrix.render(lxml.html.tostring(element, encoding="unicode"), {})
        if element.tag == "pl-symbolic-input":
            processed.append(element.get("answers-name"))
            return '<math-field aria-label="Native editor"></math-field>'
        return element

    rendered = traverse_and_replace(SOURCE, replace)
    assert processed == ["a0", "a1", "a2", "a3"]
    assert "<pl-" not in rendered
    assert rendered.count("<math-field") == 4


@pytest.mark.parametrize("panel", ["question", "submission", "answer"])
def test_scalar_fields_render_beside_brackets_and_keep_native_configuration(
    panel: str,
) -> None:
    source = SOURCE.replace(
        '<pl-symbolic-input answers-name="a0"',
        '<pl-symbolic-matrix-scalar position="prefix" operation="multiply" answers-name="left" '
        'formula-editor="true" variables="x" weight="3"></pl-symbolic-matrix-scalar>'
        '<pl-symbolic-input answers-name="a0"',
        1,
    ).replace(
        "</pl-symbolic-matrix-input>",
        '<pl-symbolic-matrix-scalar position="suffix" operation="multiply" answers-name="right" '
        'formula-editor="true" size="7"></pl-symbolic-matrix-scalar>'
        "</pl-symbolic-matrix-input>",
    )
    rendered = lxml.html.fragment_fromstring(matrix.render(source, {"panel": panel}))
    body = rendered.find(".//span[@class='pl-symbolic-matrix-input-body form-control']")
    if panel != "question":
        body = rendered.find(".//span[@class='pl-symbolic-matrix-input-body']")
    assert body is not None
    assert [child.get("class").split()[0] for child in body] == [
        "pl-symbolic-matrix-input-scalar",
        "pl-symbolic-matrix-input-matrix",
        "pl-symbolic-matrix-input-scalar",
    ]
    inputs = rendered.findall(".//pl-symbolic-input")
    assert [field.get("answers-name") for field in inputs] == [
        "left",
        "a0",
        "a1",
        "a2",
        "a3",
        "right",
    ]
    assert all(field.get("position") is None for field in inputs)
    assert all(field.get("operation") is None for field in inputs)
    assert [inputs[0].get("initial-value"), inputs[-1].get("initial-value")] == [
        "1",
        "1",
    ]
    assert inputs[0].get("variables") == "x"
    assert inputs[0].get("weight") == "3"
    assert inputs[0].get("aria-label") == "Matrix A, prefix scalar"
    assert inputs[-1].get("aria-label") == "Matrix A, suffix scalar"
    assert [field.get("show-help-text") for field in inputs] == [
        "false",
        "false",
        "false",
        "false",
        "false",
        "true",
    ]


@pytest.mark.parametrize(
    "extra,match",
    [
        ('position="middle"', "position"),
        ('position="prefix"', "at most one prefix"),
        ('operation="divide"', "operation"),
        ('operation=""', "operation"),
        ('operation="ADD"', "operation"),
        ('answers-name="a0"', 'answers-name "a0" at child index 4'),
        ('formula-editor="false"', "formula-editor"),
    ],
)
def test_scalar_configuration_errors(extra: str, match: str) -> None:
    scalar = '<pl-symbolic-matrix-scalar position="prefix" operation="multiply" answers-name="c" formula-editor="true"></pl-symbolic-matrix-scalar>'
    if extra == 'position="prefix"':
        source = SOURCE.replace(
            "</pl-symbolic-matrix-input>", scalar * 2 + "</pl-symbolic-matrix-input>"
        )
    else:
        source = SOURCE.replace(
            "</pl-symbolic-matrix-input>", scalar + "</pl-symbolic-matrix-input>"
        )
        old = (
            'position="prefix"'
            if extra.startswith("position")
            else 'operation="multiply"'
            if extra.startswith("operation")
            else 'answers-name="c"'
            if extra.startswith("answers-name")
            else 'formula-editor="true"'
        )
        source = source.replace(old, extra, 1)
    with pytest.raises(ValueError, match=match):
        matrix.prepare(source, {})


def test_duplicate_answers_name_identifies_both_child_indices() -> None:
    source = SOURCE.replace('answers-name="a1"', 'answers-name="a0"')
    with pytest.raises(ValueError) as error:
        matrix.prepare(source, {})
    assert str(error.value) == (
        'Duplicate answers-name "a0" at child index 1; first used at child index 0.'
    )


def test_scalar_operation_is_required() -> None:
    source = SOURCE.replace(
        "</pl-symbolic-matrix-input>",
        '<pl-symbolic-matrix-scalar position="prefix" answers-name="c" '
        'formula-editor="true"></pl-symbolic-matrix-scalar>'
        "</pl-symbolic-matrix-input>",
    )
    with pytest.raises(ValueError, match="operation"):
        matrix.prepare(source, {})


@pytest.mark.parametrize("panel", ["question", "submission", "answer"])
@pytest.mark.parametrize("position", ["prefix", "suffix"])
@pytest.mark.parametrize("operation,identity", [("add", "0"), ("multiply", "1")])
def test_scalar_operator_and_initial_value_render(
    panel: str, position: str, operation: str, identity: str
) -> None:
    scalar = (
        f'<pl-symbolic-matrix-scalar position="{position}" operation="{operation}" '
        'answers-name="c" formula-editor="true"></pl-symbolic-matrix-scalar>'
    )
    needle = (
        "<pl-symbolic-input" if position == "prefix" else "</pl-symbolic-matrix-input>"
    )
    source = SOURCE.replace(needle, scalar + needle, 1)
    rendered = lxml.html.fragment_fromstring(matrix.render(source, {"panel": panel}))
    body = rendered.xpath('.//span[contains(@class, "pl-symbolic-matrix-input-body")]')[
        0
    ]
    classes = [child.get("class").split()[0] for child in body]
    if position == "prefix":
        expected = ["pl-symbolic-matrix-input-scalar"]
        if operation == "add":
            expected.append("pl-symbolic-matrix-input-operator")
        expected.append("pl-symbolic-matrix-input-matrix")
    else:
        expected = ["pl-symbolic-matrix-input-matrix"]
        if operation == "add":
            expected.append("pl-symbolic-matrix-input-operator")
        expected.append("pl-symbolic-matrix-input-scalar")
    assert classes == expected
    operators = body.xpath('./span[@class="pl-symbolic-matrix-input-operator"]')
    assert [operator.text for operator in operators] == (
        ["+"] if operation == "add" else []
    )
    scalar_input = rendered.xpath('.//pl-symbolic-input[@answers-name="c"]')[0]
    assert scalar_input.get("initial-value") == identity
    assert scalar_input.get("operation") is None


def test_authored_scalar_initial_value_overrides_operation_identity() -> None:
    source = SOURCE.replace(
        "</pl-symbolic-matrix-input>",
        '<pl-symbolic-matrix-scalar position="suffix" operation="add" '
        'answers-name="c" formula-editor="true" initial-value="7"></pl-symbolic-matrix-scalar>'
        "</pl-symbolic-matrix-input>",
    )
    rendered = lxml.html.fragment_fromstring(matrix.render(source, {}))
    scalar = rendered.xpath('.//pl-symbolic-input[@answers-name="c"]')[0]
    assert scalar.get("initial-value") == "7"
    parsed = matrix._Config.parse(source)
    assert parsed.suffix_term is not None
    assert parsed.suffix_term.native_element().get("initial-value") == "7"


def test_vector_term_renders_as_blank_native_input() -> None:
    source = SOURCE.replace(
        "</pl-symbolic-matrix-input>",
        '<pl-symbolic-matrix-term position="suffix" operation="add" '
        'value-type="vector" answers-name="point" formula-editor="true" '
        'variables="P"></pl-symbolic-matrix-term>'
        "</pl-symbolic-matrix-input>",
    ).replace('rows="2" columns="2"', 'rows="1" columns="4"')
    rendered = lxml.html.fragment_fromstring(matrix.render(source, {}))
    point = rendered.xpath('.//pl-symbolic-input[@answers-name="point"]')[0]
    assert point.get("initial-value") is None
    assert point.get("value-type") is None
    assert point.get("position") is None
    assert point.get("operation") is None
    assert point.get("aria-label") == "Matrix A, suffix vector"


@pytest.mark.parametrize(
    "attributes,match",
    [
        ('value-type="vector" operation="multiply" variables="P"', "must use"),
        (
            'value-type="vector" operation="add" variables="P,t" vector-variables="Q"',
            "vector-variables",
        ),
        (
            'value-type="vector" operation="add" variables="P,P"',
            "distinct",
        ),
        ('value-type="vector" operation="add" variables=""', "vector variables"),
    ],
)
def test_vector_term_rejects_invalid_configuration(attributes: str, match: str) -> None:
    source = SOURCE.replace(
        "</pl-symbolic-matrix-input>",
        f'<pl-symbolic-matrix-term position="suffix" {attributes} '
        'answers-name="point" formula-editor="true"></pl-symbolic-matrix-term>'
        "</pl-symbolic-matrix-input>",
    )
    with pytest.raises(ValueError, match=match):
        matrix._Config.parse(source)


def test_scalar_alias_rejects_value_type() -> None:
    source = SOURCE.replace(
        "</pl-symbolic-matrix-input>",
        '<pl-symbolic-matrix-scalar position="suffix" operation="add" '
        'value-type="vector" answers-name="point" formula-editor="true">'
        "</pl-symbolic-matrix-scalar></pl-symbolic-matrix-input>",
    )
    with pytest.raises(ValueError, match="pl-symbolic-matrix-term"):
        matrix._Config.parse(source)


def test_vector_term_requires_vector_shaped_matrix() -> None:
    source = SOURCE.replace(
        "</pl-symbolic-matrix-input>",
        '<pl-symbolic-matrix-term position="suffix" operation="add" '
        'value-type="vector" answers-name="point" formula-editor="true" '
        'variables="P"></pl-symbolic-matrix-term></pl-symbolic-matrix-input>',
    )
    with pytest.raises(ValueError, match="one-row or one-column"):
        matrix._Config.parse(source)


def test_scalar_uses_native_lifecycle_without_position_attribute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = SOURCE.replace(
        "</pl-symbolic-matrix-input>",
        '<pl-symbolic-matrix-scalar position="suffix" operation="add" answers-name="c" '
        'formula-editor="true"></pl-symbolic-matrix-scalar>'
        "</pl-symbolic-matrix-input>",
    )
    seen = []

    def process(phase, data, context):
        seen.append((phase, context["html"]))

    monkeypatch.setattr(matrix.question_phases, "process", process)
    data = {"options": {}}
    for phase in ["prepare", "parse", "grade", "test"]:
        getattr(matrix, phase)(source, data)
    assert [phase for phase, _ in seen] == ["prepare", "parse", "grade", "test"]
    for _, markup in seen:
        scalar = lxml.html.fragment_fromstring(markup)
        assert scalar.tag == "pl-symbolic-input"
        assert scalar.get("answers-name") == "c"
        assert scalar.get("position") is None
        assert scalar.get("operation") is None
        assert scalar.get("initial-value") == "0"


@pytest.mark.parametrize("rows,columns", [(1, 4), (4, 1), (2, 2)])
@pytest.mark.parametrize(
    "brackets", ["square", "round", "angle", "bar", "barbar", "none"]
)
def test_dimensions_and_brackets(rows: int, columns: int, brackets: str) -> None:
    source = SOURCE.replace(
        'rows="2" columns="2"', f'rows="{rows}" columns="{columns}"'
    )
    source = source.replace(
        'aria-label="Matrix A"', f'aria-label="Matrix A" brackets="{brackets}"'
    )
    matrix.prepare(source, {})
    rendered = matrix.render(source, {})
    assert f"brackets-{brackets}" in rendered
    assert f"repeat({columns}, max-content)" in rendered


@pytest.mark.parametrize(
    "old,new,match",
    [
        ('rows="2"', 'rows="0"', "positive integers"),
        ('columns="2"', 'columns="-1"', "positive integers"),
        ('columns="2"', 'columns="1"', "rows \\* columns"),
        ('rows="2"', 'rows="1.5"', "integer"),
        ('aria-label="Matrix A"', 'aria-label=" "', "aria-label"),
        ('aria-label="Matrix A"', 'aria-label="A" brackets="bad"', "brackets"),
        ('aria-label="Matrix A"', 'aria-label="A" display="wide"', "display"),
        (
            'aria-label="Matrix A"',
            'aria-label="A" placeholder-stub="n"',
            "placeholder-stub",
        ),
        ('aria-label="Matrix A"', 'aria-label="A" show-help-text="bad"', "boolean"),
        (
            'answers-name="a0"',
            'answers-name="a1"',
            'answers-name "a1" at child index 1',
        ),
        ('formula-editor="true"', 'formula-editor="false"', "formula-editor"),
        ('size="18"', 'size="0"', "size"),
        ('weight="2"', 'weight="2" label="x"', "label"),
        ("<pl-symbolic-input", "<pl-number-input", "Only pl-symbolic-input"),
        (
            "</pl-symbolic-matrix-input>",
            "Extra text</pl-symbolic-matrix-input>",
            "instructions",
        ),
    ],
)
def test_author_errors_are_reported(old: str, new: str, match: str) -> None:
    with pytest.raises((ValueError, TypeError), match=match):
        matrix.prepare(SOURCE.replace(old, new), {})


def test_authored_accessible_names_are_preserved_and_labels_are_escaped() -> None:
    source = SOURCE.replace(
        'answers-name="a0"', 'answers-name="a0" aria-label="First entry"'
    )
    source = source.replace('label="\\(A=\\)"', 'label="&lt;script&gt; &amp; \\(A=\\)"')
    rendered = lxml.html.fragment_fromstring(matrix.render(source, {}))
    assert rendered.find(".//pl-symbolic-input").get("aria-label") == "First entry"
    label = rendered.find(".//span[@aria-hidden='true']")
    assert label.text.strip() == "<script> & \\(A=\\)"
    assert label.find(".//script") is None
    assert "<script>" not in rendered.find(".//script").text


@pytest.mark.parametrize("panel", ["question", "submission", "answer"])
def test_label_grid_suffix_and_help_share_one_control(panel: str) -> None:
    source = SOURCE.replace(' label="', ' suffix="\\(\\mathrm{m}\\)" label="')
    rendered = lxml.html.fragment_fromstring(matrix.render(source, {"panel": panel}))
    control = rendered.find("span")
    children = list(control)
    assert children[0].get("class").startswith("pl-symbolic-matrix-input-label")
    assert children[1].get("class").startswith("pl-symbolic-matrix-input-body")
    assert children[2].get("class").startswith("pl-symbolic-matrix-input-suffix")
    assert children[2].text.strip() == r"\(\mathrm{m}\)"
    assert rendered.get("aria-describedby") == children[2].get("id")
    assert ("input-group" in control.get("class").split()) == (panel == "question")
    assert len(children) == (4 if panel == "question" else 3)
    if panel == "question":
        actions = children[-1]
        assert "pl-symbolic-matrix-input-actions" in actions.get("class").split()
        assert "pl-symbolic-matrix-input-keyboard" in actions[0].get("class").split()
        assert actions[0].get("aria-label") == "Toggle formula keyboard"
        assert actions[-1].get("class") == "pl-symbolic-matrix-input-help-slot"


@pytest.mark.parametrize("panel", ["question", "submission", "answer"])
@pytest.mark.parametrize(
    "attributes,leader,follower",
    [
        (r'latex-leader="2" latex-follower="\lambda"', "2", r"\lambda"),
        ('latex-leader="0"', "0", None),
        (r'latex-follower="\lambda"', None, r"\lambda"),
        ('latex-leader="" latex-follower="  "', None, None),
        (r'latex-leader="&lt;em&gt; \&amp;"', r"<em> \&", None),
        ("", None, None),
    ],
)
def test_latex_surrounds_the_matrix_inside_the_body(
    panel: str, attributes: str, leader: str | None, follower: str | None
) -> None:
    source = SOURCE.replace(" label=", f" {attributes} label=", 1)
    matrix.prepare(source, {})
    rendered = lxml.html.fragment_fromstring(matrix.render(source, {"panel": panel}))
    bracketed = rendered.find(
        ".//span[@class='pl-symbolic-matrix-input-matrix brackets-square']"
    )
    assert bracketed is not None
    body = bracketed.getparent()
    assert "pl-symbolic-matrix-input-body" in body.get("class").split()
    matrix_index = body.index(bracketed)
    for name, value, siblings in (
        ("leader", leader, list(body)[:matrix_index]),
        ("follower", follower, list(body)[matrix_index + 1 :]),
    ):
        if value is None:
            assert not siblings
        else:
            (affix,) = siblings
            assert affix.get("class") == f"pl-symbolic-matrix-input-latex-{name}"
            assert affix.text == rf"\({value}\)"
            assert len(affix) == 0


def test_inline_layout_can_complete_a_paragraph() -> None:
    rendered = matrix.render(SOURCE, {})
    paragraph = lxml.html.fromstring(f"<p>Before {rendered} after.</p>")
    assert paragraph.tag == "p"
    assert paragraph.find("div") is None
    group = paragraph.find("span")
    assert "pl-symbolic-matrix-input-inline" in group.get("class").split()
    assert group.tail == " after."


def test_block_layout_and_hidden_help() -> None:
    source = SOURCE.replace(
        'aria-label="Matrix A"',
        'aria-label="Matrix A" display="block" show-help-text="false"',
    )
    rendered = lxml.html.fragment_fromstring(matrix.render(source, {}))
    assert "pl-symbolic-matrix-input-inline" not in rendered.get("class").split()
    assert rendered.find(".//span[@class='pl-symbolic-matrix-input-help-slot']") is None
    assert all(
        cell.get("show-help-text") == "false"
        for cell in rendered.findall(".//pl-symbolic-input")
    )
    assert rendered.find(".//button[@aria-label='Toggle formula keyboard']") is not None
    assert "PLSymbolicMatrixInput" in rendered.find("script").text


@pytest.mark.parametrize("display", ["inline", "block"])
@pytest.mark.parametrize("panel", ["question", "submission", "answer"])
def test_answer_panels_size_values_to_content(display: str, panel: str) -> None:
    source = SOURCE.replace(
        'aria-label="Matrix A"', f'aria-label="Matrix A" display="{display}"'
    )
    rendered = lxml.html.fragment_fromstring(matrix.render(source, {"panel": panel}))
    cells = rendered.xpath(".//span[contains(@class, 'pl-symbolic-matrix-input-cell')]")
    grid = rendered.xpath(".//span[contains(@class, 'pl-symbolic-matrix-input-grid')]")[
        0
    ]

    if panel == "question":
        assert "pl-symbolic-matrix-input-response" not in rendered.get("class").split()
        assert {cell.get("style") for cell in cells} == {
            "min-width: max(10rem, 18ch)" if display == "inline" else "min-width: 10rem"
        }
        column_width = "max-content" if display == "inline" else "minmax(10rem, 1fr)"
    else:
        assert "pl-symbolic-matrix-input-response" in rendered.get("class").split()
        assert {cell.get("style") for cell in cells} == {"min-width: 0"}
        column_width = "max-content"
    assert grid.get("style") == f"grid-template-columns: repeat(2, {column_width})"


def test_readonly_grid_omits_the_keyboard_control() -> None:
    rendered = lxml.html.fragment_fromstring(
        matrix.render(SOURCE, {"panel": "question", "editable": False})
    )
    assert rendered.find(".//button[@aria-label='Toggle formula keyboard']") is None


@pytest.mark.parametrize("rows,columns", [(1, 1), (1, 3), (3, 1), (2, 2)])
def test_tail_buttons_stack_only_for_multiple_cells(rows: int, columns: int) -> None:
    source = (
        f'<pl-symbolic-matrix-input rows="{rows}" columns="{columns}" aria-label="Matrix">'
        + "".join(
            f'<pl-symbolic-input answers-name="a{index}" formula-editor="true"></pl-symbolic-input>'
            for index in range(rows * columns)
        )
        + "</pl-symbolic-matrix-input>"
    )
    rendered = lxml.html.fragment_fromstring(matrix.render(source, {}))
    control = rendered.find("span")
    actions = control[-1]
    classes = actions.get("class").split()
    assert "pl-symbolic-matrix-input-actions" in classes
    assert ("btn-group-vertical" in classes) == (rows * columns > 1)
    assert ("btn-group" in classes) == (rows * columns == 1)
    assert actions[0].get("aria-label") == "Toggle formula keyboard"
    assert actions[1].get("class") == "pl-symbolic-matrix-input-help-slot"
