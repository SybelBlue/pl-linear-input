# pl-symbolic-matrix-input

## Install in a PrairieLearn course

The `release` branch contains the element directory contents. In a course
using `pl-vendor` 0.7.1 or newer, run the following after adding `pl-vendor`
to the uv development dependencies.

```sh
uv run --locked pl-vendor add pl-symbolic-matrix-input https://github.com/SybelBlue/pl-symbolic-matrix-input.git elements/pl-symbolic-matrix-input --branch release
uv run --locked pl-vendor check installed pl-symbolic-matrix-input
```

Install [plutil](https://github.com/SybelBlue/plutil) at
`serverFilesCourse/plutil` before using the element. The demo course pins
the tested revision in `plvendor.lock`.

```sh
uv run --locked pl-vendor add plutil https://github.com/SybelBlue/plutil.git serverFilesCourse/plutil --branch release
```

To generate matrix cells and answers from Python, install the separate helper
package from the same release branch:

```toml
[tool.pl-vendor.packages.pl-symbolic-matrix-python]
path = "serverFilesCourse/pl_symbolic_matrix_input"
url = "https://github.com/SybelBlue/pl-symbolic-matrix-input.git"
branch = "release"
subdirectory = "vendor/pl_symbolic_matrix_input"
```

Then run `uv run --locked pl-vendor sync`. The helper lives in a stable release
subdirectory so question code imports `pl_symbolic_matrix_input` without reaching
inside the element's private directory.

## Usage

A fixed rectangular grid of native symbolic formula editors. List the
`pl-symbolic-matrix-cell` children in row order. Each child keeps its own answer name,
symbolic variables, answer key, weight, parsing, grading, and feedback. Course
graders can continue to accept alternative vectors or matrices across entries.

```html
<pl-symbolic-matrix-input
  aria-label="Matrix A"
  columns="2"
  label="\(A=\)"
  rows="2"
>
  <pl-symbolic-matrix-cell
    answers-name="a11"
    formula-editor="true"
    size="18"
    variables="x"
  ></pl-symbolic-matrix-cell>
  <pl-symbolic-matrix-cell
    answers-name="a12"
    formula-editor="true"
    size="18"
    variables="x"
  ></pl-symbolic-matrix-cell>
  <pl-symbolic-matrix-cell
    answers-name="a21"
    formula-editor="true"
    size="18"
    variables="x"
  ></pl-symbolic-matrix-cell>
  <pl-symbolic-matrix-cell
    answers-name="a22"
    formula-editor="true"
    size="18"
    variables="x"
  ></pl-symbolic-matrix-cell>
</pl-symbolic-matrix-input>
```

To add an editable term before or after a vector, place up to one
`pl-symbolic-matrix-term position="prefix"` and one with `position="suffix"`
among the children. Set `value-type="vector"` for a vector expression such as
`P`, `P+Q`, or `t*P`, or `value-type="scalar"` for an ordinary symbolic
expression. A vector term requires `operation="add"` and a one-row or
one-column matrix. A scalar term accepts `operation="add"` or
`operation="multiply"`. Every term has its own `answers-name`,
`formula-editor="true"`, and native `pl-symbolic-input` settings. For example,
the position vector of a line through the symbolic point `P` can be entered
as `t[d] + P`:

```html
<pl-symbolic-matrix-input aria-label="Position vector" rows="3" columns="1" grading-method="total">
  <pl-symbolic-matrix-term position="prefix" value-type="scalar" operation="multiply" answers-name="parameter" formula-editor="true" variables="t"></pl-symbolic-matrix-term>
  <pl-symbolic-matrix-cell answers-name="dx" formula-editor="true"></pl-symbolic-matrix-cell>
  <pl-symbolic-matrix-cell answers-name="dy" formula-editor="true"></pl-symbolic-matrix-cell>
  <pl-symbolic-matrix-cell answers-name="dz" formula-editor="true"></pl-symbolic-matrix-cell>
  <pl-symbolic-matrix-term position="suffix" value-type="vector" operation="add" answers-name="point" formula-editor="true" variables="P"></pl-symbolic-matrix-term>
</pl-symbolic-matrix-input>
```

The vector field accepts linear combinations of vector symbols. Each symbol's
coordinates are treated as independent when comparing results. For example,
`P + t[2,-1,3]` matches `P + 2t[1,-1/2,3/2]` under `total` grading. A different
symbol such as `Q` does not represent the same point. Declare the symbols in
`variables`; by default, all of them are vector symbols. When a vector
expression also contains scalar coefficients, list only its vector symbols in
`vector-variables`, for example `variables="P,Q,t" vector-variables="P,Q"` for
`P+t*Q`. A vector term cannot contain products of vector symbols or a nonzero
scalar offset. It starts blank unless an `initial-value` is provided.

The existing `pl-symbolic-matrix-scalar` tag remains available as a scalar
term. It requires `operation="add"` or `operation="multiply"` and behaves
like `pl-symbolic-matrix-term value-type="scalar"`:

```html
<pl-symbolic-matrix-input
  aria-label="Vector v"
  rows="1"
  columns="2"
  grading-method="total"
>
  <pl-symbolic-matrix-scalar
    position="prefix"
    operation="add"
    answers-name="left"
    formula-editor="true"
  ></pl-symbolic-matrix-scalar>
  <pl-symbolic-matrix-cell
    answers-name="v1"
    formula-editor="true"
  ></pl-symbolic-matrix-cell>
  <pl-symbolic-matrix-cell
    answers-name="v2"
    formula-editor="true"
  ></pl-symbolic-matrix-cell>
  <pl-symbolic-matrix-scalar
    position="suffix"
    operation="multiply"
    answers-name="right"
    formula-editor="true"
  ></pl-symbolic-matrix-scalar>
</pl-symbolic-matrix-input>
```

### Generate an answer grid from Python

`set_matrix_answer` accepts a rectangular nested sequence, a SymPy matrix, a
one- or two-dimensional NumPy array, or the versioned symbolic matrix JSON
format described below. A one-dimensional sequence becomes a column vector;
pass `vector_orientation="row"` for a row vector. It writes one native symbolic
answer per cell and places versioned shape and input metadata in
`data["params"]`. It also provides escaped attribute strings for compact
question templates:

```python
import sympy as sp
from pl_symbolic_matrix_input import set_matrix_answer


def generate(data):
    t = sp.Symbol("t")
    set_matrix_answer(data, "A", [[t, 2], [0, t + 1]])
```

Use the generated cells in row order in `question.html`:

```html
<pl-symbolic-matrix-input aria-label="Matrix A" {{{params.A.attrs}}}>
  {{#params.A.cells}}
  <pl-symbolic-matrix-cell {{{attrs}}}></pl-symbolic-matrix-cell>
  {{/params.A.cells}}
</pl-symbolic-matrix-input>
```

The Python helper can generate the matrix cells and both terms together:

```python
import sympy as sp
from pl_symbolic_matrix_input import MatrixTerm, set_matrix_answer

t, P = sp.symbols("t P")
set_matrix_answer(
    data,
    "line",
    [2, -1, 3],
    cell_variables=("t",),
    prefix_term=MatrixTerm(t, operation="multiply"),
    suffix_term=MatrixTerm(P, value_type="vector"),
)
```

Render `params.line.prefix_term` before `params.line.cells` and
`params.line.suffix_term` after them. Each term has an `attrs` string for
`pl-symbolic-matrix-term`, just as each cell has one for
`pl-symbolic-matrix-cell`. Use triple braces to insert them as attributes;
their values are already HTML-escaped. The matrix `attrs` contains its
dimensions. Keep `aria-label` and `grading-method` on the matrix element so
each question can choose them explicitly. `cell_variables` adds symbols that
students may use in cells even when the correct cell values are numeric.
For a vector expression with scalar coefficients, pass
`vector_variables=("P", "Q")` to `MatrixTerm`.
Use `variables=("P",)` to declare a symbol absent from the correct expression,
such as when a vector term's correct answer is zero.

The helper stores term answers under `line_prefix` and `line_suffix` in
`correct_answers`. `get_matrix_term_answer(data, "line", "suffix")` reads a
parsed term; it returns `None` when the term is absent, missing, or has a format
error. `get_matrix_answer(data, "line")` still reads just the matrix cells.
Its `output="json"` format contains the matrix cells; term answers retain
PrairieLearn's native symbolic JSON format under their separate answer names.
The original `rows`, `columns`, and per-cell metadata remain available for
custom templates.
HTMLMustache's static schema check cannot see required attributes supplied by
triple braces. Add `{{! htmlmustache-disable customTagSchema }}` to a question
using this compact form; PrairieLearn still validates the rendered element.

For custom grading, `get_matrix_answer(data, "A")` reconstructs the parsed
submission as a SymPy matrix. It returns `None` if any cell is missing or has
a native format error. Pass `source="correct_answers"` to read the reference,
or `output="numpy"` (object dtype) or `output="list"` (nested lists) for another
shape-preserving representation. Other symbolic inputs remain separate answers.

This displays `left + [v] right`. Scalar addition applies to every entry; multiplication
is shown by juxtaposition. Ordinary precedence applies, so each resulting
entry is `left + (entry × right)` in this example. With two additive scalars,
each entry is `left + entry + right`. Additive scalar inputs start at `0` and
multiplicative scalar inputs start at `1`. Set `initial-value` on a scalar to
override that default.

`rows`, `columns`, and a plain-language `aria-label` are required. `label` is
optional text, with inline MathJax supported. `suffix` adds text or inline math
after the grid. Like `pl-symbolic-input`, `display="inline"` is the default;
it keeps the control compact so it can flow within a paragraph. Set
`display="block"` to stretch the control across the available width on its own
line, sharing that space among the grid columns. The question panel
uses one input group with a leading label, any terms, the matrix, a
suffix, one shared keyboard button, and a final native symbolic help button.
The keyboard edits the most recently focused field, or the first field before
any is focused. Individual keyboard buttons are hidden, and the shared button
is omitted for read-only grids. Set `show-help-text="false"` to omit the help
button. With multiple fields, the keyboard and help buttons stack vertically
at the tail, with the keyboard above help. A single-field grid keeps the
buttons side by side.

Use `latex-leader` and `latex-follower` to display math before and after the
bracketed matrix, outside any editable terms and inside the input
border. Each optional attribute
takes raw LaTeX without math delimiters. For example, `latex-leader="2"`
and `latex-follower="\lambda"` display `2[matrix]λ`.
These expressions appear in the question, submission, and correct-answer panels.
These static expressions are display-only. Editable terms have their
own submitted answers and contribute to grading.

For several inline matrices, use a wrapping row such as
`<div class="d-flex flex-wrap align-items-start gap-3">`. A `flex-column`
parent stacks its children vertically regardless of the element's display mode.

`brackets` accepts `square` (the default), `round`, `angle`, `bar`, `barbar`, or
`none`. Use `bar` for single vertical bars as in determinant notation and
`barbar` for double vertical bars as in norm notation. Use one row or one
column for a vector.
Every cell must explicitly set `formula-editor="true"` so the native parser
uses the editor's submission format in every lifecycle phase.

In inline mode, each cell's `size` sets a minimum width in character units
(default 14, at least 10rem); cells in the same column fill the widest cell's
column. In block mode, cells expand to share the available width, retaining
that minimum. Cells in the same row share the height of the tallest input.
Submitted and correct answers size each value and matrix column to their contents,
even when the editable control uses block mode.
A grid that does not fit scrolls horizontally inside the control without
changing the row order.
Default placeholders use space-separated Unicode row and column subscripts,
such as `a₁ ₁` and `a₂ ₃` when both dimensions exceed 1.
Dimensions of size 1 are omitted: row and column
vectors use `v₁`, `v₂`, and so on; a single cell uses `v`.

Set `placeholder` on the grid to supply a template for all cells. A cell's own
`placeholder` overrides the grid's template, and `placeholder=""` clears it for
that cell. Both attributes replace `[[row]]` and `[[col]]` with 1-based
coordinates. All other text passes through literally, including LaTeX braces.
Use `\(` and `\)` around math in the formula editor's placeholder. For example,
`placeholder="\(\alpha_{[[row]],[[col]]}\)"` displays an alpha with subscript
`2,3` at row 2, column 3. To migrate from `placeholder-stub="n"`, use
`placeholder="\(n_{[[row]]}\)"` for a column vector,
`placeholder="\(n_{[[col]]}\)"` for a row vector, or
`placeholder="\(n_{[[row]],[[col]]}\)"` for a matrix.

The element supplies an accessible row/column name unless a child has its own
`aria-label`. The final cell supplies the native help popover; the element's
client script moves that button outside the brackets, to the end of the whole
input group after any suffix, while preserving its native popover content.
Put mathematical labels on the grid rather than its children. The grid appears
in question, submission, and correct-answer panels with native cell feedback.

The element composes PrairieLearn's native symbolic controls.

## Grading

Set `grading-method` on the matrix:

| Method                | Behavior                                                                                                                                                 |
| --------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `component` (default) | Native symbolic equivalence for each term and matrix cell; partial credit follows their weights.                                                         |
| `exact`               | Full credit only when every term and matrix cell matches its own answer; otherwise zero.                                                                 |
| `total`               | Full credit when the resulting vector or matrix matches the expected result after term additions and multiplications; otherwise zero.                    |
| `colinear`            | Full credit when the resulting vector or matrix is a nonzero scalar multiple of the expected result; otherwise zero. Entries remain in fixed positions. |

The matrix shows one weighted score badge at the end of the flow in question
and submission panels. Individual cell score badges are always hidden. The
correct-answer panel and an ungraded matrix show no score badge.

Managed cells and terms delegate preparation, parsing, grading, and
test generation to PrairieLearn's native symbolic input. The matrix applies
`exact`, `total`, or `colinear` grading after those native grades are complete,
retaining their weights. Without terms, `total` keeps its previous
all-cells-correct behavior. A zero result matches another zero result under
`total` or `colinear`.
For `colinear`, zero submissions do not match nonzero references; an exactly
correct zero matrix remains valid. Nonfinite entries are rejected.

Existing `pl-symbolic-input` children remain supported for `component` grading.
Use `pl-symbolic-matrix-cell` for `exact`, `total`, and `colinear` so later native
traversal cannot overwrite the matrix's combined grade. Canonical answers and
parsed submissions retain each field's answer name in all four modes.

## Develop and test

The `main` branch is a PrairieLearn development course. With Python 3.13,
uv, Node.js 24, pnpm 11, and Make installed, run `make deps` and `make check`.
The Demo Gallery assessment contains example questions.
Use `make release-dry-run` to inspect the files mapped into a release.

The first version imports the element from Calculus III commit `20a98db76105a05031c919c86a82c7028e76799e`.
