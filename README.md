# pl-linear-input

A PrairieLearn element for editable linear combinations of symbolic vectors and matrices. It uses PrairieLearn's native symbolic formula editors for every scalar, component, and symbolic expression.

## Install

The `release` branch contains the element and Python helper. In a course using `pl-vendor` 0.7.1 or newer:

```sh
uv run --locked pl-vendor add pl-linear-input https://github.com/SybelBlue/pl-linear-input.git elements/pl-linear-input --branch release
uv run --locked pl-vendor check installed pl-linear-input
```

Install [plutil](https://github.com/SybelBlue/plutil) at `serverFilesCourse/plutil` as well. Commit the element addition before adding another package, since `pl-vendor` protects uncommitted manifest and lockfile changes. To use the Python helper, install it from the same release branch:

```sh
uv run --locked pl-vendor add pl-linear-input-helper https://github.com/SybelBlue/pl-linear-input.git serverFilesCourse/pl_linear_input --branch release --subdirectory vendor/pl_linear_input
uv run --locked pl-vendor check installed pl-linear-input-helper
```

The previous `pl-symbolic-matrix-input` API is available from the `v0.1.0` release tag:

```sh
uv run --locked pl-vendor add pl-symbolic-matrix-input https://github.com/SybelBlue/pl-linear-input.git elements/pl-symbolic-matrix-input --version "==0.1.0"
```

## Authoring

A direct vector or matrix is one implicit summand. Component mode (the default) generates a formula editor for each entry, while exposing one grouped answer name:

```html
<pl-linear-input aria-label="Matrix A" grading-method="component">
  <pl-matrix answers-name="A" rows="2" columns="2" variables="t"></pl-matrix>
</pl-linear-input>
```

For multiple terms, add one or more `<pl-summand>` children. Each summand contains an optional `<pl-scalar>`, exactly one `<pl-vector>` or `<pl-matrix>`, then an optional second `<pl-scalar>`. Child order sets prefix and suffix. Both scalars multiply the operand, and summands add. A summand cannot contain only a scalar.

```html
<pl-linear-input aria-label="Position vector" grading-method="total">
  <pl-summand>
    <pl-scalar answers-name="t" variables="t"></pl-scalar>
    <pl-vector answers-name="direction" length="3"></pl-vector>
  </pl-summand>
  <pl-summand>
    <pl-vector answers-name="point" length="3" mode="expression" variables="P"></pl-vector>
  </pl-summand>
</pl-linear-input>
```

`pl-vector` requires `length` and accepts `orientation="row"` (default `column`). `pl-matrix` requires `rows` and `columns`. Every operand in one input must have the same kind and shape. Each scalar and operand has a distinct `answers-name`. `formula-editor="true"` is automatic. Scalars start at `1` unless `initial-value` is set.

`mode="expression"` uses one symbolic editor for an entire vector or matrix expression such as `P+t*Q`. The operand's `variables` lists symbols accepted by PrairieLearn. `basis-variables` identifies the vector or matrix symbols when scalar coefficients also appear, for example `variables="P,Q,t" basis-variables="P,Q"`. If omitted, all variables are basis symbols. Expressions must be linear in these symbols and cannot have a scalar offset. Matching symbols across summands share independent coordinates during grading.

The element accepts `grading-method="component|exact|total|colinear"`. `component` (default) averages native component grades within each operand, then applies its `weight` alongside scalar weights. `exact` requires every field to match. `total` compares the summed result entry by entry. `colinear` compares the result as a nonzero scalar multiple of the reference, with a correct zero result handled separately. Missing values, format errors, nonfinite values, and nonlinear symbolic operands do not receive full credit.

The optional root attributes `label`, `suffix`, `latex-leader`, `latex-follower`, `brackets`, `display`, `placeholder`, and `show-help-text` control the shared display. One keyboard and one symbolic help control serve all editors. Each component receives an accessible row and column label.

Correct and submitted answer panels render complete answers as LaTeX, using the selected matrix bracket style (`bmatrix`, `pmatrix`, and so on). An invalid or incomplete submission keeps the structured field display so its feedback remains visible.

## Python answer helpers

`pl_linear_input` stores component answers as version 1 `symbolic_matrix` JSON under the operand's public answer name. The element generates private native cell names when it prepares the question and collects parsed cells into the same grouped representation. Scalar and expression operands use PrairieLearn's ordinary SymPy JSON values.

```python
import sympy as sp
from pl_linear_input import set_vector_answer, set_matrix_answer


def generate(data):
    set_vector_answer(data, "direction", [2, -1, 3])
    set_matrix_answer(data, "A", [[sp.Symbol("t"), 2], [0, 1]])
```

The helpers also write escaped `data["params"][name]["attrs"]` for question templates:

```html
{{! htmlmustache-disable customTagSchema }}
<pl-linear-input aria-label="Matrix A">
  <pl-matrix {{{params.A.attrs}}}></pl-matrix>
</pl-linear-input>
```

`get_vector_answer` and `get_matrix_answer` decode grouped submitted or correct answers to SymPy matrices. They return `None` for a missing answer or a format error. Both accept `output="numpy"`, `"list"`, or `"json"`. `matrix_to_json` and `json_to_matrix` provide direct serialization.

## Develop and test

With Python 3.13, uv, Node.js 24, pnpm 11, and Make installed, run `make deps` and `make check`. The Demo Gallery assessment contains example questions.
