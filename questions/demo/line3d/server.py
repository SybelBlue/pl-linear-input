import prairielearn as pl
import sympy as sp
from pl_symbolic_matrix_input import MatrixTerm, set_matrix_answer


def generate(data: pl.QuestionData) -> None:
    t = sp.Symbol("t")
    P = sp.Symbol("P")
    set_matrix_answer(
        data,
        "line",
        [2, -1, 3],
        cell_variables=("t",),
        prefix_term=MatrixTerm(t, operation="multiply"),
        suffix_term=MatrixTerm(P, value_type="vector"),
    )
