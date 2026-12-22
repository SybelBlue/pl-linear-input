import prairielearn as pl
import sympy as sp
from pl_symbolic_matrix_input import set_matrix_answer


def generate(data: pl.QuestionData) -> None:
    t = sp.Symbol("t")
    set_matrix_answer(data, "A", [[t, 2], [0, t + 1]])
