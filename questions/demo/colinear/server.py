import prairielearn as pl
import sympy as sp
from pl_linear_input import set_vector_answer


def generate(data: pl.QuestionData) -> None:
    set_vector_answer(data, "v", [sp.Symbol("t"), 2], orientation="row")
