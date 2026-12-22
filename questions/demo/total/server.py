import prairielearn as pl
import sympy as sp
from pl_linear_input import set_vector_answer


def generate(data: pl.QuestionData) -> None:
    set_vector_answer(data, "direction", [3, 0], orientation="row")
    set_vector_answer(data, "offset", [2, 8], orientation="row")
    data["correct_answers"]["parameter"] = pl.sympy_to_json(sp.Symbol("t"))
