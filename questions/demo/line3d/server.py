import prairielearn as pl
import sympy as sp
from pl_linear_input import set_vector_answer


def generate(data: pl.QuestionData) -> None:
    set_vector_answer(data, "direction", [2, -1, 3])
    data["correct_answers"]["parameter"] = pl.sympy_to_json(sp.Symbol("t"))
    data["correct_answers"]["offset"] = pl.sympy_to_json(sp.Symbol("P"))
