import prairielearn as pl
import sympy as sp


def generate(data: pl.QuestionData) -> None:
    t = sp.Symbol("t")
    for name, value in {"left": 2, "a11": t, "a12": 2, "right": 3}.items():
        data["correct_answers"][name] = pl.sympy_to_json(
            sp.sympify(value), allow_trig_functions=True
        )
