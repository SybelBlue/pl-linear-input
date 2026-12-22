import prairielearn as pl
import sympy as sp


def generate(data: pl.QuestionData) -> None:
    t = sp.Symbol("t")
    for name, value in {
        "parameter": t,
        "direction-x": 2,
        "direction-y": -1,
        "direction-z": 3,
        "offset": 1,
    }.items():
        data["correct_answers"][name] = pl.sympy_to_json(
            sp.sympify(value), allow_trig_functions=True
        )
