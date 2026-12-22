import prairielearn as pl
import sympy as sp


def generate(data: pl.QuestionData) -> None:
    t = sp.Symbol("t")
    P = sp.Symbol("P")
    for name, value in {
        "parameter": t,
        "direction-x": 2,
        "direction-y": -1,
        "direction-z": 3,
        "offset": P,
    }.items():
        data["correct_answers"][name] = pl.sympy_to_json(
            sp.sympify(value), allow_trig_functions=True
        )
