"""Bounded feature expressions over label-free columns of the current split."""
import numpy as np
import pandas as pd

from . import preconfirm

EXTRA = preconfirm.TEXT + preconfirm.PRICE
BASE = ("pctr", "pctr_rank", "pctr_gap", "pctr_z", "log_price", "price_rank",
        "price_delta", "log_age", "age_rank", "query_coverage", "title_coverage",
        "jaccard", "numeric_match", "query_in_title", "absolute_price_delta",
        "seen_item", "seen_category", "user_history_present")


def normalize(columns):
    if not isinstance(columns, list) or len(columns) > len(EXTRA) + 3:
        raise ValueError("Expected a list of extra features and at most three formulas")
    formulas = []
    for name in columns:
        if not isinstance(name, str):
            raise ValueError("Invalid feature name")
        if name in EXTRA:
            continue
        op, *args = name.split("__")
        arity = {"rank": 1, "gap": 1, "mul": 2, "diff": 2}.get(op)
        if (arity != len(args) or any(a not in BASE + EXTRA for a in args)
                or len(set(args)) != len(args)):
            raise ValueError("Unknown or invalid feature formula")
        if op == "mul":
            args.sort()
        formulas.append("__".join([op, *args]))
    result = [x for x in EXTRA if x in columns] + sorted(formulas)
    if len(formulas) > 3 or len(set(result)) != len(columns):
        raise ValueError("Duplicate feature or too many formulas")
    return result


def build(x, groups, extra, columns):
    if not x.index.equals(groups.index) or (extra is not None and not x.index.equals(extra.index)):
        raise ValueError("Misaligned feature inputs")

    def source(field):
        return (extra if field in EXTRA else x)[field]

    result = {}
    for name in normalize(columns):
        if name in EXTRA:
            result[name] = source(name)
            continue
        op, field, *rest = name.split("__")
        a = source(field)
        if op == "rank":
            value = a.groupby(groups, sort=False).rank(pct=True, method="average")
        elif op == "gap":
            value = a.groupby(groups, sort=False).transform("max") - a
        elif op == "mul":
            value = a * source(rest[0])
        else:
            value = a - source(rest[0])
        value = value.astype(np.float32)
        if np.isinf(value).any():
            raise ValueError("Infinite derived feature")
        result[name] = value
    return pd.DataFrame(result, index=x.index)
