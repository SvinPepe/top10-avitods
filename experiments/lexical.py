"""Day-2 research formulas over raw text. No corpus is shared across splits."""
from collections import Counter
from dataclasses import replace
from math import fsum, log

import numpy as np

from avitods.features import _tokens
from . import formulas

NAMES = ("idf__coverage", "bigram__coverage")


def normalize(columns):
    if not isinstance(columns, list):
        raise ValueError("Expected a feature list")
    base = formulas.normalize([c for c in columns if c not in NAMES])
    lexical = [c for c in NAMES if c in columns]
    result = base + lexical
    if len(result) != len(columns) or sum("__" in c for c in result) > 3:
        raise ValueError("Duplicate feature or too many formulas")
    return result


def fit_idf(items):
    if set(items) != {"item_id", "title"}:
        raise ValueError("Expected only training item IDs and titles")
    titles = items.loc[items.title.notna() & items.title.ne("")].drop_duplicates("item_id").title
    counts = Counter()
    for title in titles:
        counts.update(set(_tokens(title)[0]))
    return {w: log((len(titles) + 1) / (n + 0.5)) for w, n in counts.items()}


def coverage(query, title, name, weights=None):
    q, t = _tokens(query)[0], _tokens(title)[0]
    if name == "bigram__coverage":
        pairs = set(zip(q, q[1:]))
        return len(pairs.intersection(zip(t, t[1:]))) / len(pairs) if pairs else np.nan
    if name != "idf__coverage" or weights is None:
        raise ValueError("Expected an IDF dictionary fitted on train")
    words = dict.fromkeys(q)
    present = set(t)
    total = fsum(weights.get(w, 0) for w in words)
    return fsum(weights.get(w, 0) for w in words if w in present) / total if total else np.nan


def extend(data, text, names, weights):
    if not data.X.index.equals(text.index) or set(text) != {"query", "title"}:
        raise ValueError("Misaligned or invalid text")
    x = data.X.copy(deep=False)
    for name in names:
        values = (coverage(q, t, name, weights) for q, t in zip(text["query"], text.title))
        x[name] = np.fromiter(values, dtype=np.float32, count=len(text))
    return replace(data, X=x, feature_names=list(x))
