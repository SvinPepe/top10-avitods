"""Day-2 research formulas over raw text. No corpus is shared across splits."""
from collections import Counter
from dataclasses import replace
from math import fsum, log

import numpy as np

from avitods.features import _tokens
from . import formulas

NEIGHBOR = "top10__title_similarity"
NAMES = ("idf__coverage", "bigram__coverage", NEIGHBOR)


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


def neighbor_similarity(data, text, weights):
    """Maximum weighted Jaccard against the other members of the original top ten."""
    if weights is None:
        raise ValueError("Missing training IDF")
    scores = text.pctr.to_numpy()
    result = np.full(len(scores), np.nan, dtype=np.float32)
    start = 0
    for size in data.group_sizes:
        stop = start + int(size)
        # RankingDataset is already sorted by string item_id within search_id.
        top = np.argsort(-scores[start:stop], kind="stable")[:10].tolist()
        words = [set(_tokens(t)[0]) for t in text.title.iloc[start:stop]]
        mass = [fsum(weights.get(w, 1.0) for w in row) for row in words]
        for i, row in enumerate(words):
            if not row:
                continue
            best = None
            for j in top:
                if i == j or not words[j]:
                    continue
                shared = fsum(weights.get(w, 1.0) for w in row & words[j])
                score = shared / (mass[i] + mass[j] - shared)
                if best is None or score > best:
                    best = score
                if best == 1:
                    break
            if best is not None:
                result[start + i] = best
        start = stop
    return result


def extend(data, text, names, weights):
    expected = {"query", "title"}
    if NEIGHBOR in names:
        expected.add("pctr")
    if not data.X.index.equals(text.index) or set(text) != expected:
        raise ValueError("Misaligned or invalid text")
    x = data.X.copy(deep=False)
    for name in names:
        if name == NEIGHBOR:
            x[name] = neighbor_similarity(data, text, weights)
            continue
        values = (coverage(q, t, name, weights) for q, t in zip(text["query"], text.title))
        x[name] = np.fromiter(values, dtype=np.float32, count=len(text))
    return replace(data, X=x, feature_names=list(x))
