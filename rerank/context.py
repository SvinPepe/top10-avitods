"""Features computed only among the alternatives in the current search."""
from functools import lru_cache
import re
import unicodedata

import numpy as np
import pandas as pd


# All categorical features are constant inside the official searches. Avoid
# target statistics on them. Keep the old frozen feature builder unchanged.
DROP = ["location_id", "category", "location_share", "title_missing",
        "query_missing", "query_hidden", "title_hidden"]


def standardize(v, groups):
    by_search = v.groupby(groups, sort=False)
    return (v - by_search.transform("mean")) / (by_search.transform("std") + 0.01)


def relative_text(x, groups):
    """Contrast each field with the text of all titles for the same query."""
    def rank(v):
        return v.groupby(groups, sort=False).rank(pct=True)

    def agg(v, op):
        return v.groupby(groups, sort=False).transform(op)

    cover, dice = x.trigram_cover, x.trigram_dice
    sim = (cover + dice + x.query_coverage + x.title_coverage) / 4
    return pd.DataFrame({
        "t_rank": rank(cover), "t_delta": cover - agg(cover, "mean"),
        "td_rank": rank(dice), "td_gap": dice - agg(dice, "max"),
        "tc_z": standardize(cover, groups), "td_z": standardize(dice, groups),
        "t_max": agg(cover, "max"), "t_mean": agg(cover, "mean"),
        "td_mean": agg(dice, "mean"), "sim": sim, "sim_rank": rank(sim),
        "sim_z": standardize(sim, groups), "sim_gap": agg(sim, "max") - sim,
        "qcov_rank": rank(x.query_coverage), "jrank": rank(x.jaccard),
        "title_rank": rank(x.title_length),
    }, index=x.index, dtype=np.float32)


def nearest_age_gap(age, groups):
    """Seconds to the closest other listing in the search, capped at a week."""
    cap = 7 * 86400
    values = age.to_numpy(dtype=float)
    order = np.lexsort((values, groups))
    same = groups[order][:-1] == groups[order][1:]
    delta = np.diff(values[order]) * 86400
    delta = np.where(same & np.isfinite(delta), delta, cap)
    result = np.empty(len(age))
    result[order] = np.minimum(np.r_[delta, cap], np.r_[cap, delta])
    return np.minimum(result, cap)


@lru_cache(maxsize=4096)
def tokenize(text):
    clean = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    return tuple(re.findall(r"[^\W\d_]+|\d+", clean.replace("[скрыто]", " ")))


def trigrams(tokens):
    out = set()
    for token in tokens:
        if len(token) <= 2 or token.isdecimal():
            out.add("=" + token)
        else:
            padded = "^" + token + "$"
            out.update(padded[i:i + 3] for i in range(len(token)))
    return out


def neighborhood(query, titles, relative_pctr, log_price, *, extended):
    """Local IDF and pCTR of similar titles. Exclude self from all neighbors."""
    n = len(titles)
    index = {}
    for row in titles:
        for token in sorted(row):
            index.setdefault(token, len(index))
    # Dense only within one search. Columns are ordered deterministically.
    x = np.zeros((n, len(index)), np.float32)
    for vector, row in zip(x, titles, strict=True):
        for token in row:
            vector[index[token]] = 1
    q = np.zeros(len(index), np.float32)
    for token in query:
        if token in index:
            q[index[token]] = 1
    weight = np.log((n + 1) / (x.sum(0) + 0.5)) + 0.25
    cosine = (x @ (q * weight)) / np.sqrt((x @ weight + 0.1) * (q @ weight + 0.1))

    def similarity(features):
        lengths = features.sum(1)
        matrix = (features @ features.T) * 2 / (lengths[:, None] + lengths + 0.01)
        np.fill_diagonal(matrix, 0)
        return matrix

    def popularity(matrix):
        return (matrix @ relative_pctr + 0.5) / (matrix.sum(1) + 0.5)

    sim = similarity(x)
    out = [popularity(sim), popularity(similarity(x * (1 - q))), cosine]
    if extended:
        kernel = sim ** 3
        neighbor_price = (kernel @ log_price + 0.25 * log_price) / (kernel.sum(1) + 0.25)
        out.extend([sim.sum(1) / max(n - 1, 1), sim.max(1), log_price - neighbor_price])
    return np.column_stack(out)


NEIGHBOR_COLUMNS = [
    "gram_pctr", "gram_other_pctr", "gram_cos", "gram_avg", "gram_best",
    "similar_price", "word_pctr", "word_other_pctr", "word_cos", "extra_words", "first_match",
]


def neighbors(raw, sizes):
    if "target" in raw or sum(map(int, sizes)) != len(raw):
        raise ValueError("Expected unlabelled, complete searches")
    titles = raw.title.fillna("").to_numpy()
    queries = raw["query"].fillna("").to_numpy()
    p = raw.pctr.to_numpy(np.float32)
    price = np.log1p(raw.price.fillna(0).to_numpy(np.float32))
    features = np.empty((len(raw), len(NEIGHBOR_COLUMNS)), np.float32)
    for stop, size in zip(np.cumsum(sizes), sizes, strict=True):
        start = stop - size
        sl = slice(start, stop)
        # The organizer supplies one query per search. Use a non-empty
        # copy if a row is missing. Resolve conflicts without using row order.
        text = min((s for s in queries[sl] if s), default="")
        query = set(tokenize(text))
        sequence = [tokenize(title) for title in titles[sl]]
        words = [set(tokens) for tokens in sequence]
        relative_pctr = p[sl] / (p[sl].mean() + 0.001)
        features[sl, :6] = neighborhood(
            trigrams(query), [trigrams(row) for row in words], relative_pctr,
            price[sl], extended=True)
        features[sl, 6:9] = neighborhood(
            query, words, relative_pctr, price[sl], extended=False)
        for row, (tokens, unique) in enumerate(zip(sequence, words, strict=True), int(start)):
            features[row, 9] = sum(not w.isdecimal() for w in unique - query)
            features[row, 10] = next((i for i, w in enumerate(tokens) if w in query), np.nan)
    return pd.DataFrame(features, index=raw.index, columns=NEIGHBOR_COLUMNS)
