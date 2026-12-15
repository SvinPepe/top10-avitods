"""Context for reranking. Only age of a matching prior impression crosses searches."""
from collections import Counter
from functools import lru_cache
import re

import numpy as np
import pandas as pd

from .context import standardize, tokenize, trigrams


def prior_impressions(raw):
    """Elapsed time since first appearance of this listing in the same context.

    Age is measured on the same item, within one day. Later ages and ties cannot
    lower the minimum. Only the elapsed time is used, never counts of later rows.
    Run on the full unlabelled partition *before* selecting training groups.
    """
    if "target" in raw:
        raise ValueError("Prior impressions must be unlabelled")
    keys = ["day", "item_id", "query", "location_id", "user_views_7d"]
    age = raw.item_age_days
    first = age.groupby([raw[key] for key in keys], sort=False, dropna=False).transform("min")
    gap = ((age - first) * 86400).where(raw[keys].notna().all(axis=1), 0)
    flag = (gap > 10).astype(np.float32)
    return pd.DataFrame({
        "rep_exposed": flag, "rep_old": gap > 120,
        "rep_gap": np.log1p(gap.clip(0, 1800)),
        "rep_rel": standardize(flag, raw.search_id),
    }, index=raw.index, dtype=np.float32).fillna(0)


_TRANSLIT = str.maketrans(dict(zip(
    "абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
    "a b v g d e e zh z i i k l m n o p r s t u f h c ch sh sh - y - e u ya".split(),
    strict=True,
)))


@lru_cache(maxsize=8192)
def consonants(word):
    """A coarse cross-script match, complementary to exact words and trigrams."""
    if word.isdecimal():
        return word
    text = re.sub("zh|sh|ch|sch", "z", word.translate(_TRANSLIT))
    text = text.replace("ph", "f").replace("ck", "k").replace("c", "k").replace("w", "v")
    return re.sub("[aeiouy]", "", text) or word


def stem(word):
    if len(word) > 3 and re.search("[а-я]", word):
        shorter = re.sub(
            "(ого|ых|ие|ка|ного|ая|яя|ый|ой|ое|ее|ые|ий|ам|ов|ами|ах|ях|а|ы|у|я|и|е|о|ь)$",
            "", word)
        if len(shorter) >= 3:
            return shorter
    return word


def prefix(word):
    return word if word.isdecimal() else word[:4]


def lexical(query, titles):
    """Contrast query terms by local IDF. Never truncate numbers."""
    n = len(titles)
    result = {}
    for name, encode in (("word", None), ("prefix", prefix), ("sound", consonants),
                         ("root", stem)):
        rows = titles if encode is None else [set(map(encode, row)) for row in titles]
        terms = sorted(query if encode is None else set(map(encode, query))) or [""]
        if name in ("word", "prefix"):
            df = Counter(word for row in rows for word in row)
            other = [row.difference(terms) for row in rows]
            result[name + "_single"] = [sum(df[w] == 1 for w in row) for row in other]
            if name == "word":
                result["word_extra"] = [sum(w.isdecimal() for w in row) for row in other]
                result["word_first"] = [terms[0] in row for row in rows]
                continue
        hit = np.array([[w in row for w in terms] for row in rows], np.float32)
        length = np.array([len(row) for row in rows], np.float32)
        weight = np.log((n + 1) / (hit.sum(0) + 1))
        coverage = hit @ weight
        if name == "prefix":
            result["prefix_bm"] = coverage / (1 + .2 * length)
            result["prefix_best"] = (hit * weight).max(axis=1)
        else:
            result[name + "_rarer"] = coverage / (length + 1)
            if name == "sound":
                sizes = np.array([np.sqrt(len(w)) for w in terms], np.float32)
                result["sound_comb"] = hit @ (weight * sizes)
    return result


def similarity(rows):
    """Pairwise Dice with a zero diagonal and deterministic column order."""
    index = {}
    for row in rows:
        for word in sorted(row):
            index.setdefault(word, len(index))
    x = np.zeros((len(rows), len(index)), np.float32)
    for vector, row in zip(x, rows, strict=True):
        for word in row:
            vector[index[word]] = 1
    length = x.sum(1)
    score = (x @ x.T) * 2 / (length[:, None] + length + .01)
    np.fill_diagonal(score, 0)
    return score


# Each column after a kernel is a weighted average among the *other* items.
_SIGNALS = ["p_z", "cover_z", "local", "age_rank", "price_rank", "seen", "latin"]
_COMPARISONS = [
    "price_p_z", "price_local", "price_seen", "price_cover_z", "price_better", "price_near",
    "price_age_rank", "price_hit", "price_price_rank", "price_cheaper",
    "joint_p_z", "joint_local", "joint_seen", "joint_price_rank",
    "text_price_rank", "text_latin", "text_seen", "text_local", "text_cover_z",
    "joint_cheaper", "joint_cover_z", "joint_better", "joint_age_rank",
    "age_day", "age_gap", "age_hour", "age_3gap", "age_maxsim", "age_exact",
]
_NORMALIZE = [
    "price_p_z", "price_local", "price_seen", "joint_p_z", "joint_local",
    "joint_seen", "text_price_rank", "price_cover_z", "text_cover_z", "age_day",
]
_TERMS = [
    "prefix_bm", "prefix_best", "sound_comb", "sound_rarer", "prefix_single",
    "word_single", "word_extra", "root_rarer", "word_first",
]
_POOL = [
    "broad_intent", "broad_popularity", "mid_popularity", "mid_numbers",
    "joint_intent", "word_intent", "intent_extra", "popular_extra", "relevant_extra",
    "other_cover", "relevant_price", "intent_price", "intent_near",
]


def _comparisons(out, gram, price, age_days, signals):
    price_diff = abs(price[:, None] - price)
    np.fill_diagonal(price_diff, 1e6)
    age_diff = abs(age_days[:, None] - age_days)
    np.fill_diagonal(age_diff, 1e6)
    age_diff = age_diff.astype(np.float32) * 86400
    hour = np.exp(-age_diff / 3600)
    third = min(max(0, len(price) - 2), 2)
    out.update({
        "age_day": np.exp(-age_diff / 86400).sum(1) / len(price),
        "age_gap": np.log1p(age_diff.min(1)), "age_hour": hour.sum(1),
        "age_3gap": np.log1p(np.partition(age_diff, third, axis=1)[:, third]),
        "age_maxsim": (hour * gram).max(1), "age_exact": (age_diff <= 1).sum(1),
    })

    z = signals[:, 0].clip(-2.5, 3)
    gram2 = gram ** 2
    mixed = np.exp(-price_diff) * gram2
    for name, weights in (("text", gram2), ("price", np.exp(-price_diff / .3)),
                          ("joint", mixed)):
        total = weights.sum(1)
        mean = (weights @ signals) / (total[:, None] + (.25 if name == "joint" else .5))
        for j, key in enumerate(_SIGNALS):
            out[name + "_" + key] = mean[:, j]
        if name != "text":
            out[name + "_better"] = (weights * (z[None, :] > z[:, None])).sum(1) / (total + .25)
            out[name + "_cheaper"] = (
                (weights * (price[None, :] < price[:, None])).sum(1) / (total + .25))
    out["price_near"] = (price_diff < .15).sum(1)
    out["price_hit"] = (np.exp(-price_diff / .25) * gram).sum(1)
    return price_diff, mixed


def _pool(out, words, query, price_diff, mixed, signals, extras):
    """Pool evidence about the query intent from other high-scoring alternatives."""
    p = signals[:, 0].clip(-2, 2.5)
    q = signals[:, 2].clip(-2, 2.5)
    distance, popularity, numbers = extras.T
    intent = np.exp(.5 * p + .4 * q - 1.25 * distance)
    other = similarity([trigrams(row - query) for row in words])
    by_price = np.exp(-price_diff)
    by_word = similarity(words) * by_price
    far, mid = np.exp(-.6 * price_diff), np.exp(-2 * price_diff)

    def smooth(w, value, prior=.15):
        return (w / (w.sum(1)[:, None] + prior)) @ value

    out.update({
        "broad_intent": smooth(far, intent, .4),
        "broad_popularity": (far @ p) / len(words),
        "mid_popularity": smooth(mid, popularity, .4),
        "mid_numbers": smooth(mid, numbers, .4),
        "joint_intent": smooth(mixed, intent),
        "word_intent": smooth(by_word, intent),
        "other_cover": smooth(other * by_price, signals[:, 1].clip(-3, 3)),
    })
    for name, prior in (("popular", np.exp(p)), ("relevant", np.exp(q)), ("intent", intent)):
        weight = np.tile(prior, (len(words), 1))
        np.fill_diagonal(weight, 0.)
        weight /= weight.sum(1)[:, None] + .1
        out[name + "_extra"] = (weight * other).sum(1)
        out[name + "_price"] = (weight * np.minimum(price_diff, 2.5)).sum(1)
        out[name + "_near"] = (weight * by_price).sum(1)


def design(raw, x, linear, sizes, prior, *, pool=True):
    """Create the extra linear and tree columns for complete, unlabelled slates."""
    if any("target" in df or not df.index.equals(raw.index) for df in (raw, x, linear, prior)):
        raise ValueError("Expected aligned unlabelled inputs")
    if not np.array_equal(raw.groupby("search_id", sort=False).size().to_numpy(), sizes):
        raise ValueError("Incomplete searches")
    groups = np.repeat(np.arange(len(sizes)), sizes)
    if not np.array_equal(pd.factorize(raw.search_id, sort=False)[0], groups):
        raise ValueError("Non-contiguous searches")

    prices = x.log_price.to_numpy()
    age = raw.item_age_days.to_numpy()
    titles = raw.title.fillna("").to_numpy()
    queries = raw["query"].fillna("").to_numpy()
    signals = linear[_SIGNALS].to_numpy()
    extras = linear[["dist", "gram_z", "numbers"]].to_numpy()
    outputs = {key: np.empty(len(raw), np.float32)
               for key in _COMPARISONS + _TERMS + (_POOL if pool else [])}
    for stop, n in zip(sizes.cumsum(), sizes, strict=True):
        sl = slice(stop - n, stop)
        query = set(tokenize(min((s for s in queries[sl] if s), default="")))
        words = [set(tokenize(t)) for t in titles[sl]]
        result = lexical(query, words)
        gram = similarity([trigrams(row) for row in words])
        diff, joint = _comparisons(result, gram, prices[sl], age[sl], signals[sl])
        if pool:
            _pool(result, words, query, diff, joint, signals[sl], extras[sl])
        for key, column in outputs.items():
            column[sl] = result[key]
    frame = pd.DataFrame(outputs, index=raw.index)

    def relative(names):
        return standardize(frame[names], groups).add_prefix("relative_")

    parts = [frame[_COMPARISONS], relative(_NORMALIZE), prior, frame[_TERMS],
             relative(["prefix_bm", "sound_comb", "sound_rarer", "word_single"])]
    if pool:
        parts += [frame[_POOL], relative(["broad_intent", "word_intent", "intent_extra",
                                         "relevant_price"])]
    return pd.concat(parts, axis=1).astype(np.float32).fillna(0.)



class PeerRanker:
    """Use one set of base features for the candidate and its paired control."""

    def __init__(self, candidate, reference):
        self.candidate = candidate
        self.reference = reference

    @classmethod
    def fit(cls, raw, data, spec, control=None):
        from .model import Ranker, linear_features, tree_features

        if "target" in raw or data.y is None:
            raise ValueError("Keep labels separate from the full raw partition")
        previous = prior_impressions(raw).loc[data.keys.index]
        part = raw.loc[data.keys.index]
        x = tree_features(data)
        base = linear_features(part, data, x)
        ref = Ranker.fit_design(data, control, x, base) if control is not None else None
        extra = design(part, x, base, data.group_sizes, previous)
        candidate = Ranker.fit_design(data, spec, pd.concat([x, extra], axis=1),
                                     pd.concat([base, extra], axis=1))
        return cls(candidate, ref)

    def predict(self, raw, data):
        from .model import linear_features, tree_features

        if "target" in raw or data.y is not None:
            raise ValueError("Inference must be unlabelled")
        x = tree_features(data)
        base = linear_features(raw, data, x)
        extra = design(raw, x, base, data.group_sizes, prior_impressions(raw))
        result = self.candidate.predict_design(
            data, pd.concat([x, extra], axis=1), pd.concat([base, extra], axis=1))
        if self.reference is not None:
            result["slate-02"] = self.reference.predict_design(data, x, base)["ensemble"]
        return result
