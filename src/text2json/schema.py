"""Everything about the JSON format: building targets, parsing model output, scoring it.

No torch here on purpose, so all of it is unit-tested quickly and shared by
evaluation and by the GRPO reward functions (the model is scored exactly the
way it is rewarded).
"""

import json
import re

# Few-NERD coarse types, in the order of its label ids (0 = O / no entity)
TAGS = ["O", "art", "building", "event", "location", "organization", "other", "person", "product"]
KEYS = TAGS[1:]

_NO_SPACE_BEFORE = {".", ",", ":", ";", "!", "?", ")", "]", "}", "%", "'s", "n't", "'"}
_NO_SPACE_AFTER = {"(", "[", "{", "$"}


def detokenize(tokens: list[str]) -> str:
    out = ""
    for tok in tokens:
        if out and tok not in _NO_SPACE_BEFORE and out[-1] not in _NO_SPACE_AFTER:
            out += " "
        out += tok
    return out


def tokens_to_record(tokens: list[str], tags: list[int]) -> dict[str, list[str]]:
    """Few-NERD uses IO tagging: a run of tokens with the same tag is one entity."""
    record = {k: [] for k in KEYS}
    span, current = [], 0
    for tok, tag in list(zip(tokens, tags)) + [("", 0)]:
        if tag != current and span:
            name = detokenize(span)
            if name not in record[TAGS[current]]:
                record[TAGS[current]].append(name)
            span = []
        if tag:
            span.append(tok)
        current = tag
    return record


def to_json(record: dict) -> str:
    return json.dumps(record, ensure_ascii=False)


def parse_output(text: str) -> dict | None:
    """Pull the first JSON object out of a model reply (tolerates ```json fences and chatter)."""
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    if start < 0:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def follows_schema(obj: dict | None) -> bool:
    return (
        isinstance(obj, dict)
        and set(obj) == set(KEYS)
        and all(isinstance(v, list) and all(isinstance(s, str) for s in v) for v in obj.values())
    )


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def entity_set(obj: dict | None) -> set[tuple[str, str]]:
    """(type, name) pairs. Unknown keys and non-string values are ignored."""
    if not isinstance(obj, dict):
        return set()
    return {
        (k, _norm(s))
        for k, v in obj.items() if k in KEYS and isinstance(v, list)
        for s in v if isinstance(s, str) and s.strip()
    }


def prf(pred: set, gold: set) -> tuple[int, int, int]:
    """True positives, predicted count, gold count."""
    return len(pred & gold), len(pred), len(gold)


def f1(tp: int, n_pred: int, n_gold: int) -> float:
    if n_pred == 0 and n_gold == 0:
        return 1.0  # correctly found nothing
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def score(outputs: list[str], targets: list[str]) -> dict:
    parsed = [parse_output(o) for o in outputs]
    golds = [json.loads(t) for t in targets]
    tp = n_pred = n_gold = 0
    per_type = {k: [0, 0, 0] for k in KEYS}
    exact = 0
    for p, g in zip(parsed, golds):
        ps, gs = entity_set(p), entity_set(g)
        a, b, c = prf(ps, gs)
        tp, n_pred, n_gold = tp + a, n_pred + b, n_gold + c
        exact += ps == gs
        for k in KEYS:
            pk, gk = {e for e in ps if e[0] == k}, {e for e in gs if e[0] == k}
            per_type[k] = [x + y for x, y in zip(per_type[k], prf(pk, gk))]
    n = len(outputs)
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_gold if n_gold else 0.0
    return {
        "n": n,
        "valid_json_rate": sum(p is not None for p in parsed) / n,
        "schema_ok_rate": sum(follows_schema(p) for p in parsed) / n,
        "exact_match_rate": exact / n,
        "precision": precision,
        "recall": recall,
        "f1": f1(tp, n_pred, n_gold),
        "f1_per_type": {k: round(f1(*v), 4) for k, v in per_type.items()},
    }


# ---- GRPO rewards: same parsing and scoring as evaluation ----

def format_reward(completions: list[str], **kwargs) -> list[float]:
    """1 if the reply is valid JSON with exactly the expected keys, else 0."""
    return [1.0 if follows_schema(parse_output(c)) else 0.0 for c in completions]


def f1_reward(completions: list[str], target: list[str], **kwargs) -> list[float]:
    """Per-sentence entity F1 against the gold JSON."""
    return [
        f1(*prf(entity_set(parse_output(c)), entity_set(json.loads(t))))
        for c, t in zip(completions, target)
    ]
