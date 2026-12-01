import json

from text2json.schema import (
    KEYS, detokenize, entity_set, f1_reward, follows_schema, format_reward, parse_output, score, tokens_to_record,
)


def test_detokenize_punctuation():
    assert detokenize(["Hello", ",", "John", "'s", "dog", "(", "Rex", ")", "."]) == "Hello, John's dog (Rex)."


def test_io_tags_become_spans():
    tokens = ["Elin", "Hilderbrand", "is", "an", "American", "writer", "at", "Penguin", "Books", "."]
    tags = [7, 7, 0, 0, 4, 0, 0, 5, 5, 0]
    rec = tokens_to_record(tokens, tags)
    assert list(rec) == KEYS
    assert rec["person"] == ["Elin Hilderbrand"]
    assert rec["location"] == ["American"]
    assert rec["organization"] == ["Penguin Books"]
    assert rec["art"] == []


def test_entity_at_end_of_sentence_and_duplicates():
    rec = tokens_to_record(["Paris", "and", "Paris"], [4, 0, 4])
    assert rec["location"] == ["Paris"]


def test_parse_output_handles_fences_and_chatter():
    assert parse_output('Sure!\n```json\n{"person": ["A"]}\n``` hope that helps') == {"person": ["A"]}
    assert parse_output("no json here") is None
    assert parse_output('{"person": [') is None
    assert parse_output("[1, 2]") is None


def test_schema_check():
    good = {k: [] for k in KEYS}
    assert follows_schema(good)
    assert not follows_schema({**good, "extra": []})
    assert not follows_schema({**good, "person": "Bob"})
    assert not follows_schema(None)


def test_entity_matching_is_case_and_space_insensitive():
    assert entity_set({"person": ["  Barack  Obama "], "nonsense": ["x"]}) == {("person", "barack obama")}


def test_rewards():
    gold = json.dumps({**{k: [] for k in KEYS}, "person": ["Ann"], "location": ["Rome"]})
    perfect = json.dumps({**{k: [] for k in KEYS}, "person": ["Ann"], "location": ["Rome"]})
    half = json.dumps({**{k: [] for k in KEYS}, "person": ["Ann"]})
    broken = '{"person": ["Ann"'
    assert format_reward([perfect, broken]) == [1.0, 0.0]
    r = f1_reward([perfect, half, broken], target=[gold] * 3)
    assert r[0] == 1.0 and abs(r[1] - 2 / 3) < 1e-9 and r[2] == 0.0


def test_empty_prediction_for_empty_gold_is_perfect():
    empty = json.dumps({k: [] for k in KEYS})
    assert f1_reward([empty], target=[empty]) == [1.0]


def test_score_summary():
    gold = json.dumps({**{k: [] for k in KEYS}, "person": ["Ann"]})
    m = score([gold, "garbage"], [gold, gold])
    assert m["valid_json_rate"] == 0.5 and m["schema_ok_rate"] == 0.5 and m["exact_match_rate"] == 0.5
    assert m["precision"] == 1.0 and m["recall"] == 0.5
