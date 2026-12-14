from orszem.describe import repair_json
from orszem.cloud import parse_result


def test_csonka_valasz_megmentese():
    s = '{ "kategoria": "gyanus", "prioritas": 3, "ertesites": true, "cim": "Ismeretlen a kapu'
    r = parse_result(s)
    assert r["cat"] == "gyanus" and r["priority"] == 3 and r["notify"]
    assert "félbeszakadt" in r["text"]


def test_ep_valasz_valtozatlan():
    assert repair_json('```json\n{"a": 1, "b": "x, y"}\n```') == {"a": 1, "b": "x, y"}
    assert repair_json("semmi json") is None
