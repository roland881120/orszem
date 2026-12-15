import tempfile
import time

from orszem.store import Store


def _ev(i, prio, kinds, persons=()):
    t = time.time() - 100 + i
    return {"id": f"e{i}", "camera": "Utcafront", "start_ts": t, "end_ts": t + 5, "title": f"E{i}", "description": "",
            "priority": prio, "kinds": list(kinds), "labels": [], "persons": list(persons), "plates": [], "flags": [],
            "llm": False, "suspicious": False, "notified": False, "folder": "", "images": [], "clip": None}


def test_noise_hidden_by_default():
    st = Store(tempfile.mkdtemp() + "/e.db")
    st.save_event(_ev(1, 0, ["motion"]), [])
    st.save_event(_ev(2, 0, ["vehicle_departure"]), [])
    st.save_event(_ev(3, 0, ["motion"], ["Roland"]), [])
    st.save_event(_ev(4, 2, ["motion"]), [])
    ids = {e["id"] for e in st.search(hide_noise=True)}
    assert ids == {"e2", "e3", "e4"}
    assert len(st.search()) == 4
    assert st.count_noise() == 1
