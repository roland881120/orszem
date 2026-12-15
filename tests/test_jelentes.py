import datetime as dt

from orszem.digest import last_boundary, shift_label, build_shift_report


def test_last_boundary_three_shifts():
    T = ["06:00", "14:00", "22:00"]
    a, b = last_boundary(dt.datetime(2026, 12, 15, 14, 5), T)
    assert (a.hour, b.hour, b.day) == (6, 14, 15) and shift_label(a) == "Délelőtti"
    a, b = last_boundary(dt.datetime(2026, 12, 15, 22, 1), T)
    assert (a.hour, b.hour) == (14, 22) and shift_label(a) == "Délutáni"
    a, b = last_boundary(dt.datetime(2026, 12, 16, 6, 10), T)
    assert (a.day, a.hour, b.day, b.hour) == (15, 22, 16, 6) and shift_label(a) == "Éjszakai"
    a, b = last_boundary(dt.datetime(2026, 12, 16, 3, 0), T)
    assert (a.hour, b.hour) == (14, 22)


def test_shift_report_with_gemini_summary():
    now = dt.datetime(2026, 12, 15, 14, 0)

    class Store:
        def search(self, *a, **k):
            return [{"kinds": ["unknown_person"], "priority": 2, "start_ts": (now - dt.timedelta(hours=2)).timestamp(),
                     "camera": "Udvar", "title": "Idegen a kertben", "description": "Valaki bejött.", "persons": [],
                     "plates": []},
                    {"kinds": ["motion"], "priority": 0, "start_ts": (now - dt.timedelta(hours=3)).timestamp(),
                     "camera": "Utcafront", "title": "Járókelő", "description": "", "persons": ["Roland"], "plates": []}]

    class D:
        cfg = {"provider": "gemini"}

        def available(self):
            return True

        def _gemini(self, facts, imgs, system):
            assert "Roland" not in facts and "{T1}" in facts
            return '{"jelentes": "Egy idegen bejött a kertbe; {T1} is járt kint."}', 0.001
    subj, text = build_shift_report(Store(), D(), now - dt.timedelta(hours=8), now, "három felnőtt, westie")
    assert subj.startswith("Délelőtti jelentés") and "Roland is járt kint" in text and "Idegen a kertben" in text
    assert "CSALÁD" in text and "Roland: Járókelő" in text
