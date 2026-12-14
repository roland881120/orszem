"""Visszajátszó teszt valódi felismerő modellel (ha elérhető).

Futtatás: ORSZEM_MODELS=/modellek ORSZEM_VTEST=/utvonal/vtest.avi pytest tests/test_replay.py
(vtest.avi: OpenCV mintavideó gyalogosokkal; a modelleket a scripts/bake_models.py tölti le.)
"""
import json
import os
import sys
import tempfile

import pytest

MODELS = os.environ.get("ORSZEM_MODELS", "")
VTEST = os.environ.get("ORSZEM_VTEST", "")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))


@pytest.mark.skipif(not (MODELS and os.path.exists(VTEST)), reason="nincs modell / mintavideó")
def test_busy_pedestrian_scene():
    import visszajatszas as R
    out = tempfile.mkdtemp()
    rep = R.main(["--models", MODELS, "--out", out, "--kamera", f"Kert={VTEST}", "--kezdes", "2026-12-14 14:00"])
    assert len(rep["emails"]) == 1, rep["emails"]                 # egy forgalmas jelenet = egy levél
    ev = rep["events"][0]
    assert ev["title"] == "Ismeretlen személy a területen"
    assert len(ev["description"]) < 600                             # összesítő, nem végtelen felsorolás
    assert "távozott" not in ev["description"]                      # az álló autó nem „indult el”
    assert not any(k in ev["kinds"] for k in ("fight", "fall", "weapon"))
