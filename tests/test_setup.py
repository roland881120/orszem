"""Beállító mód: varázsló mentése, titkok fájl, kamera-URL felépítése, újraindítási jel."""
import json
import os
import stat
import sys
import tempfile
import threading
import time
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))

from orszem.__main__ import ensure_config  # noqa: E402
from orszem.config import load_config, secrets_path, setup_needed  # noqa: E402
from orszem.setup import run_setup_server  # noqa: E402

PORT = 8193


def _post(path, body, origin=True):
    h = {"Content-Type": "application/json"}
    if origin:
        h["Origin"] = f"http://127.0.0.1:{PORT}"
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(), headers=h)
    try:
        with urllib.request.urlopen(r, timeout=30) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def test_wizard_end_to_end():
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "config.yml")
    ensure_config(path)                       # a képbe épített alapkonfiguráció (itt: a repóból)
    with open(path, "w") as fh:
        fh.write(open(os.path.join(os.path.dirname(__file__), "..", "config", "config.yml")).read()
                 .replace("port: 8080", f"port: {PORT}"))
    cfg = load_config(path)
    assert setup_needed(cfg), "üres rendszer: beállító mód kell"
    rc = {}
    th = threading.Thread(target=lambda: rc.setdefault("code", run_setup_server(cfg, path)), daemon=True)
    th.start()
    time.sleep(0.8)
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health") as r:
        assert json.loads(r.read())["setup"] is True
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/") as r:
        assert b"be\xc3\xa1ll\xc3\xadt\xc3\xa1s" in r.read()          # átirányít a varázslóra
    assert _post("/setup/api/save", {}, origin=False)[0] == 403
    code, j = _post("/setup/api/test-camera", {"ip": "127.0.0.1", "username": "u", "password": "p"})
    assert j["ok"] is False and j["error"]
    code, j = _post("/setup/api/save", {"web": {"username": "admin", "password": "rovid"},
                                         "cameras": [{"ip": "192.168.1.50", "username": "u", "password": "p"}]})
    assert code == 400 and "8 karakter" in j["error"]
    body = {"web": {"username": "admin", "password": "nagyontitkos", "public_url": "http://192.168.1.10:8080"},
            "cameras": [{"name": "Bejárat", "ip": "192.168.1.50", "username": "kam", "password": "p@ss:w/rd", "use_main_stream": True},
                        {"name": "Udvar", "ip": "192.168.1.51", "username": "kam", "password": "x", "use_main_stream": False}],
            "smtp": {"username": "en@gmail.com", "password": "abcd efgh ijkl mnop", "to": ""},
            "cloudflare": {"skip": True}}
    code, j = _post("/setup/api/save", body)
    assert code == 200 and j["ok"], j
    th.join(10)
    assert rc.get("code") == 3, "mentés után újraindítási kóddal lép ki"
    assert stat.S_IMODE(os.stat(secrets_path(path)).st_mode) == 0o600
    cfg2 = load_config(path)
    assert not setup_needed(cfg2)
    c1, c2 = cfg2["cameras"]
    assert c1["name"] == "Bejárat" and c1["sub_stream"] == "rtsp://kam:p%40ss%3Aw%2Frd@192.168.1.50:554/stream2"
    assert c2["use_main_stream"] is False and c2["id"] == "kamera2"
    assert cfg2["email"]["password"] == "abcdefghijklmnop" and cfg2["email"]["to_addrs"] == ["en@gmail.com"]
    assert cfg2["llm"]["provider"] == "none" and cfg2["web"]["public_url"] == "http://192.168.1.10:8080"
    # jelszó nincs a beallitasok.yml-ben
    ov = open(os.path.join(tmp, "beallitasok.yml")).read()
    assert "p@ss" not in ov and "abcd" not in ov and "nagyontitkos" not in ov
