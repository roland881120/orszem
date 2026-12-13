"""Könnyű, függőség nélküli webes eseménynapló (iPhone Safariban is jól olvasható)."""
from __future__ import annotations

import base64
import datetime as dt
import html
import json
import logging
import mimetypes
import os
import re
import shutil
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, urlparse

log = logging.getLogger("orszem.web")

KIND_HU = {"known_person": "ismert személy", "unknown_person": "ismeretlen személy",
           "vehicle_arrival": "jármű érkezés", "vehicle_departure": "jármű távozás",
           "vehicle_passing": "elhaladó jármű", "package": "csomag", "loitering": "ácsorgás",
           "restricted_zone": "tiltott zóna", "animal": "állat", "passing": "elhaladó személy",
           "repeat_pass": "visszatérő jármű", "fire": "TŰZ", "smoke": "FÜST", "fall": "elesés",
           "fight": "dulakodás", "weapon": "fegyver", "smoke_alarm": "füstjelző hang", "glass_break": "üvegtörés",
           "scream": "sikoltás/kiabálás", "gunshot": "lövésszerű hang", "car_alarm": "autóriasztó",
           "dog_bark": "kutyaugatás"}
FB_BUTTONS = [("ok", "👍 Hasznos"), ("false", "Téves riasztás"), ("boring", "Felesleges"), ("wrong_id", "Rossz név/rendszám")]
FB_HU = {"ok": "hasznos", "false": "téves riasztás", "boring": "felesleges", "wrong_id": "rossz azonosítás"}
PRIO = {0: ("napló", "#888"), 1: ("alacsony", "#4a7"), 2: ("közepes", "#d90"), 3: ("magas", "#d33")}

CSS = """body{font-family:-apple-system,Segoe UI,Arial,sans-serif;margin:0;background:#f4f4f6;color:#222}
header{background:#1d2733;color:#fff;padding:10px 14px}header a{color:#fff;text-decoration:none;font-weight:600}
main{max-width:900px;margin:auto;padding:10px}form.s{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0}
input,select,button{font-size:15px;padding:7px;border:1px solid #bbb;border-radius:6px}
.ev{display:flex;gap:10px;background:#fff;border-radius:8px;padding:8px;margin:8px 0;text-decoration:none;color:inherit;border-left:5px solid #888}
.ev img{width:132px;height:74px;object-fit:cover;border-radius:5px;flex:none}.meta{color:#666;font-size:13px}
.tag{display:inline-block;background:#e8ecf2;border-radius:10px;padding:1px 8px;font-size:12px;margin:2px 2px 0 0}
.big img{width:100%;border-radius:8px;margin:6px 0}.card{background:#fff;border-radius:8px;padding:10px;margin:8px 0}
video{width:100%;border-radius:8px}.faces img{width:96px;border-radius:6px}
.fb{display:flex;gap:6px;flex-wrap:wrap}.fb button{background:#fff}.fb button.on{background:#1d2733;color:#fff}
.interp{font-size:13px;color:#456;margin:2px 0 8px}"""


def _page(title: str, body: str) -> bytes:
    return (f"<!doctype html><html lang='hu'><head><meta charset='utf-8'>"
            f"<meta name='viewport' content='width=device-width,initial-scale=1'><title>{html.escape(title)}</title>"
            f"<style>{CSS}</style></head><body><header><a href='/'>Őrszem · eseménynapló</a>"
            f" &nbsp; <a href='/status' style='font-weight:400'>állapot</a> &nbsp; <a href='/admin' style='font-weight:400'>admin</a></header><main>{body}</main></body></html>").encode()


class WebServer:
    def __init__(self, cfg: dict, store, status_fn, app=None):
        self.cfg = cfg
        self.store = store
        self.status_fn = status_fn
        self.app = app
        self.reload_faces_fn = app.reload_faces if app else None
        from .admin import Admin
        self.admin = Admin(cfg, app, store) if app else None
        self.events_root = os.path.realpath(os.path.join(cfg["data_dir"], "events"))
        self.known_dir = cfg["faces"]["known_dir"]
        user, pw = cfg["web"]["username"], cfg["web"]["password"]
        self.auth = base64.b64encode(f"{user}:{pw}".encode()).decode() if user and pw else None

    def start(self):
        srv = ThreadingHTTPServer(("0.0.0.0", int(self.cfg["web"]["port"])), self._handler())
        threading.Thread(target=srv.serve_forever, name="web", daemon=True).start()
        log.info("Webes napló: http://<NAS-IP>:%s", self.cfg["web"]["port"])

    def _handler(self):
        app = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _authed(self) -> bool:
                if self.path == "/health" or not app.auth:
                    return True
                if self.headers.get("Authorization") == f"Basic {app.auth}":
                    return True
                self.send_response(401)
                self.send_header("WWW-Authenticate", 'Basic realm="Orszem"')
                self.end_headers()
                return False

            def _send(self, code: int, body: bytes, ctype="text/html; charset=utf-8"):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if not self._authed():
                    return
                u = urlparse(self.path)
                qs = {k: v[0] for k, v in parse_qs(u.query).items()}
                try:
                    if u.path == "/":
                        self._send(200, app.index(qs))
                    elif u.path.startswith("/event/"):
                        ev = app.store.get(u.path.split("/")[-1])
                        self._send(200 if ev else 404, app.event_page(ev) if ev else _page("Nincs", "Nincs ilyen esemény."))
                    elif u.path.startswith("/media/"):
                        app.media(self, u.path[len("/media/"):])
                    elif u.path == "/health":
                        st = app.status_fn()
                        self._send(200 if st.get("healthy") else 503, json.dumps(st).encode(), "application/json")
                    elif u.path == "/zonak":
                        self.send_response(302)
                        self.send_header("Location", "/admin#zonak")
                        self.end_headers()
                    elif u.path == "/admin" or u.path.startswith("/admin/"):
                        if app.admin:
                            app.admin.handle(self, "GET", u.path, qs, None)
                        else:
                            self._send(404, b"")
                    elif u.path == "/status":
                        self._send(200, app.status_page())
                    else:
                        self._send(404, _page("Nincs", "Nem található."))
                except Exception as exc:
                    log.exception("web hiba")
                    self._send(500, _page("Hiba", html.escape(str(exc))))

            def _same_origin(self) -> bool:
                """CSRF-védelem: POST csak a saját oldalról jöhet."""
                host = self.headers.get("Host", "")
                src = self.headers.get("Origin") or self.headers.get("Referer") or ""
                return bool(host) and urlparse(src).netloc == host

            def do_POST(self):
                if not self._authed():
                    return
                if not self._same_origin():
                    self._send(403, b"Tiltott (idegen eredet)")
                    return
                n = int(self.headers.get("Content-Length") or 0)
                if n > 12_000_000:
                    self._send(413, b"Tul nagy")
                    return
                raw = self.rfile.read(n)
                if self.path.startswith("/admin/"):
                    if app.admin:
                        app.admin.handle(self, "POST", self.path, {}, raw)
                    else:
                        self._send(404, b"")
                    return
                data = {k: v[0] for k, v in parse_qs(raw.decode()).items()}
                if self.path == "/feedback":
                    eid = data.get("event_id", "")
                    try:
                        msg = app.app.feedback(eid, data.get("verdict", "")) if app.app else "Nem elérhető."
                    except (ValueError, KeyError) as exc:
                        msg = f"Hiba: {exc}"
                    self._send(200, _page("Visszajelzés", f"<div class='card'>{html.escape(msg)}</div>"
                                                          f"<p><a href='/event/{quote(eid)}'>vissza az eseményhez</a> · <a href='/'>napló</a></p>"))
                    return
                if self.path == "/enroll":
                    msg = app.enroll(data)
                    self._send(200, _page("Arc felvétele", f"<div class='card'>{html.escape(msg)}</div>"
                                                           f"<p><a href='/event/{quote(data.get('event_id', ''))}'>vissza</a></p>"))
                else:
                    self._send(404, b"")
        return H

    # ------------------------------------------------------------------ oldalak
    def _media_url(self, path: str) -> str:
        rel = os.path.relpath(os.path.realpath(path), self.events_root)
        return "/media/" + quote(rel)

    def known_names(self) -> list[str]:
        try:
            return sorted(d for d in os.listdir(self.known_dir) if os.path.isdir(os.path.join(self.known_dir, d)))
        except OSError:
            return []

    def nl_query(self, q: str) -> tuple[dict, str]:
        """Természetes nyelvű kérdés → szűrők + kiírható értelmezés."""
        from .nlsearch import llm_refine, parse, stem_term
        cams = [c["name"] for c in self.cfg["cameras"]]
        names = self.known_names()
        p = parse(q, cams, names)
        if p["rest"] and self.cfg["search"].get("use_llm") and self.app is not None:
            p = llm_refine(self.app.describer, q, p, names)
        p["fts"] = p["terms"] + [stem_term(w) for w in p["rest"]]
        txt = " · ".join(dict.fromkeys(p["labels"]))
        if p["kinds"]:
            txt += " → " + ", ".join(KIND_HU.get(k, k) for k in p["kinds"])
        if p["hours"]:
            txt += f" · {p['hours'][0]}–{p['hours'][1]} óra között"
        return p, txt

    def index(self, qs: dict) -> bytes:
        day = qs.get("nap", "")
        since = until = None
        if re.match(r"^\d{4}-\d{2}-\d{2}$", day):
            d0 = dt.datetime.strptime(day, "%Y-%m-%d")
            since, until = d0.timestamp(), (d0 + dt.timedelta(days=1)).timestamp()
        prio = int(qs.get("prio", "0") or 0)
        kind = qs.get("tipus", "")
        cam = qs.get("kamera", "")
        q = qs.get("q", "").strip()
        interp, kinds, hours, fts = "", None, None, q
        if q and qs.get("pontos") != "1":
            p, interp = self.nl_query(q)
            if p["labels"] or p["rest"]:
                since = since or p["since"]
                until = until or p["until"]
                prio = max(prio, p["min_priority"])
                cam = cam or p["camera"]
                kinds, hours = p["kinds"] or None, p["hours"]
                fts = " ".join(p["fts"])
        events = self.store.search(fts, since, until, prio, kind, limit=150, camera=cam, kinds=kinds, hours=hours)
        if not events and q and fts and fts != q and (kinds or since or hours or cam):
            events = self.store.search(" ".join(p.get("terms", [])), since, until, prio, kind, limit=150,
                                       camera=cam, kinds=kinds, hours=hours)
            if events:
                interp += " (a szabad szavak nélkül)"
        cams = [c["name"] for c in self.cfg["cameras"]]
        copts = ("<select name='kamera'><option value=''>minden kamera</option>" + "".join(
            f"<option {'selected' if c == cam else ''}>{html.escape(c)}</option>" for c in cams) + "</select>") if len(cams) > 1 else ""
        opts = "".join(f"<option value='{k}' {'selected' if k == kind else ''}>{v}</option>" for k, v in KIND_HU.items())
        popts = "".join(f"<option value='{k}' {'selected' if k == prio else ''}>{v[0]}+</option>" for k, v in PRIO.items())
        form = (f"<form class='s'><input name='q' placeholder='Kérdezz: pl. tegnapi csomagok, fehér autó múlt héten' value='{html.escape(qs.get('q', ''))}' style='flex:1;min-width:180px'>"
                f"<input type='date' name='nap' value='{html.escape(day)}'><select name='tipus'><option value=''>minden típus</option>{opts}</select>"
                f"{copts}<select name='prio'>{popts}</select><button>Keres</button></form>")
        items = []
        for e in events:
            img = self._media_url(e["images"][0]) if e.get("images") else ""
            p, col = PRIO.get(e["priority"], ("?", "#888"))
            tags = "".join(f"<span class='tag'>{KIND_HU.get(k, k)}</span>" for k in e["kinds"])
            start = dt.datetime.fromtimestamp(e["start_ts"])
            items.append(f"<a class='ev' href='/event/{e['id']}' style='border-left-color:{col}'>"
                         f"{f'<img src={chr(39)}{img}{chr(39)} loading=lazy>' if img else ''}<div><b>{html.escape(e['title'])}</b>"
                         f"<div class='meta'>{start:%Y.%m.%d. %H:%M} · {html.escape(e['camera'] or '')} · {p}{' · ✉' if e['notified'] else ''}</div>{tags}</div></a>")
        if interp:
            form += (f"<div class='interp'>Értelmezés: {html.escape(interp)} · "
                     f"<a href='/?q={quote(q)}&pontos=1'>pontos szöveges keresés</a></div>")
        return _page("Eseménynapló", form + ("".join(items) or "<p>Nincs találat.</p>"))

    def event_page(self, e: dict) -> bytes:
        start = dt.datetime.fromtimestamp(e["start_ts"])
        end = dt.datetime.fromtimestamp(e["end_ts"] or e["start_ts"])
        p, col = PRIO.get(e["priority"], ("?", "#888"))
        imgs = "".join(f"<img src='{self._media_url(i)}' loading=lazy>" for i in e.get("images") or [])
        sd = sorted(f for f in os.listdir(e["folder"]) if f.endswith("_sd.jpg")) if os.path.isdir(e["folder"]) else []
        sd_html = "".join(f"<img src='{self._media_url(os.path.join(e['folder'], f))}' loading=lazy>" for f in sd)
        clip = ""
        if e.get("clip") and os.path.exists(e["clip"]):
            clip = f"<div class='card'><video controls preload='none' src='{self._media_url(e['clip'])}'></video></div>"
        faces = sorted(f for f in os.listdir(e["folder"]) if f.startswith("arc_")) if os.path.isdir(e["folder"]) else []
        face_html = ""
        if faces:
            rows = "".join(
                f"<form method='post' action='/enroll' style='display:flex;gap:6px;align-items:center;margin:4px 0'>"
                f"<img src='{self._media_url(os.path.join(e['folder'], f))}'><input type='hidden' name='event_id' value='{e['id']}'>"
                f"<input type='hidden' name='file' value='{html.escape(f)}'><input name='name' placeholder='Név (ismertként felvétel)'>"
                f"<button>Felvesz</button></form>" for f in faces)
            face_html = f"<div class='card faces'><b>Arcok</b>{rows}<div class='meta'>Csak a háztartás tagjait vagy hozzájáruló személyeket vegyél fel.</div></div>"
        tags = "".join(f"<span class='tag'>{KIND_HU.get(k, k)}</span>" for k in e["kinds"])
        plates = f"<p><b>Rendszám:</b> {html.escape(', '.join(e['plates']))}</p>" if e.get("plates") else ""
        persons = f"<p><b>Felismert személy:</b> {html.escape(', '.join(e['persons']))}</p>" if e.get("persons") else ""
        links = ""
        for lid in e.get("linked") or []:
            le = self.store.get(lid)
            if le:
                links += (f"<p>🔗 Kapcsolt esemény: <a href='/event/{quote(lid)}'>{html.escape(le['camera'] or '')} · "
                          f"{dt.datetime.fromtimestamp(le['start_ts']):%H:%M} · {html.escape(le['title'])}</a></p>")
        cur = self.store.feedback_for(e["id"])
        fb = "".join(f"<form method='post' action='/feedback' style='display:inline'><input type='hidden' name='event_id' value='{html.escape(e['id'])}'>"
                     f"<input type='hidden' name='verdict' value='{k}'><button class='{'on' if cur == k else ''}'>{v}</button></form>"
                     for k, v in FB_BUTTONS)
        fb_html = (f"<div class='card'><b>Visszajelzés</b> <span class='meta'>{('jelenleg: ' + FB_HU[cur]) if cur else 'a rendszer ebből tanul'}</span>"
                   f"<div class='fb' style='margin-top:6px'>{fb}</div><div class='meta' style='margin-top:4px'>Téves: nem volt ott semmi (árnyék, bokor, fény). "
                   f"Felesleges: valós, de nem érdekel (pl. postás). A tanult szabályok az admin → Rendszer lapon törölhetők.</div></div>")
        body = (f"<div class='card' style='border-left:5px solid {col}'><h2 style='margin:4px 0'>{html.escape(e['title'])}</h2>"
                f"<div class='meta'>{html.escape(e['camera'] or '')} · {start:%Y.%m.%d. %H:%M:%S} – {end:%H:%M:%S} · prioritás: {p} · "
                f"{'felhős szövegezés' if e.get('llm') else 'helyi szövegezés'}</div>{tags}"
                f"<p style='font-size:16px;line-height:1.45'>{html.escape(e['description'])}</p>{persons}{plates}{links}</div>"
                f"{clip}<div class='big'>{imgs}</div>{fb_html}{face_html}<details class='card'><summary>Elemzőképek (jelölésekkel)</summary>"
                f"<div class='big'>{sd_html}</div></details>")
        return _page(e["title"], body)

    def status_page(self) -> bytes:
        st = self.status_fn()
        rows = "".join(f"<tr><td>{html.escape(str(k))}</td><td>{html.escape(str(v))}</td></tr>" for k, v in st.items())
        return _page("Állapot", f"<div class='card'><table>{rows}</table></div>")

    def media(self, handler, rel: str):
        from urllib.parse import unquote
        path = os.path.realpath(os.path.join(self.events_root, unquote(rel)))
        if not path.startswith(self.events_root + os.sep) or not os.path.isfile(path):
            handler._send(404, b"")
            return
        ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"
        size = os.path.getsize(path)
        rng = handler.headers.get("Range")
        with open(path, "rb") as fh:
            if rng and rng.startswith("bytes="):     # Safari videólejátszáshoz kell
                a, _, b = rng[6:].partition("-")
                start = int(a or 0)
                end = min(int(b) if b else size - 1, size - 1)
                fh.seek(start)
                data = fh.read(end - start + 1)
                handler.send_response(206)
                handler.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            else:
                data = fh.read()
                handler.send_response(200)
            handler.send_header("Content-Type", ctype)
            handler.send_header("Accept-Ranges", "bytes")
            handler.send_header("Content-Length", str(len(data)))
            handler.send_header("Cache-Control", "max-age=86400")
            handler.end_headers()
            handler.wfile.write(data)

    def enroll(self, data: dict) -> str:
        ev = self.store.get(data.get("event_id", ""))
        name = re.sub(r"[^\w áéíóöőúüűÁÉÍÓÖŐÚÜŰ.-]", "", data.get("name", "")).strip()
        f = os.path.basename(data.get("file", ""))
        if not ev or not name or not f.startswith("arc_"):
            return "Hiányzó vagy hibás adat."
        src = os.path.join(ev["folder"], f)
        if not os.path.isfile(src):
            return "A kép nem található."
        dst_dir = os.path.join(self.known_dir, name)
        os.makedirs(dst_dir, exist_ok=True)
        shutil.copy(src, os.path.join(dst_dir, f"{ev['id']}_{f}"))
        if self.reload_faces_fn:
            threading.Thread(target=self.reload_faces_fn, daemon=True).start()
        return f"Felvéve: {name}. Az arcadatbázis újratöltődik."
