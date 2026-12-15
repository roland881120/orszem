"""Eseménynapló SQLite-ban, teljes szöveges kereséssel (FTS5) és megőrzési idővel."""
from __future__ import annotations

import json
import logging
import os
import shutil
import sqlite3
import threading
import time

log = logging.getLogger("orszem.store")

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
  id TEXT PRIMARY KEY, camera TEXT, start_ts REAL, end_ts REAL, title TEXT, description TEXT,
  priority INTEGER, kinds TEXT, labels TEXT, persons TEXT, plates TEXT, flags TEXT,
  llm TEXT, suspicious INTEGER, notified INTEGER DEFAULT 0, folder TEXT, images TEXT,
  clip TEXT, interim INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS ix_events_start ON events(start_ts);
CREATE INDEX IF NOT EXISTS ix_events_cam ON events(camera, start_ts);
CREATE TABLE IF NOT EXISTS sightings (
  id INTEGER PRIMARY KEY AUTOINCREMENT, event_id TEXT, ts REAL, kind TEXT, value TEXT,
  known_name TEXT, behavior TEXT, extra TEXT
);
CREATE INDEX IF NOT EXISTS ix_sight_val ON sightings(value);
CREATE INDEX IF NOT EXISTS ix_sight_ts ON sightings(ts);
CREATE VIRTUAL TABLE IF NOT EXISTS events_fts USING fts5(
  id UNINDEXED, title, description, persons, plates, kinds, tokenize='unicode61 remove_diacritics 2'
);
CREATE TABLE IF NOT EXISTS system_log (ts REAL, level TEXT, message TEXT);
CREATE TABLE IF NOT EXISTS routine (
  ts REAL, cam TEXT, cat TEXT, who TEXT, tag TEXT, night INTEGER, prio INTEGER, notified INTEGER, adj INTEGER,
  look TEXT
);
CREATE INDEX IF NOT EXISTS ix_routine_ts ON routine(ts);
CREATE TABLE IF NOT EXISTS feedback (
  id INTEGER PRIMARY KEY AUTOINCREMENT, event_id TEXT, ts REAL, verdict TEXT, data TEXT
);
CREATE INDEX IF NOT EXISTS ix_fb_event ON feedback(event_id);
"""
# később hozzáadott oszlopok (meglévő adatbázis frissítése)
MIGRATIONS = {"events": [("linked", "TEXT"), ("meta", "TEXT"), ("camera_id", "TEXT")],
              "routine": [("look", "TEXT")]}



# „zaj”: 0-s prioritású, csak sima mozgás, ismerős/rendszám nélkül (utcai forgalom, árnyék, objektum nélküli mozgás)
NOISE_SQL = ("NOT (e.priority = 0 AND COALESCE(e.kinds, '[]') IN ('[]', '[\"motion\"]') "
             "AND COALESCE(e.persons, '[]') IN ('[]', '') AND COALESCE(e.plates, '[]') IN ('[]', ''))")

class Store:
    def __init__(self, data_dir: str):
        self.path = os.path.join(data_dir, "orszem.db")
        os.makedirs(data_dir, exist_ok=True)
        self._lock = threading.Lock()
        self.db = sqlite3.connect(self.path, check_same_thread=False, timeout=30)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(SCHEMA)
        for table, cols in MIGRATIONS.items():
            have = {r[1] for r in self.db.execute(f"PRAGMA table_info({table})")}
            for name, typ in cols:
                if name not in have:
                    self.db.execute(f"ALTER TABLE {table} ADD COLUMN {name} {typ}")
        self.db.commit()

    def save_event(self, ev: dict, sightings: list[dict]):
        cols = ["id", "camera", "start_ts", "end_ts", "title", "description", "priority", "kinds",
                "labels", "persons", "plates", "flags", "llm", "suspicious", "notified", "folder",
                "images", "clip", "interim", "linked", "meta", "camera_id"]
        row = [json.dumps(ev[c], ensure_ascii=False) if isinstance(ev.get(c), (list, dict)) else ev.get(c)
               for c in cols]
        with self._lock:
            self.db.execute(f"INSERT OR REPLACE INTO events ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})", row)
            self.db.execute("DELETE FROM events_fts WHERE id=?", (ev["id"],))
            self.db.execute("INSERT INTO events_fts (id,title,description,persons,plates,kinds) VALUES (?,?,?,?,?,?)",
                            (ev["id"], ev["title"], ev["description"], " ".join(ev.get("persons") or []),
                             " ".join(ev.get("plates") or []), " ".join(ev.get("kinds") or [])))
            self.db.execute("DELETE FROM sightings WHERE event_id=?", (ev["id"],))
            for s in sightings:
                self.db.execute("INSERT INTO sightings (event_id,ts,kind,value,known_name,behavior,extra) VALUES (?,?,?,?,?,?,?)",
                                (ev["id"], s["ts"], s["kind"], s["value"], s.get("known_name"),
                                 s.get("behavior"), json.dumps(s.get("extra") or {}, ensure_ascii=False)))
            self.db.commit()

    def mark_notified(self, event_id: str):
        with self._lock:
            self.db.execute("UPDATE events SET notified=1 WHERE id=?", (event_id,))
            self.db.commit()

    def add_link(self, a: str, b: str):
        """Kétirányú kapcsolat két esemény között."""
        with self._lock:
            for x, y in ((a, b), (b, a)):
                r = self.db.execute("SELECT linked FROM events WHERE id=?", (x,)).fetchone()
                if r is None:
                    continue
                cur = json.loads(r["linked"]) if r["linked"] else []
                if y not in cur:
                    cur.append(y)
                    self.db.execute("UPDATE events SET linked=? WHERE id=?", (json.dumps(cur), x))
            self.db.commit()

    # ---------------------------------------------------------------- szokások
    def add_routine(self, ts, cam, cat, who, tag, night, prio, notified, adj, look=""):
        with self._lock:
            self.db.execute("INSERT INTO routine (ts,cam,cat,who,tag,night,prio,notified,adj,look) "
                            "VALUES (?,?,?,?,?,?,?,?,?,?)", (ts, cam, cat, who, tag, night, prio, notified, adj, look))
            self.db.execute("DELETE FROM routine WHERE ts < ?", (time.time() - 120 * 86400,))
            self.db.commit()

    def routine_since(self, since: float) -> list[dict]:
        with self._lock:
            rows = self.db.execute("SELECT * FROM routine WHERE ts>=? ORDER BY ts", (since,)).fetchall()
        return [dict(r) for r in rows]

    def routine_first(self) -> float | None:
        with self._lock:
            r = self.db.execute("SELECT MIN(ts) FROM routine").fetchone()
        return r[0] if r and r[0] is not None else None

    def clear_routine(self):
        with self._lock:
            self.db.execute("DELETE FROM routine")
            self.db.commit()

    # ---------------------------------------------------------------- visszajelzés
    def add_feedback(self, event_id: str, verdict: str, data: dict) -> None:
        with self._lock:
            self.db.execute("DELETE FROM feedback WHERE event_id=?", (event_id,))
            self.db.execute("INSERT INTO feedback (event_id, ts, verdict, data) VALUES (?,?,?,?)",
                            (event_id, time.time(), verdict, json.dumps(data, ensure_ascii=False)))
            self.db.commit()

    def feedback_all(self, since: float = 0) -> list[dict]:
        with self._lock:
            rows = self.db.execute("SELECT * FROM feedback WHERE ts>=? ORDER BY ts", (since,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["data"] = json.loads(d["data"] or "{}")
            except json.JSONDecodeError:
                d["data"] = {}
            out.append(d)
        return out

    def feedback_for(self, event_id: str) -> str | None:
        with self._lock:
            r = self.db.execute("SELECT verdict FROM feedback WHERE event_id=?", (event_id,)).fetchone()
        return r["verdict"] if r else None

    def clear_feedback(self):
        with self._lock:
            self.db.execute("DELETE FROM feedback")
            self.db.commit()

    def search(self, q: str = "", since: float | None = None, until: float | None = None,
               min_priority: int = 0, kind: str = "", limit: int = 100, offset: int = 0,
               camera: str = "", kinds: list | None = None, hours: tuple | None = None,
               hide_noise: bool = False) -> list[dict]:
        sql = "SELECT e.* FROM events e"
        args: list = []
        where = ["e.priority >= ?"]
        args.append(min_priority)
        if q.strip():
            sql += " JOIN events_fts f ON f.id = e.id"
            terms = " ".join(f'"{t}"*' for t in q.replace('"', " ").split())
            where.append("events_fts MATCH ?")
            args.append(terms)
        if since:
            where.append("e.start_ts >= ?")
            args.append(since)
        if until:
            where.append("e.start_ts < ?")
            args.append(until)
        if camera:
            where.append("e.camera = ?")
            args.append(camera)
        if kind:
            where.append("e.kinds LIKE ?")
            args.append(f'%"{kind}"%')
        if kinds:
            where.append("(" + " OR ".join("e.kinds LIKE ?" for _ in kinds) + ")")
            args += [f'%"{k}"%' for k in kinds]
        if hide_noise:
            where.append(NOISE_SQL)
        sql += " WHERE " + " AND ".join(where) + " ORDER BY e.start_ts DESC LIMIT ? OFFSET ?"
        # órasáv-szűrés Pythonban (helyi idő szerint), ezért bővebb lekérdezés
        args += [limit * 4 if hours else limit, offset]
        with self._lock:
            rows = self.db.execute(sql, args).fetchall()
        out = [self._row(r) for r in rows]
        if hours:
            import datetime as _dt
            a, b = hours

            def ok(ts):
                h = _dt.datetime.fromtimestamp(ts).hour
                return a <= h < b if a < b else (h >= a or h < b)
            out = [e for e in out if ok(e["start_ts"])][:limit]
        return out

    def count_noise(self, since: float | None = None, until: float | None = None, camera: str = "") -> int:
        sql, args = "SELECT COUNT(*) FROM events e WHERE NOT " + NOISE_SQL, []
        if since:
            sql += " AND e.start_ts >= ?"
            args.append(since)
        if until:
            sql += " AND e.start_ts < ?"
            args.append(until)
        if camera:
            sql += " AND e.camera = ?"
            args.append(camera)
        with self._lock:
            return int(self.db.execute(sql, args).fetchone()[0])

    def get(self, event_id: str) -> dict | None:
        with self._lock:
            r = self.db.execute("SELECT * FROM events WHERE id=?", (event_id,)).fetchone()
        return self._row(r) if r else None

    def sightings_between(self, since: float, until: float) -> list[dict]:
        with self._lock:
            rows = self.db.execute("SELECT * FROM sightings WHERE ts>=? AND ts<? ORDER BY ts", (since, until)).fetchall()
        return [dict(r) for r in rows]

    @staticmethod
    def _row(r) -> dict:
        d = dict(r)
        for k in ("kinds", "labels", "persons", "plates", "flags", "images", "linked"):
            try:
                d[k] = json.loads(d[k]) if d.get(k) else []
            except (TypeError, json.JSONDecodeError):
                d[k] = []
        try:
            d["meta"] = json.loads(d["meta"]) if d.get("meta") else {}
        except (TypeError, json.JSONDecodeError):
            d["meta"] = {}
        return d

    def log_system(self, level: str, message: str):
        with self._lock:
            self.db.execute("INSERT INTO system_log VALUES (?,?,?)", (time.time(), level, message))
            self.db.commit()

    def cleanup(self, data_dir: str, retention_days: int, max_gb: float):
        cutoff = time.time() - retention_days * 86400
        with self._lock:
            old = self.db.execute("SELECT id, folder FROM events WHERE start_ts < ?", (cutoff,)).fetchall()
        removed = 0
        for r in old:
            self._delete(r["id"], r["folder"])
            removed += 1
        # méretkorlát: a legrégebbi eseményeket töröljük, amíg alá nem megyünk
        root = os.path.join(data_dir, "events")
        size = _dir_size(root)
        limit = max_gb * 1024 ** 3
        while size > limit:
            with self._lock:
                r = self.db.execute("SELECT id, folder FROM events ORDER BY start_ts LIMIT 1").fetchone()
            if not r:
                break
            freed = _dir_size(r["folder"]) if r["folder"] else 0
            self._delete(r["id"], r["folder"])
            removed += 1
            size -= max(freed, 1)
        with self._lock:
            self.db.execute("DELETE FROM system_log WHERE ts < ?", (cutoff,))
            self.db.commit()
        if removed:
            log.info("Megőrzés: %d régi esemény törölve", removed)
        _prune_empty(root)

    def _delete(self, event_id: str, folder: str | None):
        if folder and os.path.isdir(folder):
            shutil.rmtree(folder, ignore_errors=True)
        with self._lock:
            self.db.execute("DELETE FROM events WHERE id=?", (event_id,))
            self.db.execute("DELETE FROM events_fts WHERE id=?", (event_id,))
            self.db.execute("DELETE FROM sightings WHERE event_id=?", (event_id,))
            self.db.commit()


def _dir_size(path: str) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def _prune_empty(root: str, min_age: float = 3600.0):
    """Üres mappák törlése – csak régiek, hogy a most induló esemény mappája megmaradjon."""
    now = time.time()
    for dirpath, dirnames, filenames in sorted(os.walk(root), key=lambda x: -len(x[0])):
        try:
            young = now - os.path.getmtime(dirpath) < min_age
        except OSError:
            continue
        if dirpath != root and not young and not os.listdir(dirpath):
            try:
                os.rmdir(dirpath)
            except OSError:
                pass
