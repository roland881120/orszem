"""Otthon/távol mód: a háztartás telefonjai a helyi Wi-Fi-n vannak-e.

Módszer: rövid TCP-kapcsolódási próba a telefon IP-címére. Az iPhone a 62078-as porton
hálózati szolgáltatást futtat; ha a kapcsolat létrejön VAGY a telefon elutasítja, a telefon
a hálózaton van. Időtúllépés / elérhetetlen cím = nincs itthon (vagy alszik).
Az iPhone alvás közben percekig nem válaszolhat, ezért a „távol” állapot csak
away_after_minutes perc csend után áll be. Semmilyen adat nem hagyja el a helyi hálózatot.

Előfeltétel: a telefon kapjon fix IP-címet a routerben (DHCP-foglalás), és az iPhone
Wi-Fi-beállításaiban a „Privát Wi-Fi-cím” ne legyen „Váltakozó” (Rotating) módban.
"""
from __future__ import annotations

import errno
import logging
import socket
import threading
import time

log = logging.getLogger("orszem.presence")


def probe(ip: str, ports=(62078,), timeout: float = 2.0) -> bool:
    for port in ports:
        try:
            with socket.create_connection((ip, int(port)), timeout=timeout):
                return True
        except ConnectionRefusedError:
            return True                    # a gép válaszolt (elutasította) → a hálózaton van
        except OSError as exc:
            if getattr(exc, "errno", None) == errno.ECONNREFUSED:
                return True
            continue                       # időtúllépés, elérhetetlen gép
    return False


class Presence:
    def __init__(self, cfg: dict, store=None, probe_fn=probe):
        self.cfg = cfg                     # a teljes konfiguráció (élőben olvassuk – az admin módosíthatja)
        self.store = store
        self.probe_fn = probe_fn
        self.last_seen: dict[str, float] = {}
        self._was_home: bool | None = None
        self.changed_at = time.time()
        self.reliable: bool | None = None     # a hálózat megkülönbözteti-e a jelen lévő és hiányzó gépet
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, name="presence", daemon=True)

    @property
    def p(self) -> dict:
        return self.cfg["presence"]

    def start(self):
        self.thread.start()

    def stop(self):
        self._stop.set()

    def self_test(self) -> bool:
        """Egy biztosan nem létező (dokumentációs, 192.0.2.x) címet próbál. Ha az is „jelen van”,
        a hálózat minden kapcsolatot elutasít – így a jelenlét nem ítélhető meg (biztonságos: távol)."""
        self.reliable = not self.probe_fn("192.0.2.1", tuple(self.p.get("ports") or (62078,)))
        if not self.reliable:
            log.warning("Jelenlét-érzékelés nem megbízható ezen a hálózaton – a funkció nem aktív")
        return self.reliable

    def _loop(self):
        while not self._stop.is_set():
            if self.reliable is None and self.p.get("enabled"):
                try:
                    self.self_test()
                except Exception:
                    self.reliable = False
            try:
                self.check()
            except Exception:
                log.exception("Jelenlét-ellenőrzési hiba")
            self._stop.wait(max(15.0, float(self.p.get("interval_seconds", 60))))

    def check(self, now: float | None = None):
        if not self.p.get("enabled") or self.p.get("mode") != "auto" or self.reliable is False:
            return
        now = now or time.time()
        for d in self.p.get("devices") or []:
            if self.probe_fn(d["ip"], tuple(self.p.get("ports") or (62078,))):
                self.last_seen[d["ip"]] = now
        home = self.is_home(now)
        if home != self._was_home:
            if self._was_home is not None:
                who = ", ".join(self.who_home(now)) or "senki"
                msg = f"Jelenlét: {'otthon' if home else 'távol'} ({who})"
                log.info(msg)
                if self.store:
                    self.store.log_system("INFO", msg)
            self._was_home = home
            self.changed_at = now

    def who_home(self, now: float | None = None) -> list[str]:
        now = now or time.time()
        limit = float(self.p.get("away_after_minutes", 20)) * 60
        return [d["name"] for d in self.p.get("devices") or []
                if now - self.last_seen.get(d["ip"], 0) <= limit]

    def is_home(self, now: float | None = None) -> bool:
        """True = valaki otthon van. Kikapcsolt funkció vagy eszközlista nélkül: False
        (azaz a normál, „távol” értesítési szabályok érvényesek – biztonságos alapállapot)."""
        if not self.p.get("enabled"):
            return False
        mode = self.p.get("mode", "auto")
        if mode in ("home", "away"):
            return mode == "home"
        if self.reliable is False:
            return False
        return bool(self.who_home(now))

    def status(self) -> str:
        if not self.p.get("enabled"):
            return "kikapcsolva"
        mode = self.p.get("mode", "auto")
        if mode != "auto":
            return f"kézi: {'otthon' if mode == 'home' else 'távol'}"
        names = self.who_home()
        if not self.p.get("devices"):
            return "nincs megadott telefon"
        if self.reliable is False:
            return "nem megbízható a hálózaton (távolnak veszi)"
        return f"otthon ({', '.join(names)})" if names else "távol"
