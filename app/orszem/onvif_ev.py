"""A Tapo kamera saját jelzései (ONVIF PullPoint): mozgás és – ha a firmware küldi – emberfelismerés.

Külső könyvtár nélkül, nyers SOAP-pal (WS-Security UsernameToken digest), a kamerafiókkal, amivel az RTSP is megy.
Ha a kamera nem támogatja vagy nem elérhető, csendben újrapróbálja; a program többi része nélküle is működik.
"""
from __future__ import annotations

import base64
import collections
import datetime as dt
import hashlib
import logging
import os
import re
import threading
import time
import xml.etree.ElementTree as ET

import requests

log = logging.getLogger("orszem.onvif")

NS_ENV = "http://www.w3.org/2003/05/soap-envelope"
WSSE = "http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-wssecurity-secext-1.0.xsd"
WSU = "http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-wssecurity-utility-1.0.xsd"
PW_DIGEST = "http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-username-token-profile-1.0#PasswordDigest"
B64 = "http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-soap-message-security-1.0#Base64Binary"
A_CREATE = "http://www.onvif.org/ver10/events/wsdl/EventPortType/CreatePullPointSubscriptionRequest"
A_PULL = "http://www.onvif.org/ver10/events/wsdl/PullPointSubscription/PullMessagesRequest"
A_RENEW = "http://docs.oasis-open.org/wsn/bw-2/SubscriptionManager/RenewRequest"
A_UNSUB = "http://docs.oasis-open.org/wsn/bw-2/SubscriptionManager/UnsubscribeRequest"


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def parse_notifications(xml: bytes | str) -> list[tuple[str, dict]]:
    """[(téma, {név: érték})] a PullMessages válaszból."""
    root = ET.fromstring(xml)
    out = []
    for nm in root.iter():
        if _local(nm.tag) != "NotificationMessage":
            continue
        topic, data = "", {}
        for el in nm.iter():
            ln = _local(el.tag)
            if ln == "Topic":
                topic = (el.text or "").strip()
            elif ln == "SimpleItem" and el.get("Name") is not None:
                data[el.get("Name")] = el.get("Value")
        out.append((topic, data))
    return out


def _find_text(xml: bytes | str, name: str) -> str:
    root = ET.fromstring(xml)
    for el in root.iter():
        if _local(el.tag) == name and (el.text or "").strip():
            return el.text.strip()
    return ""


class TapoEvents(threading.Thread):
    """Kameránként egy szál: feliratkozik az ONVIF eseményekre, és megjegyzi a mozgás/ember jelzéseket."""

    def __init__(self, cam_cfg: dict, name: str = "", session=None):
        super().__init__(name=f"onvif-{cam_cfg.get('id', '')}", daemon=True)
        self.ip = cam_cfg.get("ip") or _ip_from_url(cam_cfg.get("sub_stream", ""))
        self.port = int(cam_cfg.get("onvif_port", 2020))
        self.user = cam_cfg.get("username", "")
        self.pw = cam_cfg.get("password", "")
        self.cam_name = name or cam_cfg.get("name", "")
        self.http = session or requests.Session()
        self.stop_evt = threading.Event()
        self.offset = 0.0                       # kamera órája − saját óra (a digesthez)
        self.events: collections.deque = collections.deque(maxlen=2000)   # (ts, "motion"|"people", bool)
        self.people_supported = False
        self.connected = False
        self.last_error = ""
        self.last_msg = 0.0
        self._sub = ""

    # ---- lekérdezések a program többi része számára ----
    def _between(self, kind: str, t0: float, t1: float) -> bool:
        evs = [e for e in list(self.events) if e[1] == kind]
        # aktív volt-e bármikor [t0, t1] között: true jelzés az ablakban, vagy előtte true és nem zárult le
        state = False
        for ts, k, v in evs:
            if ts < t0:
                state = v
            elif ts <= t1:
                if v:
                    return True
                state = v
        return state

    def people_between(self, t0: float, t1: float) -> bool | None:
        """Jelzett-e embert a kamera; None, ha nincs kapcsolat vagy a kamera nem küld emberjelzést."""
        if not self.people_supported or not self.connected:
            return None
        return self._between("people", t0, t1)

    def motion_between(self, t0: float, t1: float) -> bool | None:
        if not self.connected:
            return None
        return self._between("motion", t0, t1)

    def status(self) -> str:
        if not self.connected:
            return "nincs kapcsolat" + (f" ({self.last_error[:60]})" if self.last_error else "")
        return "mozgás + ember" if self.people_supported else "csak mozgás"

    # ---- SOAP ----
    def _envelope(self, body: str, action: str = "", to: str = "", auth: bool = True) -> str:
        hdr = ""
        if action:
            hdr += f'<a:Action s:mustUnderstand="1">{action}</a:Action>'
        if to:
            hdr += f'<a:To s:mustUnderstand="1">{to}</a:To>'
        if auth and self.user:
            nonce = os.urandom(16)
            created = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=self.offset)) \
                .strftime("%Y-%m-%dT%H:%M:%S.000Z")
            digest = base64.b64encode(hashlib.sha1(nonce + created.encode() + self.pw.encode()).digest()).decode()
            hdr += (f'<Security s:mustUnderstand="1" xmlns="{WSSE}"><UsernameToken>'
                    f'<Username>{_esc(self.user)}</Username>'
                    f'<Password Type="{PW_DIGEST}">{digest}</Password>'
                    f'<Nonce EncodingType="{B64}">{base64.b64encode(nonce).decode()}</Nonce>'
                    f'<Created xmlns="{WSU}">{created}</Created></UsernameToken></Security>')
        return (f'<?xml version="1.0" encoding="UTF-8"?><s:Envelope xmlns:s="{NS_ENV}" '
                f'xmlns:a="http://www.w3.org/2005/08/addressing"><s:Header>{hdr}</s:Header>'
                f'<s:Body>{body}</s:Body></s:Envelope>')

    def _post(self, url: str, body: str, action: str = "", to: bool = False, auth: bool = True,
              timeout: float = 10) -> bytes:
        ct = "application/soap+xml; charset=utf-8" + (f'; action="{action}"' if action else "")
        r = self.http.post(url, data=self._envelope(body, action, url if to else "", auth).encode("utf-8"),
                           headers={"Content-Type": ct}, timeout=timeout)
        if r.status_code >= 400:
            fault = ""
            try:
                fault = _find_text(r.content, "Text") or _find_text(r.content, "Value")
            except Exception:
                pass
            raise RuntimeError(f"HTTP {r.status_code} {fault}".strip())
        return r.content

    def _sync_clock(self, dev: str):
        x = self._post(dev, '<GetSystemDateAndTime xmlns="http://www.onvif.org/ver10/device/wsdl"/>', auth=False)
        root = ET.fromstring(x)
        utc = None
        for el in root.iter():
            if _local(el.tag) == "UTCDateTime":
                v = {}
                for e in el.iter():
                    if _local(e.tag) in ("Year", "Month", "Day", "Hour", "Minute", "Second") and e.text:
                        v[_local(e.tag)] = int(e.text)
                if len(v) == 6:
                    utc = dt.datetime(v["Year"], v["Month"], v["Day"], v["Hour"], v["Minute"], v["Second"],
                                      tzinfo=dt.timezone.utc)
        if utc:
            self.offset = (utc - dt.datetime.now(dt.timezone.utc)).total_seconds()

    def _subscribe(self):
        dev = f"http://{self.ip}:{self.port}/onvif/device_service"
        try:
            self._sync_clock(dev)
        except Exception as exc:
            log.debug("[%s] ONVIF időlekérés: %s", self.cam_name, exc)
        ev_url = f"http://{self.ip}:{self.port}/onvif/service"
        try:
            x = self._post(dev, '<GetCapabilities xmlns="http://www.onvif.org/ver10/device/wsdl">'
                                '<Category>Events</Category></GetCapabilities>')
            root = ET.fromstring(x)
            for el in root.iter():
                if _local(el.tag) == "Events":
                    for e in el:
                        if _local(e.tag) == "XAddr" and e.text:
                            ev_url = e.text.strip()
        except Exception as exc:
            log.debug("[%s] ONVIF GetCapabilities: %s", self.cam_name, exc)
        x = self._post(ev_url, '<CreatePullPointSubscription xmlns="http://www.onvif.org/ver10/events/wsdl">'
                               '<InitialTerminationTime>PT600S</InitialTerminationTime>'
                               '</CreatePullPointSubscription>', action=A_CREATE, to=True)
        addr = _find_text(x, "Address")
        if not addr:
            raise RuntimeError("a kamera nem adott feliratkozási címet")
        self._sub = addr
        self._sub_until = time.time() + 540

    def _pull(self):
        x = self._post(self._sub, '<PullMessages xmlns="http://www.onvif.org/ver10/events/wsdl">'
                                  '<Timeout>PT5S</Timeout><MessageLimit>20</MessageLimit></PullMessages>',
                       action=A_PULL, to=True, timeout=20)
        now = time.time()
        for topic, data in parse_notifications(x):
            self.handle(topic, data, now)
        self.last_msg = now

    def handle(self, topic: str, data: dict, ts: float):
        t = topic.lower()
        val = None
        for k, v in data.items():
            if k.lower() in ("ismotion", "ispeople", "isperson", "state", "ishuman"):
                val = str(v).lower() == "true"
        if val is None:
            return
        if "people" in t or "person" in t or "human" in t:
            if not self.people_supported:
                log.info("[%s] A kamera küld emberfelismerés-jelzést (ONVIF) – felhasználom", self.cam_name)
            self.people_supported = True
            self.events.append((ts, "people", val))
        elif "motion" in t:
            self.events.append((ts, "motion", val))

    def _renew(self):
        self._post(self._sub, '<Renew xmlns="http://docs.oasis-open.org/wsn/b-2">'
                              '<TerminationTime>PT600S</TerminationTime></Renew>', action=A_RENEW, to=True)
        self._sub_until = time.time() + 540

    def run(self):
        if not self.ip:
            self.last_error = "nincs IP-cím"
            return
        backoff = 10
        while not self.stop_evt.is_set():
            try:
                if not self._sub:
                    self._subscribe()
                    if not self.connected:
                        log.info("[%s] Tapo-jelzések (ONVIF) kapcsolódva", self.cam_name)
                    self.connected, self.last_error, backoff = True, "", 10
                if time.time() > self._sub_until:
                    try:
                        self._renew()
                    except Exception:
                        self._sub = ""
                        continue
                self._pull()
            except Exception as exc:
                msg = str(exc)[:160]
                if msg != self.last_error:
                    log.info("[%s] Tapo-jelzések (ONVIF): %s – később újra", self.cam_name, msg)
                self.last_error, self.connected, self._sub = msg, False, ""
                self.stop_evt.wait(backoff)
                backoff = min(300, backoff * 2)

    def stop(self):
        self.stop_evt.set()
        if self._sub:
            try:
                self._post(self._sub, '<Unsubscribe xmlns="http://docs.oasis-open.org/wsn/b-2"/>',
                           action=A_UNSUB, to=True, timeout=3)
            except Exception:
                pass


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _ip_from_url(url: str) -> str:
    m = re.match(r"rtsp://(?:[^@/]*@)?([^:/]+)", url or "")
    return m.group(1) if m else ""
