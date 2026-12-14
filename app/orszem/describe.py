"""Természetes magyar nyelvű leírás felhős multimodális modellel – adattakarékosan.

Alapértelmezés: Cloudflare Workers AI (napi 10 000 Neuron ingyenes keret; a szolgáltató
a feltételei szerint az ügyféltartalmat nem használja tanításra és nem őrzi meg).
A modell csak: (1) maszkolt, arc- és rendszám-kitakart képeket, (2) névtelenített
tényanyagot kap. Nevek/rendszámok tokenként mennek ki, helyben cseréljük vissza.
Bármilyen hiba vagy elfogyott keret esetén a helyi szabályalapú szöveg megy ki.
"""
from __future__ import annotations

import base64
import datetime as dt
import json
import logging
import os
import re
import threading

import cv2
import numpy as np
import requests

from . import hu_text

log = logging.getLogger("orszem.describe")

SYSTEM_PROMPT = (
    "Egy otthoni biztonsági kamera eseményeit foglalod össze magyarul, tárgyilagosan. "
    "Kapsz időrendben néhány képkockát és egy helyi elemzésből származó tényanyagot. "
    "Szabályok: csak azt írd le, ami a képeken vagy a tényanyagban látszik; ne találgass "
    "személyazonosságot, életkort, etnikumot; a kapcsos zárójeles tokeneket (pl. {P1}, {R1}) "
    "pontosan így, változatlanul használd, és ne írj helyettük nevet vagy rendszámot. "
    "Ruházatot, járműtípust (pl. furgon, kombi), irányt, cselekvéseket (pl. csomag letétele, "
    "kiszállás) leírhatsz. Gyanúsnak csak akkor jelöld, ha konkrét ok van rá (pl. kilincs "
    "próbálgatása, kerítésen átmászás, ablakokba bekukucskálás, hosszas ácsorgás éjjel). "
    "Válaszod KIZÁRÓLAG egy JSON objektum legyen ezekkel a kulcsokkal: "
    '{"cim": "legfeljebb 60 karakteres tárgysor, pl. Ismeretlen személy érkezett", '
    '"leiras": "2-5 mondatos folyó szöveg, időrendben", "csomag": true/false, '
    '"gyanus": true/false, "indok": "ha gyanús, röviden miért, különben üres", '
    '"jarmu": "járműtípus röviden vagy üres"}'
)


class Budget:
    """Napi Neuron-keret nyilvántartása (UTC éjfélkor nullázódik, mint a Cloudflare-nél)."""

    def __init__(self, path: str, limit: float):
        self.path = path
        self.limit = limit
        self._lock = threading.Lock()

    def _load(self):
        today = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
        try:
            with open(self.path) as fh:
                d = json.load(fh)
            if d.get("day") == today:
                return d
        except Exception:
            pass
        return {"day": today, "used": 0.0, "calls": 0}

    def remaining(self) -> float:
        with self._lock:
            return self.limit - self._load()["used"]

    def add(self, neurons: float):
        with self._lock:
            d = self._load()
            d["used"] += neurons
            d["calls"] += 1
            tmp = self.path + ".tmp"
            with open(tmp, "w") as fh:
                json.dump(d, fh)
            os.replace(tmp, self.path)

    def status(self) -> dict:
        with self._lock:
            return self._load()


def _jpeg_b64(img: np.ndarray, max_side: int) -> str:
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return base64.b64encode(buf.tobytes()).decode()


def repair_json(text: str) -> dict | None:
    """JSON-objektum kiolvasása; félbeszakadt válaszból a teljes mezőket menti meg."""
    if not text:
        return None
    t = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    i = t.find("{")
    if i < 0:
        return None
    t = t[i:]
    j = t.rfind("}")
    if j > 0:
        try:
            d = json.loads(t[:j + 1])
            return d if isinstance(d, dict) else None
        except json.JSONDecodeError:
            pass
    # csonka: a legutolsó, szerkezeten kívüli vesszőnél levágjuk, és lezárjuk
    cuts, stack, ins, esc = [], [], False, False
    for k, ch in enumerate(t):
        if ins:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                ins = False
            continue
        if ch == '"':
            ins = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]" and stack:
            stack.pop()
        elif ch == "," and len(stack) == 1:
            cuts.append(k)
    for k in reversed(cuts):
        try:
            d = json.loads(t[:k] + "}")
            if isinstance(d, dict):
                d["_csonka"] = True
                return d
        except json.JSONDecodeError:
            continue
    return None


def _parse_json(text: str) -> dict | None:
    d = repair_json(text)
    if not d:
        return None
    if not isinstance(d.get("leiras"), str) or not d["leiras"].strip():
        return None
    return d


class Describer:
    def __init__(self, cfg: dict, data_dir: str, faces=None, plates=None):
        self.cfg = cfg["llm"]
        self.faces = faces
        self.plates = plates
        self.detector = None          # rendszámolvasó nélkül: a járművek alsó sávja kerül kitakarásra
        self.budget = Budget(os.path.join(data_dir, "llm_budget.json"),
                             float(self.cfg["daily_neuron_budget"]))
        self.usd = Budget(os.path.join(data_dir, "gemini_koltseg.json"), float(self.cfg.get("max_usd_per_day", 0.5)))
        self.session = requests.Session()

    # ------------------------------------------------------------- kitakarás
    def redact_faces(self, img: np.ndarray) -> np.ndarray:
        """Csak arc-kitakarás (gyors; a klip képkockáihoz – az SD-képen a rendszám úgysem olvasható)."""
        if not self.cfg["redact_faces"] or self.faces is None:
            return img
        out = img.copy()
        try:
            H, W = out.shape[:2]
            for f in self.faces._detect(out):
                x, y, w, h = [int(v) for v in f[:4]]
                x1, y1, x2, y2 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
                if x2 > x1 and y2 > y1:
                    out[y1:y2, x1:x2] = cv2.resize(cv2.resize(out[y1:y2, x1:x2], (4, 4)), (x2 - x1, y2 - y1),
                                                   interpolation=cv2.INTER_NEAREST)
        except Exception as exc:
            log.debug("arc-kitakarás hiba: %s", exc)
        return out

    def redact(self, img: np.ndarray) -> np.ndarray:
        out = img.copy()
        boxes = []
        if self.cfg["redact_faces"] and self.faces is not None:
            try:
                for f in self.faces._detect(out):
                    x, y, w, h = [int(v) for v in f[:4]]
                    boxes.append((x, y, x + w, y + h))
            except Exception as exc:
                log.debug("arc-kitakarás hiba: %s", exc)
        if self.cfg["redact_plates"] and self.plates is not None:
            try:
                with self.plates.lock:
                    plate_dets = self.plates.alpr.detector.predict(out)
                for d in plate_dets:
                    b = d.bounding_box
                    boxes.append((b.x1, b.y1, b.x2, b.y2))
            except Exception as exc:
                log.debug("rendszám-kitakarás hiba: %s", exc)
        elif self.cfg["redact_plates"] and self.detector is not None:
            # nincs rendszámolvasó: minden jármű alsó részét (ahol a rendszám van) kitakarjuk
            try:
                H0, W0 = out.shape[:2]
                for d in self.detector.detect(out):
                    if d.label in ("car", "truck", "bus", "motorcycle"):
                        x1, y1, x2, y2 = d.box
                        h = y2 - y1
                        boxes.append((int(x1 * W0), int((y1 + 0.45 * h) * H0), int(x2 * W0), int(y2 * H0)))
            except Exception as exc:
                log.debug("jármű-kitakarás hiba: %s", exc)
        H, W = out.shape[:2]
        for x1, y1, x2, y2 in boxes:
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
            if x2 > x1 and y2 > y1:
                roi = out[y1:y2, x1:x2]
                out[y1:y2, x1:x2] = cv2.resize(cv2.resize(roi, (4, 4)), (x2 - x1, y2 - y1),
                                               interpolation=cv2.INTER_NEAREST)
        return out

    # ------------------------------------------------------------- szolgáltatók
    def _cloudflare(self, facts: str, images: list[str], system: str = SYSTEM_PROMPT) -> tuple[str, float]:
        acc, tok = self.cfg["cloudflare_account_id"], self.cfg["cloudflare_api_token"]
        if not acc or not tok:
            raise RuntimeError("Cloudflare fiókazonosító vagy API-token hiányzik")
        url = f"https://api.cloudflare.com/client/v4/accounts/{acc}/ai/v1/chat/completions"
        content = [{"type": "text", "text": "Tényanyag:\n" + facts + "\n\nA képek időrendben következnek."}]
        content += [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b}"}}
                    for b in images]
        last_exc = None
        for model in [self.cfg["model"], *self.cfg.get("fallback_models", [])]:
            body = {"model": model, "max_tokens": 600, "temperature": 0.2,
                    "messages": [{"role": "system", "content": system},
                                 {"role": "user", "content": content}]}
            body.update(self.cfg.get("extra_body") or {})
            try:
                r = self.session.post(url, json=body, timeout=self.cfg["timeout_seconds"],
                                      headers={"Authorization": f"Bearer {tok}"})
                if r.status_code >= 400:
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
                data = r.json()
                text = data["choices"][0]["message"]["content"]
                if isinstance(text, list):
                    text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
                u = data.get("usage") or {}
                pin = float(u.get("prompt_tokens") or 1600 * len(images) + 600)
                pout = float(u.get("completion_tokens") or 300)
                neurons = pin / 1e6 * self.cfg["neurons_per_m_input"] + pout / 1e6 * self.cfg["neurons_per_m_output"]
                return text, neurons
            except Exception as exc:
                last_exc = exc
                log.warning("Cloudflare modell (%s) hiba: %s", model, exc)
        raise RuntimeError(str(last_exc))

    def price(self, model: str) -> tuple[float, float]:
        """USD / 1M token (bemenet, kimenet) modellenként; ismeretlen modellnél az általános érték."""
        p = (self.cfg.get("gemini_prices") or {}).get(model)
        if p:
            return float(p[0]), float(p[1])
        return float(self.cfg.get("gemini_price_in_per_m", 0.25)), float(self.cfg.get("gemini_price_out_per_m", 1.5))

    def _gemini(self, facts: str, images: list[str], system: str = SYSTEM_PROMPT, media: list | None = None,
                model: str | None = None, labels: list[str] | None = None) -> tuple[str, float]:
        """images: JPEG base64-ek; media: további részek [{"mime", "data" (base64), "fps"?, "label"?}]
        (videó, hang); labels: az állóképek elé írt rövid felirat (pl. „1. állókép, 10:31:05”)."""
        key = self.cfg["gemini_api_key"]
        if not key:
            raise RuntimeError("Gemini API-kulcs hiányzik")
        model = model or self.cfg["gemini_model"]
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        parts = [{"text": "Tényanyag:\n" + facts}]
        for i, b in enumerate(images):
            if labels and i < len(labels):
                parts.append({"text": labels[i]})
            parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b}})
        for m in media or []:
            if m.get("label"):
                parts.append({"text": m["label"]})
            part = {"inline_data": {"mime_type": m["mime"], "data": m["data"]}}
            if m.get("fps"):
                part["video_metadata"] = {"fps": float(m["fps"])}
            parts.append(part)
        maxtok = int(self.cfg.get("max_output_tokens", 8192))
        gen = {"temperature": 0.2, "maxOutputTokens": maxtok, "responseMimeType": "application/json"}
        extra = {}
        if self.cfg.get("gemini_media_resolution"):
            extra["mediaResolution"] = self.cfg["gemini_media_resolution"]
        if self.cfg.get("gemini_thinking_level"):
            extra["thinkingConfig"] = {"thinkingLevel": self.cfg["gemini_thinking_level"]}
        self.usd.limit = float(self.cfg.get("max_usd_per_day", 0.5))
        r = None
        tries = [dict(gen, **extra), gen] if extra else [gen]
        for g in tries:                               # ha a modell nem ismeri a kiegészítőket, nélkülük újra
            body = {"system_instruction": {"parts": [{"text": system}]},
                    "contents": [{"role": "user", "parts": parts}], "generationConfig": g}
            r = self.session.post(url, json=body, timeout=self.cfg["timeout_seconds"] + (30 if media else 0),
                                  headers={"x-goog-api-key": key})
            if r.status_code != 400 or g is tries[-1]:
                break
            log.info("Gemini: a kiegészítő beállítások nélkül próbálom újra (%s)", r.text[:120])
        if r.status_code >= 400:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
        data = r.json()
        usd = self._cost(data, model, images)
        cand = (data.get("candidates") or [{}])[0]
        if cand.get("finishReason") == "MAX_TOKENS" and repair_json(self._text(cand)) is None:
            # elfogyott a keret (jellemzően a gondolkodás vitte el): egyszer újra, kevesebb gondolkodással, nagyobb kerettel
            log.warning("Gemini: a válasz a tokenkeretnél megszakadt (%s), újrapróbálom", maxtok)
            g = dict(g, maxOutputTokens=min(maxtok * 2, 65536))
            if "thinkingConfig" in g:
                g["thinkingConfig"] = {"thinkingLevel": "low"}
            body["generationConfig"] = g
            r2 = self.session.post(url, json=body, timeout=self.cfg["timeout_seconds"] + (30 if media else 0),
                                   headers={"x-goog-api-key": key})
            if r2.status_code < 400:
                data = r2.json()
                usd += self._cost(data, model, images)
                cand = (data.get("candidates") or [{}])[0]
        if not cand.get("content"):
            raise RuntimeError("üres válasz (" + str(cand.get("finishReason") or data.get("promptFeedback") or "?")[:120] + ")")
        return self._text(cand), usd

    @staticmethod
    def _text(cand: dict) -> str:
        return "".join(p.get("text", "") for p in (cand.get("content") or {}).get("parts", []) if not p.get("thought"))

    def _cost(self, data: dict, model: str, images: list) -> float:
        u = data.get("usageMetadata") or {}
        tin = float(u.get("promptTokenCount") or 600 * len(images) + 800)
        tout = float(u.get("candidatesTokenCount") or 300) + float(u.get("thoughtsTokenCount") or 0)
        pin, pout = self.price(model)
        usd = tin / 1e6 * pin + tout / 1e6 * pout
        self.usd.add(usd)
        return usd

    # ------------------------------------------------------------- belépési pont
    def describe(self, inc, zones, images: list[np.ndarray]) -> dict:
        local_title = hu_text.title_for(inc, zones)
        local_text = hu_text.describe(inc, zones)
        result = {"title": local_title, "text": local_text, "llm": None, "package": None,
                  "suspicious": False, "reason": ""}
        provider = self.cfg["provider"]
        if provider == "none" or inc.priority < int(self.cfg["min_priority"]) or not images:
            return result
        if provider == "cloudflare" and self.budget.remaining() < 120:
            log.info("Napi felhős keret elfogyott – helyi szöveg készül")
            return result
        token_map: dict = {}
        facts = hu_text.facts_for_llm(inc, zones, token_map)
        facts += "\n\nHelyi (szabályalapú) összefoglaló, pontosítsd a képek alapján:\n" + \
            _tokenize(local_text, token_map, inc)
        imgs = [_jpeg_b64(self.redact(i), int(self.cfg["image_max_side"]))
                for i in images[: int(self.cfg["max_images"])]]
        try:
            if provider == "gemini":
                text, cost = self._gemini(facts, imgs)
            else:
                text, cost = self._cloudflare(facts, imgs)
                self.budget.add(cost)
        except Exception as exc:
            log.warning("Felhős leírás sikertelen, helyi szöveg megy: %s", exc)
            return result
        d = _parse_json(text)
        if not d:
            log.warning("A modell válasza nem értelmezhető JSON – helyi szöveg megy")
            return result
        result.update({
            "title": hu_text.resolve_tokens(str(d.get("cim") or local_title), token_map, inc)[:90],
            "text": hu_text.resolve_tokens(d["leiras"].strip(), token_map, inc),
            "llm": provider, "package": bool(d.get("csomag")),
            "suspicious": bool(d.get("gyanus")), "reason": str(d.get("indok") or ""),
            "vehicle_type": str(d.get("jarmu") or ""),
        })
        return result

    def available(self) -> bool:
        p = self.cfg["provider"]
        if p == "cloudflare":
            return bool(self.cfg["cloudflare_account_id"] and self.cfg["cloudflare_api_token"]) and self.budget.remaining() >= 120
        if p == "gemini":
            self.usd.limit = float(self.cfg.get("max_usd_per_day", 0.5))
            return bool(self.cfg["gemini_api_key"]) and self.usd.remaining() > 0.002
        return False

    def why_unavailable(self) -> str:
        """Ember számára érthető ok, ha az MI nem hívható (üres = hívható)."""
        p = self.cfg["provider"]
        if p == "gemini":
            if not self.cfg.get("gemini_api_key"):
                return "nincs megadva Gemini API-kulcs (beállító varázsló, 4. lépés)"
            self.usd.limit = float(self.cfg.get("max_usd_per_day", 0.5))
            if self.usd.remaining() <= 0.002:
                return f"elérte a napi költségplafont ({self.usd.limit:.2f} $) – holnap folytatja, vagy emeld az adminban"
            return ""
        if p == "cloudflare":
            if not (self.cfg.get("cloudflare_account_id") and self.cfg.get("cloudflare_api_token")):
                return "nincs megadva Cloudflare-fiók"
            return "" if self.budget.remaining() >= 120 else "elfogyott a Cloudflare napi kerete"
        return "nincs MI-szolgáltató beállítva (beállító varázsló, 4. lépés)"

    def verify_hazard(self, kind: str, images: list[np.ndarray], context: str = "") -> dict | None:
        """Veszélyjelzés képi ellenőrzése. None = nem ellenőrizhető (nincs modell/keret/hiba)."""
        from .hazards import VERIFY_PROMPTS
        if not images or not self.available() or kind not in VERIFY_PROMPTS:
            return None
        system = ("Biztonsági kamera képkockáit ellenőrzöd egy automatikus riasztás megerősítéséhez. "
                  "Légy óvatos: téves riasztás és elmulasztott veszély is kárt okoz. Csak a képeken látható "
                  "tényekre támaszkodj, személyazonosságot ne találgass. " + VERIFY_PROMPTS[kind] +
                  ' Válaszod KIZÁRÓLAG JSON: {"megerosites": true/false, "bizonyossag": "alacsony|közepes|magas", '
                  '"leiras": "1-3 mondat magyarul arról, mi látható"}')
        imgs = [_jpeg_b64(self.redact(i), int(self.cfg["image_max_side"])) for i in images[:4]]
        facts = f"Helyi jelzés típusa: {kind}. {context}".strip()
        try:
            if self.cfg["provider"] == "gemini":
                text, cost = self._gemini(facts, imgs, system)
            else:
                text, cost = self._cloudflare(facts, imgs, system)
                self.budget.add(cost)
        except Exception as exc:
            log.warning("Veszélyjelzés-ellenőrzés sikertelen: %s", exc)
            return None
        text = re.sub(r"^```(?:json)?|```$", "", (text or "").strip(), flags=re.M).strip()
        m = re.search(r"\{.*\}", text, re.S)
        try:
            d = json.loads(m.group(0)) if m else None
        except json.JSONDecodeError:
            d = None
        if not isinstance(d, dict) or "megerosites" not in d:
            return None
        return {"confirmed": bool(d.get("megerosites")), "certainty": str(d.get("bizonyossag") or ""),
                "text": str(d.get("leiras") or "").strip()}

    def summarize_day(self, stats_text: str) -> str | None:
        """Napi összefoglaló csak szövegből (olcsó, nincs kép)."""
        if self.cfg["provider"] != "cloudflare" or self.budget.remaining() < 60:
            return None
        acc, tok = self.cfg["cloudflare_account_id"], self.cfg["cloudflare_api_token"]
        if not acc or not tok:
            return None
        url = f"https://api.cloudflare.com/client/v4/accounts/{acc}/ai/v1/chat/completions"
        body = {"model": self.cfg["model"], "max_tokens": 500, "temperature": 0.3,
                "messages": [{"role": "system", "content":
                              "Egy otthoni kamerarendszer napi eseménynaplójából írj 4-8 mondatos, "
                              "tárgyilagos magyar összefoglalót. Emeld ki a szokatlan eseményeket. "
                              "A tokeneket ({P1}, {R1}) változatlanul hagyd. Csak a szöveget add vissza."},
                             {"role": "user", "content": stats_text}]}
        body.update(self.cfg.get("extra_body") or {})
        try:
            r = self.session.post(url, json=body, timeout=self.cfg["timeout_seconds"],
                                  headers={"Authorization": f"Bearer {tok}"})
            r.raise_for_status()
            data = r.json()
            u = data.get("usage") or {}
            self.budget.add(float(u.get("prompt_tokens") or 800) / 1e6 * self.cfg["neurons_per_m_input"]
                            + float(u.get("completion_tokens") or 300) / 1e6 * self.cfg["neurons_per_m_output"])
            return data["choices"][0]["message"]["content"].strip()
        except Exception as exc:
            log.warning("Napi összefoglaló LLM hiba: %s", exc)
            return None


def _tokenize(text: str, token_map: dict, inc) -> str:
    """A helyi szövegben a neveket és rendszámokat tokenre cseréli, mielőtt kimegy."""
    from .plates import pretty
    for (kind, key), tok in token_map.items():
        if kind == "P":
            text = text.replace(key, tok)
        else:
            text = text.replace(pretty(key), tok).replace(key, tok)
            for t in inc.tracks.values():
                if t.plate and t.plate.get("known_name") and (t.plate.get("matched") or t.plate["plate"]) == key:
                    text = text.replace(t.plate["known_name"], tok)
    return text
