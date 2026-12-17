"""E-mail értesítés (SMTP, pl. Gmail alkalmazásjelszóval): szöveg + beágyazott képek + mellékletek."""
from __future__ import annotations

from . import __version__
import collections
import datetime as dt
import html
import logging
import smtplib
import ssl
import threading
import time
from email.message import EmailMessage
from email.utils import formataddr, make_msgid

log = logging.getLogger("orszem.notify")

PRIO_HU = {0: "napló", 1: "alacsony", 2: "közepes", 3: "magas"}
PRIO_COLOR = {0: "#888", 1: "#4a7", 2: "#d90", 3: "#d33"}



def _media_note(ev: dict) -> str:
    """A levél aljára: melyik modell döntött, és kapott-e videót (hibakereséshez, távolról is látszik)."""
    m = ev.get("meta") or {}
    md = m.get("media") or {}
    out = ""
    if m.get("modell"):
        out += f" · {m['modell']}"
    if md.get("klip_mp"):
        out += f" · videó {md['klip_mp']} mp"
    elif md.get("klip_nincs"):
        out += f" · videó nélkül: {md['klip_nincs']}"
    return out

class Mailer:
    def __init__(self, cfg: dict):
        self.cfg = cfg["email"]
        self._sent: collections.deque = collections.deque()
        self._urgent: dict = {}
        self._last_by_key: dict[str, float] = {}
        self._lock = threading.Lock()

    def allowed(self, key: str, priority: int, hazard: bool = False, urgent: bool = False) -> bool:
        """Árasztás elleni védelem. Csak a valódi veszélyjelzés (tűz, füstjelző, üvegtörés, megerősített
        dulakodás…) kerüli meg a korlátokat; a magas prioritású, de nem veszélyes esemény (pl. ácsorgás)
        is beleszámít az óránkénti keretbe és a várakozási időbe."""
        now = time.time()
        with self._lock:
            while self._sent and now - self._sent[0] > 3600:
                self._sent.popleft()
            if urgent and not hazard:
                # életvédelmi riasztás (gyerek, nagymama, kutya, behatolás – 3-as prioritás): nincs óránkénti korlát,
                # csak rövid szünet ugyanarra a kamerára és típusra, hogy egy esemény ne küldjön levélzuhatagot
                last = self._last_by_key.get(key, 0)
                if now - last < float(self.cfg.get("urgent_gap_seconds", 60)):
                    return False
                # ugyanarról a kameráról/típusról óránként legfeljebb néhány rendkívüli levél (egy téves riasztás-
                # sorozat ne küldjön 30 levelet; a többi a naplóban van)
                hist = self._urgent.setdefault(key, collections.deque())
                while hist and now - hist[0] > 3600:
                    hist.popleft()
                if len(hist) >= int(self.cfg.get("urgent_max_per_hour", 3)):
                    log.warning("Rendkívüli levél korlát (%s) – csak naplózás", key)
                    return False
                hist.append(now)
                self._last_by_key[key] = now
                self._sent.append(now)
                return True
            if len(self._sent) >= int(self.cfg["max_per_hour"]) and not hazard:
                log.warning("Óránkénti e-mail-korlát elérve – csak naplózás")
                return False
            last = self._last_by_key.get(key, 0)
            cool = float(self.cfg["cooldown_seconds"]) * (2 if priority >= 3 else 1)
            if now - last < cool and not hazard:
                return False
            self._last_by_key[key] = now
            self._sent.append(now)
            return True

    def build(self, subject: str, text: str, html_body: str, images: list[tuple[str, bytes]],
              inline: list[tuple[str, bytes]]) -> EmailMessage:
        msg = EmailMessage()
        msg["Subject"] = subject
        addr = self.cfg["from_addr"] or self.cfg["username"]
        msg["From"] = formataddr(("Gemini Guard", addr)) if addr and "<" not in addr else addr
        msg["To"] = ", ".join(self.cfg["to_addrs"])
        msg.set_content(text)
        cids = []
        for _ in inline:
            cids.append(make_msgid(domain="orszem.local"))
        body = html_body
        for i, cid in enumerate(cids):
            body = body.replace(f"{{CID{i}}}", cid[1:-1])
        msg.add_alternative(body, subtype="html")
        html_part = msg.get_payload()[-1]
        for item, cid in zip(inline, cids):
            name, data = item[0], item[1]
            sub = item[2] if len(item) > 2 else "jpeg"
            html_part.add_related(data, maintype="image", subtype=sub, cid=cid, filename=name)
        for name, data in images:
            msg.add_attachment(data, maintype="image", subtype="jpeg", filename=name)
        return msg

    def send(self, msg: EmailMessage, retries: int = 3) -> bool:
        if not self.cfg["enabled"]:
            return False
        host, port, sec = self.cfg["smtp_host"], int(self.cfg["smtp_port"]), self.cfg["security"]
        for attempt in range(1, retries + 1):
            try:
                ctx = ssl.create_default_context()
                if sec == "ssl":
                    srv = smtplib.SMTP_SSL(host, port, context=ctx, timeout=30)
                else:
                    srv = smtplib.SMTP(host, port, timeout=30)
                    if sec == "starttls":
                        srv.starttls(context=ctx)
                with srv:
                    if self.cfg["username"]:
                        srv.login(self.cfg["username"], self.cfg["password"])
                    srv.send_message(msg)
                log.info("E-mail elküldve: %s", msg["Subject"])
                return True
            except Exception as exc:
                log.warning("E-mail küldési hiba (%d/%d): %s", attempt, retries, exc)
                time.sleep(5 * attempt)
        return False

    # ---------------------------------------------------------------- sablonok
    def event_message(self, ev: dict, inline_jpegs: list[bytes], attach_jpegs: list[bytes] | None = None,
                      web_url: str = "", parts: list | None = None) -> EmailMessage:
        """parts: [(név, bájtok, altípus, „hero”|„anim”|„small”, felirat)] – ha megadva, ez a levél képanyaga."""
        n = int(self.cfg["max_attachments"])
        inline_jpegs = inline_jpegs[:n]
        start = dt.datetime.fromtimestamp(ev["start_ts"])
        title = f"{ev['camera']}: {ev['title']}" if ev.get("show_camera") else ev["title"]
        subject = f"{self.cfg['subject_prefix']} – {title}"
        if int(ev.get("priority") or 0) >= 3:
            subject = f"RENDKÍVÜLI JELENTÉS – {title}"
        if ev.get("interim"):
            subject += " (folyamatban)"
        lines = [f"Időpont: {start:%Y.%m.%d. %H:%M}", f"Kamera: {ev['camera']}",
                 f"Prioritás: {PRIO_HU.get(ev['priority'], ev['priority'])}", "", ev["description"]]
        if ev.get("reason"):
            lines += ["", f"Figyelmeztetés oka: {ev['reason']}"]
        if ev.get("plates"):
            lines += ["", "Rendszám(ok): " + ", ".join(ev["plates"])]
        if web_url:
            lines += ["", f"Részletek: {web_url}/event/{ev['id']}"]
        lines += ["", "Melléklet: az esemény legfontosabb képe (a többi a naplóban)." if parts else
                  "Melléklet: az esemény szempontjából releváns kameraképek."]
        text = "\n".join(lines)
        imgs_html = "".join(
            f'<img src="cid:{{CID{i}}}" style="width:100%;max-width:640px;border-radius:6px;margin:6px 0" alt="kép {i + 1}">'
            for i in range(len(inline_jpegs)))
        if parts:
            out = []
            for i, (_, _, _, kind, cap) in enumerate(parts):
                if kind == "small":
                    out.append(f'<div style="display:inline-block;vertical-align:top;width:48%;max-width:310px;margin:4px 1% 4px 0">'
                               f'<img src="cid:{{CID{i}}}" style="width:100%;border-radius:6px" alt="{html.escape(cap)}">'
                               f'<div style="color:#888;font-size:12px">{html.escape(cap)}</div></div>')
                else:
                    out.append(f'<div style="margin:8px 0"><img src="cid:{{CID{i}}}" style="width:100%;max-width:640px;'
                               f'border-radius:6px" alt="{html.escape(cap)}">'
                               + (f'<div style="color:#888;font-size:12px">{html.escape(cap)}</div>' if cap else "") + '</div>')
            imgs_html = "".join(out)
        color = PRIO_COLOR.get(ev["priority"], "#888")
        extra = ""
        if ev.get("reason"):
            extra += f"<p><b>Figyelmeztetés oka:</b> {html.escape(ev['reason'])}</p>"
        if ev.get("plates"):
            extra += f"<p><b>Rendszám(ok):</b> {html.escape(', '.join(ev['plates']))}</p>"
        if web_url:
            extra += f'<p><a href="{html.escape(web_url)}/event/{ev["id"]}">Esemény megnyitása az eseménynaplóban</a></p>'
        body = f"""<html><body style="font-family:-apple-system,Segoe UI,Arial,sans-serif;max-width:680px;color:#1B2545">
<div style="background:#141C33;color:#E7EBF6;border-radius:12px 12px 0 0;padding:10px 14px;font-weight:700;font-size:14px">
<span style="color:#9DC1FF">&#10022;</span><span style="color:#F3B562">&#10022;</span>&nbsp; Gemini Guard <span style="font-weight:400;opacity:.6;font-size:12px">v{__version__}</span></div>
<div style="border-left:5px solid {color};padding:6px 12px;margin-top:10px">
<h2 style="margin:4px 0">{html.escape(ev['title'])}</h2>
<p style="color:#555;margin:2px 0">Időpont: <b>{start:%Y.%m.%d. %H:%M}</b> · Kamera: {html.escape(ev['camera'])}
 · Prioritás: <span style="color:{color}">{PRIO_HU.get(ev['priority'])}</span></p></div>
<p style="font-size:16px;line-height:1.45">{html.escape(ev['description'])}</p>{extra}
{imgs_html}
<p style="color:#888;font-size:12px">Gemini Guard v{__version__} · {'MI-elemzés' if ev.get('llm') else 'helyi elemzés'}{html.escape(_media_note(ev))}</p>
</body></html>"""
        inline = ([(p[0], p[1], p[2]) for p in parts] if parts else
                  [(f"elonezet_{i + 1}.jpg", b) for i, b in enumerate(inline_jpegs[:n])])
        stamp = start.strftime("%Y%m%d_%H%M")
        attach = [(f"kamera_{stamp}_{i + 1}.jpg", b) for i, b in enumerate((attach_jpegs or [])[:n])]
        return self.build(subject, text, body, images=attach, inline=inline)

    def simple_message(self, subject: str, text: str) -> EmailMessage:
        body = f"<html><body style='font-family:Arial,sans-serif'><pre style='white-space:pre-wrap;font-family:inherit'>{html.escape(text)}</pre></body></html>"
        return self.build(f"{self.cfg['subject_prefix']} – {subject}", text, body, [], [])
