"""Első indítási (és későbbi) beállító varázsló: kamerák, admin jelszó, e-mail, felhős szövegezés.

Beállító mód: ha nincs kamera vagy admin jelszó, a rendszer csak ezt a felületet indítja el
(http://NAS-IP:8080). Mentés után a folyamat kilép (3-as kód), a Docker újraindítja,
és már normál módban indul. Később ugyanez az admin felületen: /admin/setup (jelszóval).
"""
from __future__ import annotations

import base64
import copy
import json
import logging
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import cv2

from .config import (_rtsp, load_config, load_overlay, load_secrets, save_overlay, save_secrets,
                     setup_needed)

log = logging.getLogger("orszem.setup")
IP_RE = re.compile(r"^[A-Za-z0-9.\-]{3,64}$")


class SetupLogic:
    def __init__(self, config_path: str, cfg: dict):
        self.path = config_path
        self.cfg = cfg

    # ------------------------------------------------------------------ állapot
    def state(self) -> dict:
        cfg, sec = self.cfg, load_secrets(self.path)
        cams = []
        for c in cfg["cameras"]:
            cams.append({"id": c["id"], "name": c["name"], "ip": c.get("ip", ""), "port": c.get("port", 554),
                         "username": c.get("username", ""), "has_password": bool(c.get("password")),
                         "use_main_stream": bool(c.get("use_main_stream", True)),
                         "manual": bool(c.get("sub_stream")) and not c.get("_auto_url")})
        e = cfg["email"]
        return {
            "setup_mode": bool(setup_needed(cfg)), "missing": setup_needed(cfg),
            "web": {"username": cfg["web"]["username"], "has_password": bool(cfg["web"]["password"]),
                    "public_url": cfg["web"].get("public_url", "")},
            "cameras": cams,
            "smtp": {"username": e.get("username", ""), "has_password": bool(e.get("password")),
                     "to": ", ".join(e.get("to_addrs") or []), "host": e["smtp_host"], "port": e["smtp_port"],
                     "security": e["security"]},
            "cloudflare": {"account_id": cfg["llm"].get("cloudflare_account_id", ""),
                           "has_token": bool(cfg["llm"].get("cloudflare_api_token")),
                           "has_gemini": bool(cfg["llm"].get("gemini_api_key")),
                           "provider": cfg["llm"]["provider"]},
            "has_secrets_file": bool(sec),
        }

    # ------------------------------------------------------------------ tesztek
    def _cam_secret(self, d: dict) -> tuple[str, str]:
        user, pw = str(d.get("username") or ""), str(d.get("password") or "")
        if not pw and d.get("id"):
            old = next((c for c in self.cfg["cameras"] if c["id"] == d["id"]), None)
            if old and old.get("username") == user:
                pw = old.get("password", "")
        return user, pw

    def test_camera(self, d: dict) -> dict:
        import av
        ip = str(d.get("ip") or "").strip()
        if not IP_RE.match(ip):
            return {"ok": False, "error": "Érvénytelen IP-cím vagy gépnév."}
        user, pw = self._cam_secret(d)
        cam = {"ip": ip, "port": int(d.get("port") or 554), "username": user, "password": pw}
        res = {"ok": False}
        try:
            c = av.open(_rtsp(cam, "stream2"), options={"rtsp_transport": "tcp", "timeout": "8000000"},
                        timeout=(10.0, 10.0))
            try:
                frame = None
                t0 = time.time()
                for fr in c.decode(video=0):
                    frame = fr.to_ndarray(format="bgr24")
                    break
                if frame is None or time.time() - t0 > 20:
                    raise RuntimeError("nem érkezett képkocka")
            finally:
                c.close()
            h, w = frame.shape[:2]
            small = cv2.resize(frame, (480, int(480 * h / w)))
            jpg = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 75])[1].tobytes()
            res = {"ok": True, "image": "data:image/jpeg;base64," + base64.b64encode(jpg).decode(),
                   "sub": f"{w}×{h}"}
        except Exception as exc:
            msg = str(exc)
            if "401" in msg or "Unauthorized" in msg:
                msg = "Hibás kamerafiók (felhasználónév/jelszó). A Tapo appban: Kamera → Beállítások → Speciális → Kamerafiók."
            elif "timed out" in msg.lower() or "timeout" in msg.lower() or "No route" in msg or "refused" in msg.lower():
                msg = "A kamera nem érhető el ezen a címen (554-es port). Ellenőrizd az IP-címet, és hogy a kamera be van-e kapcsolva."
            return {"ok": False, "error": msg}
        try:
            c = av.open(_rtsp(cam, "stream1"), options={"rtsp_transport": "tcp", "timeout": "8000000"},
                        timeout=(10.0, 10.0))
            vs = c.streams.video[0]
            res["main"] = f"{vs.codec_context.width}×{vs.codec_context.height}"
            c.close()
        except Exception:
            res["main"] = "nem érhető el (HD-folyam nélkül is működik)"
        return res

    def test_email(self, d: dict) -> dict:
        from .notify import Mailer
        cfg = copy.deepcopy(self.cfg)
        e = cfg["email"]
        e["username"] = str(d.get("smtp_user") or e.get("username") or "").strip()
        e["password"] = str(d.get("smtp_pass") or "").replace(" ", "") or e.get("password", "")
        e["from_addr"] = e["username"]
        e["to_addrs"] = _addrs(d.get("to") or e["username"])
        for k_src, k_dst in (("smtp_host", "smtp_host"), ("smtp_port", "smtp_port"), ("security", "security")):
            if d.get(k_src):
                e[k_dst] = int(d[k_src]) if k_dst == "smtp_port" else d[k_src]
        e["enabled"] = True
        if not (e["username"] and e["password"] and e["to_addrs"]):
            return {"ok": False, "error": "Add meg a feladó címet, az alkalmazásjelszót és a címzettet."}
        m = Mailer(cfg)
        ok = m.send(m.simple_message("Teszt", "Próba-e-mail a Gemini Guard beállító varázslójából. "
                                              "Ha megkaptad, az e-mail beállítás helyes."), retries=1)
        return {"ok": ok, "message": "Teszt-e-mail elküldve – nézd meg a postafiókot (a spam mappát is)." if ok else "",
                "error": "" if ok else "A küldés nem sikerült. Gmailnél alkalmazásjelszó kell (kétlépcsős azonosítás után), nem a normál jelszó."}

    # ------------------------------------------------------------------ mentés
    def save(self, d: dict) -> dict:
        sec = load_secrets(self.path)
        ov = load_overlay(self.path)
        # admin
        w = d.get("web") or {}
        wu, wp = str(w.get("username") or "").strip(), str(w.get("password") or "")
        if not wu:
            return {"ok": False, "error": "Adj meg admin felhasználónevet."}
        if wp:
            if len(wp) < 8:
                return {"ok": False, "error": "Az admin jelszó legalább 8 karakter legyen."}
            sec["web"] = {"username": wu, "password": wp}
        elif (sec.get("web") or {}).get("password") or self.cfg["web"]["password"]:
            sec["web"] = {"username": wu, "password": (sec.get("web") or {}).get("password") or self.cfg["web"]["password"]}
        else:
            return {"ok": False, "error": "Adj meg admin jelszót."}
        if w.get("public_url"):
            ov.setdefault("web", {})["public_url"] = str(w["public_url"]).rstrip("/")
        # kamerák
        cams_in = d.get("cameras") or []
        if not cams_in:
            return {"ok": False, "error": "Adj meg legalább egy kamerát."}
        ov_cams = ov.setdefault("cameras", {})
        sec_cams = sec.setdefault("cameras", {})
        existing = {c["id"] for c in self.cfg["cameras"]} | set(ov_cams)
        used, kept = set(), []
        for i, c in enumerate(cams_in):
            ip = str(c.get("ip") or "").strip()
            if not IP_RE.match(ip):
                return {"ok": False, "error": f"{i + 1}. kamera: érvénytelen IP-cím."}
            cid = str(c.get("id") or "")
            if not cid or cid in used:
                n = 1
                while f"kamera{n}" in existing | used:
                    n += 1
                cid = f"kamera{n}"
            used.add(cid)
            kept.append(cid)
            user, pw = self._cam_secret(dict(c, id=cid))
            if not user or not pw:
                return {"ok": False, "error": f"{i + 1}. kamera: add meg a kamerafiók felhasználónevét és jelszavát."}
            sec_cams[cid] = {"username": user, "password": pw}
            entry = ov_cams.setdefault(cid, {})
            entry.update({"name": str(c.get("name") or f"Kamera {i + 1}").strip()[:40], "ip": ip,
                          "port": int(c.get("port") or 554), "use_main_stream": bool(c.get("use_main_stream", True)),
                          "enabled": True, "order": i})
        for cid in list(existing):
            if cid not in kept:
                ov_cams.setdefault(cid, {})["enabled"] = False
                sec_cams.pop(cid, None)
        # e-mail
        m = d.get("smtp") or {}
        if m.get("username"):
            smtp = sec.get("smtp") or {}
            smtp["username"] = str(m["username"]).strip()
            if m.get("password"):
                smtp["password"] = str(m["password"]).replace(" ", "")
            for k in ("host", "security"):
                if m.get(k):
                    smtp[k] = m[k]
            if m.get("port"):
                smtp["port"] = int(m["port"])
            sec["smtp"] = smtp
            to = _addrs(m.get("to") or smtp["username"])
            bad = [a for a in to if not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", a)]
            if bad:
                return {"ok": False, "error": "Hibás e-mail cím: " + ", ".join(bad)}
            ov.setdefault("email", {})["to_addrs"] = to
            ov["email"]["enabled"] = True
        else:
            ov.setdefault("email", {})["enabled"] = False
        # felhős szövegezés
        cf = d.get("cloudflare") or {}
        if cf.get("skip"):
            ov.setdefault("llm", {})["provider"] = "none"
        elif cf.get("provider") == "gemini":
            old = (sec.get("gemini") or {}).get("api_key") or self.cfg["llm"].get("gemini_api_key") or ""
            key = str(cf.get("gemini_key") or old).strip()
            if not key:
                return {"ok": False, "error": "Add meg a Gemini API-kulcsot, vagy jelöld: kihagyom."}
            sec["gemini"] = {"api_key": key}
            ov.setdefault("llm", {})["provider"] = "gemini"
        elif cf.get("account_id"):
            old = sec.get("cloudflare") or {}
            tok = str(cf.get("api_token") or old.get("api_token") or self.cfg["llm"].get("cloudflare_api_token") or "")
            if not tok:
                return {"ok": False, "error": "Add meg a Cloudflare API-tokent, vagy jelöld: kihagyom."}
            sec["cloudflare"] = {"account_id": str(cf["account_id"]).strip(), "api_token": tok.strip()}
            ov.setdefault("llm", {})["provider"] = "cloudflare"
        # ellenőrzés a teljes konfiguráción, mielőtt bármi fájlba kerül
        new_cfg = load_config(self.path, overlay=ov, secrets=sec)
        miss = setup_needed(new_cfg)
        if miss:
            return {"ok": False, "error": "Még hiányzik: " + ", ".join(miss)}
        save_secrets(self.path, sec)
        save_overlay(self.path, ov)
        log.info("Beállítások mentve: %d kamera", len(new_cfg["cameras"]))
        return {"ok": True, "message": "Mentve. A rendszer újraindul, kb. 1–2 perc múlva elérhető."}


def _addrs(v) -> list[str]:
    if isinstance(v, list):
        return [str(a).strip() for a in v if str(a).strip()]
    return [a.strip() for a in re.split(r"[,;\s]+", str(v or "")) if a.strip()]


def handle_api(logic: SetupLogic, name: str, data: dict, on_saved) -> dict:
    if name == "state":
        return logic.state()
    if name == "test-camera":
        return logic.test_camera(data)
    if name == "test-email":
        return logic.test_email(data)
    if name == "save":
        r = logic.save(data)
        if r.get("ok"):
            threading.Timer(1.5, on_saved).start()
        return r
    return {"ok": False, "error": "Ismeretlen művelet."}


def run_setup_server(cfg: dict, config_path: str) -> int:
    """Beállító mód: csak a varázsló fut. Visszatérés: kilépési kód (3 = újraindítás kell)."""
    logic = SetupLogic(config_path, cfg)
    done = threading.Event()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body: bytes, ctype="application/json; charset=utf-8"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path).path
            if u == "/health":
                self._send(200, b'{"healthy": true, "setup": true}')
            elif u == "/setup":
                self._send(200, SETUP_PAGE.encode(), "text/html; charset=utf-8")
            elif u == "/setup/api/state":
                self._send(200, json.dumps(logic.state(), ensure_ascii=False).encode())
            else:
                self.send_response(302)
                self.send_header("Location", "/setup")
                self.end_headers()

        def do_POST(self):
            host = self.headers.get("Host", "")
            src = self.headers.get("Origin") or self.headers.get("Referer") or ""
            if not host or urlparse(src).netloc != host:
                self._send(403, b'{"ok": false, "error": "Tiltott (idegen eredet)"}')
                return
            n = min(int(self.headers.get("Content-Length") or 0), 100_000)
            try:
                data = json.loads(self.rfile.read(n).decode() or "{}")
            except json.JSONDecodeError:
                data = {}
            name = urlparse(self.path).path.rsplit("/", 1)[-1]
            r = handle_api(logic, name, data, done.set)
            self._send(200 if r.get("ok", True) else 400, json.dumps(r, ensure_ascii=False).encode())

    srv = ThreadingHTTPServer(("0.0.0.0", int(cfg["web"]["port"])), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    log.warning("BEÁLLÍTÓ MÓD – nyisd meg böngészőben: http://<NAS-IP>:%s  (hiányzik: %s)",
                cfg["web"]["port"], ", ".join(setup_needed(cfg)))
    done.wait()
    time.sleep(1.0)
    srv.shutdown()
    return 3


SETUP_PAGE = r"""<!doctype html><html lang="hu"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><link rel="icon" href="data:,">
<title>Gemini Guard · beállítás</title><!--HEAD-->
<style>/*BRAND*/
header{background:var(--deep);border-bottom:1px solid var(--line);padding:14px 18px}
main{max-width:740px;margin:auto;padding:18px 14px 60px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:var(--r);padding:18px 20px;margin:14px 0}
h2{font-size:18px;margin:2px 0 10px;display:flex;align-items:center}
.n{display:inline-flex;align-items:center;justify-content:center;width:26px;height:26px;border-radius:50%;
border:1.5px solid var(--castor);color:var(--castor);font-size:13px;font-weight:600;margin-right:10px;flex:none}
input,select,button{font-size:16px;width:100%}input[type=checkbox]{width:19px;margin-right:8px}
button{width:auto}button.p{width:100%;padding:13px;font-size:16px}
.row{display:flex;gap:12px;flex-wrap:wrap}.row>div{flex:1;min-width:160px}
.cam{border:1px solid var(--line);border-radius:12px;padding:12px;margin:12px 0;background:var(--deep)}
.ok{color:var(--ok);font-weight:600}.bad{color:var(--danger);font-weight:600}
.cam img{width:100%;border-radius:10px;margin-top:8px}details summary{cursor:pointer;color:var(--castor);margin-top:8px}
#msg{position:fixed;left:50%;bottom:18px;transform:translateX(-50%);background:var(--panel2);border:1px solid var(--line);color:var(--ink);
padding:11px 18px;border-radius:12px;display:none;max-width:92%;z-index:9;box-shadow:0 10px 30px #00000066}
</style></head><body><header><!--LOCKUP--></header><main>
<div class="card" id="intro"></div>
<div class="card"><h2><span class="n">1</span>Admin belépés</h2>
<p class="hint">Ezzel lépsz majd be az admin felületre. A jelszó legalább 8 karakter.</p>
<div class="row"><div><label>Felhasználónév</label><input id="wu" autocomplete="username" value="admin"></div>
<div><label>Jelszó</label><input id="wp" type="password" autocomplete="new-password"></div></div></div>
<div class="card"><h2><span class="n">2</span>Kamerák</h2>
<p class="hint">A Tapo appban kameránként: Beállítások → Speciális → <b>Kamerafiók</b> – ez külön felhasználó és jelszó, nem a Tapo-fiókod. Az IP-címet a Tapo appban (Beállítások → Eszközinformáció) vagy a routerben látod; érdemes a routerben fixálni. Akkumulátoros Tapo kamera (pl. C410, C420, C425) nem használható.</p>
<div id="cams"></div><button onclick="addCam()">+ Kamera hozzáadása</button></div>
<div class="card"><h2><span class="n">3</span>E-mail értesítés</h2>
<p class="hint">Gmailhez <b>alkalmazásjelszó</b> kell: Google-fiók → Biztonság → kétlépcsős azonosítás bekapcsolása → „Alkalmazásjelszavak” → új jelszó (16 betű). A normál Gmail-jelszó nem működik.</p>
<div class="row"><div><label>Feladó (Gmail-cím)</label><input id="su" type="email" autocomplete="off"></div>
<div><label>Alkalmazásjelszó</label><input id="sp" type="password" autocomplete="off"></div></div>
<label>Címzett(ek), vesszővel</label><input id="st" placeholder="ha üres, a feladó címre megy">
<details><summary>Nem Gmail? (más SMTP-szolgáltató)</summary><div class="row"><div><label>SMTP-kiszolgáló</label><input id="sh" placeholder="smtp.gmail.com"></div>
<div><label>Port</label><input id="sport" type="number" placeholder="587"></div><div><label>Titkosítás</label><select id="ssec"><option value="starttls">STARTTLS</option><option value="ssl">SSL</option></select></div></div></details>
<p><button onclick="testMail()">Teszt-e-mail küldése</button> <span id="mailRes"></span></p></div>
<div class="card"><h2><span class="n">4</span>Felhős MI (képelemzés és magyar szöveg)</h2>
<p class="hint">Ha megadod, a rendszer felhő módban fut: a NAS csak mozgást figyel és továbbít, az eseményeket az MI értelmezi. Kihagyható – ekkor a NAS elemez helyben, sablonos szöveggel.</p>
<label><input type="checkbox" id="cfskip" onchange="cfToggle()">Kihagyom</label>
<div id="cfrow"><label>Szolgáltató</label><select id="prov" onchange="cfToggle()"><option value="gemini">Google Gemini (fizetős, jobb képértés – havi néhány dollár)</option><option value="cloudflare">Cloudflare Workers AI (ingyenes napi keret)</option></select>
<div id="gemrow"><p class="hint">aistudio.google.com → <b>Get API key</b> → <b>Create API key</b>; a projektnél kapcsold be a számlázást (<b>Set up billing</b>) – a fizetős szinten a Google nem használja az adataidat a termékei fejlesztésére. Napi költségplafon: 0,50 $ (az adminban állítható).</p>
<label>Gemini API-kulcs</label><input id="gk" type="password" autocomplete="off"></div>
<div class="row" id="cfkeys"><div><label>Cloudflare Account ID</label><input id="cfa" autocomplete="off"></div><div><label>Cloudflare API-token</label><input id="cft" type="password" autocomplete="off"></div></div>
<p class="hint" id="cfhint">Cloudflare: dash.cloudflare.com → regisztráció → Account ID a fiók menüjében; API-token: My Profile → API Tokens → Create Token → „Workers AI” sablon.</p></div></div>
<div class="card"><button class="p" onclick="save()">Mentés és indítás</button>
<p class="hint" id="saveHint">Mentés után a rendszer újraindul (kb. 1–2 perc), utána az admin felületen rajzolhatod meg a zónákat.</p></div>
</main><div id="msg"></div>
<script>
const BASE=location.pathname.startsWith("/admin")?"/admin/setup/api":"/setup/api";let S=null,n=0;
const $=id=>document.getElementById(id),esc=s=>String(s??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
function msg(t,bad){const m=$("msg");m.textContent=t;m.style.borderColor=bad?"#F2706F":"#2B3860";m.style.display="block";clearTimeout(m._h);m._h=setTimeout(()=>m.style.display="none",5000)}
async function api(name,body){const r=await fetch(BASE+"/"+name,body===undefined?{}:{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});let j={};try{j=await r.json()}catch(e){}return j}
function camHtml(c,i){return `<div class="cam" data-id="${esc(c.id||"")}"><div class="row"><div><label>Név</label><input class="cn" value="${esc(c.name||("Kamera "+(i+1)))}"></div><div><label>IP-cím</label><input class="ci" inputmode="decimal" value="${esc(c.ip||"")}" placeholder="pl. 192.168.1.50"></div></div>
<div class="row"><div><label>Kamerafiók felhasználónév</label><input class="cu" value="${esc(c.username||"")}" autocomplete="off"></div><div><label>Kamerafiók jelszó</label><input class="cp" type="password" autocomplete="off" placeholder="${c.has_password?"(változatlan)":""}"></div></div>
<label><input type="checkbox" class="ch" ${c.use_main_stream===false?"":"checked"}>2K folyam használata (élesebb kép, arcfelismerés)</label>
<p><button onclick="testCam(this)">Kapcsolat tesztelése</button> <button onclick="this.closest('.cam').remove()">Eltávolítás</button> <span class="cr"></span></p><div class="ct"></div></div>`}
function addCam(c){$("cams").insertAdjacentHTML("beforeend",camHtml(c||{},$("cams").children.length))}
function camData(el){return {id:el.dataset.id,name:el.querySelector(".cn").value,ip:el.querySelector(".ci").value.trim(),username:el.querySelector(".cu").value.trim(),password:el.querySelector(".cp").value,use_main_stream:el.querySelector(".ch").checked}}
async function testCam(b){const el=b.closest(".cam"),r=el.querySelector(".cr");r.className="cr";r.textContent="kapcsolódás… (max. 20 mp)";const j=await api("test-camera",camData(el));
 if(j.ok){r.className="cr ok";r.textContent=`OK – elemző kép ${j.sub}, 2K: ${j.main}`;el.querySelector(".ct").innerHTML=`<img src="${j.image}">`}else{r.className="cr bad";r.textContent=j.error||"Hiba"}}
async function testMail(){$("mailRes").textContent="küldés…";const j=await api("test-email",{smtp_user:$("su").value,smtp_pass:$("sp").value,to:$("st").value,smtp_host:$("sh").value,smtp_port:$("sport").value,security:$("ssec").value});
 $("mailRes").className=j.ok?"ok":"bad";$("mailRes").textContent=j.ok?j.message:(j.error||"Hiba")}
function cfToggle(){const sk=$("cfskip").checked,g=$("prov").value==="gemini";$("cfrow").style.display=sk?"none":"block";$("gemrow").style.display=g?"block":"none";$("cfkeys").style.display=g?"none":"flex";$("cfhint").style.display=g?"none":"block"}
async function save(){const body={web:{username:$("wu").value,password:$("wp").value,public_url:location.origin},cameras:[...document.querySelectorAll(".cam")].map(camData),
 smtp:{username:$("su").value,password:$("sp").value,to:$("st").value,host:$("sh").value,port:$("sport").value,security:$("ssec").value},
 cloudflare:{skip:$("cfskip").checked,provider:$("prov").value,gemini_key:$("gk").value,account_id:$("cfa").value,api_token:$("cft").value}};
 if(!body.cameras.length){msg("Adj meg legalább egy kamerát",1);return}const j=await api("save",body);if(!j.ok){msg(j.error||"Hiba",1);return}
 msg(j.message);$("saveHint").textContent="Újraindulás… ez az oldal magától továbblép.";setTimeout(wait,8000)}
async function wait(){try{const r=await fetch("/health",{cache:"no-store"});const j=await r.json();if(!j.setup){location.href="/admin#zonak";return}}catch(e){}setTimeout(wait,4000)}
async function init(){S=await api("state");$("intro").innerHTML=S.setup_mode?`<h2>Üdv! Néhány adat kell az induláshoz.</h2><p class="hint">Hiányzik: ${esc(S.missing.join(", "))}. A kitöltés kb. 5 perc. A jelszavak csak a NAS-on, a config mappa titkok.yml fájljában tárolódnak.</p>`:`<h2>Fiókok és kamerák</h2><p class="hint">Az üresen hagyott jelszómezők változatlanok maradnak. Mentés után a szolgáltatás újraindul.</p>`;
 if(S.web.username)$("wu").value=S.web.username;if(S.web.has_password)$("wp").placeholder="(változatlan)";
 (S.cameras.length?S.cameras:[{},{}]).forEach(c=>addCam(c));$("su").value=S.smtp.username||"";if(S.smtp.has_password)$("sp").placeholder="(változatlan)";$("st").value=S.smtp.to||"";
 $("cfa").value=S.cloudflare.account_id||"";if(S.cloudflare.has_token)$("cft").placeholder="(változatlan)";if(S.cloudflare.has_gemini)$("gk").placeholder="(változatlan)";$("prov").value=S.cloudflare.provider==="cloudflare"?"cloudflare":"gemini";$("cfskip").checked=S.cloudflare.provider==="none"&&!S.setup_mode;cfToggle()}
init();
</script></body></html>"""

from . import brand as _brand  # noqa: E402
SETUP_PAGE = (SETUP_PAGE.replace("/*BRAND*/", _brand.BASE_CSS).replace("<!--HEAD-->", _brand.HEAD)
              .replace("<!--LOCKUP-->", _brand.lockup("Beállítás")))

