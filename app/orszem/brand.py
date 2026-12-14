"""Gemini Guard – név, logó, közös színvilág (admin, eseménynapló, beállító varázsló, levelek).

Színek a Gemini csillagkép két ikercsillagáról:
  Castor – hideg kékesfehér: a normál, aktív állapot és a kezelőelemek színe
  Pollux – narancsos arany: minden, ami figyelmet kér
A piros csak a valódi veszélyé. Az alap éjszakai égbolt-kék, nem fekete.
"""
import base64

NAME = "Gemini Guard"
TAGLINE = "MI-alapú otthonőr"

NIGHT = "#141C33"      # háttér
DEEP = "#0E1528"       # oldalsáv
PANEL = "#1B2545"      # felületek
LINE = "#2B3860"       # elválasztók
CASTOR = "#9DC1FF"     # elsődleges
POLLUX = "#F3B562"     # figyelem
DANGER = "#F2706F"
TEXT = "#E7EBF6"
MUTED = "#95A2C2"

# A jel: a ♊ (Ikrek) jel két oszlopa és ívei, az oszlopok tetején a két csillag (Castor kék, Pollux arany).
MARK_SVG = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" role="img" aria-label="{NAME}">
<rect x="2" y="2" width="60" height="60" rx="16" fill="{PANEL}" stroke="{LINE}" stroke-width="2"/>
<path d="M14 17 Q32 26 50 17" fill="none" stroke="{TEXT}" stroke-width="4" stroke-linecap="round"/>
<path d="M14 49 Q32 40 50 49" fill="none" stroke="{TEXT}" stroke-width="4" stroke-linecap="round"/>
<line x1="24" y1="22" x2="24" y2="44" stroke="{TEXT}" stroke-width="4.5" stroke-linecap="round"/>
<line x1="40" y1="22" x2="40" y2="44" stroke="{TEXT}" stroke-width="4.5" stroke-linecap="round"/>
<path d="M24 6.5 l1.9 4.3 4.3 1.9 -4.3 1.9 -1.9 4.3 -1.9 -4.3 -4.3 -1.9 4.3 -1.9z" fill="{CASTOR}"/>
<path d="M40 6.5 l1.9 4.3 4.3 1.9 -4.3 1.9 -1.9 4.3 -1.9 -4.3 -4.3 -1.9 4.3 -1.9z" fill="{POLLUX}"/>
</svg>"""

FAVICON = "data:image/svg+xml;base64," + base64.b64encode(MARK_SVG.encode()).decode()

# A Sora betűtípus a programmal együtt érkezik (static/, OFL licenc) – a helyi hálón internet nélkül is működik.
FONT_LINK = ("<link rel='preload' href='/static/sora-latin-wght-normal.woff2' as='font' type='font/woff2' crossorigin>")
FONT_FACE = """@font-face{font-family:Sora;font-style:normal;font-weight:100 800;font-display:swap;
src:url(/static/sora-latin-wght-normal.woff2) format('woff2');
unicode-range:U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,U+02C6,U+02DA,U+02DC,U+0304,U+0308,U+0329,U+2000-206F,U+20AC,U+2122,U+2191,U+2193,U+2212,U+2215,U+FEFF,U+FFFD}
@font-face{font-family:Sora;font-style:normal;font-weight:100 800;font-display:swap;
src:url(/static/sora-latin-ext-wght-normal.woff2) format('woff2');
unicode-range:U+0100-02BA,U+02BD-02C5,U+02C7-02CC,U+02CE-02D7,U+02DD-02FF,U+0304,U+0308,U+0329,U+1D00-1DBF,U+1E00-1E9F,U+1EF2-1EFF,U+2020,U+20A0-20AB,U+20AD-20C0,U+2113,U+2C60-2C7F,U+A720-A7FF}
"""

HEAD = (f"<link rel='icon' href='{FAVICON}'><link rel='apple-touch-icon' href='/logo.png'>"
        f"<meta name='theme-color' content='{DEEP}'>{FONT_LINK}")


def lockup(sub: str = "", size: int = 34) -> str:
    """Logó + név (+ opcionális alcím) a fejlécekhez."""
    return (f"<span class='brand'><span class='mark' style='width:{size}px;height:{size}px'>{MARK_SVG}</span>"
            f"<span class='wm'><b>{NAME}</b>{f'<small>{sub}</small>' if sub else ''}</span></span>")


# Közös alap-CSS (változók, tipográfia, űrlapelemek) – az oldalak saját elrendezése erre épül.
BASE_CSS = FONT_FACE + f"""
:root{{color-scheme:dark;--night:{NIGHT};--deep:{DEEP};--panel:{PANEL};--panel2:#212C52;--line:{LINE};--castor:{CASTOR};
--pollux:{POLLUX};--danger:{DANGER};--ok:#7FD6A8;--ink:{TEXT};--mut:{MUTED};--r:14px;--r-s:9px}}
*{{box-sizing:border-box}}html,body{{overflow-x:hidden}}
body{{margin:0;background:var(--night);color:var(--ink);font:15px/1.5 Sora,system-ui,-apple-system,"Segoe UI",sans-serif;
-webkit-font-smoothing:antialiased}}
a{{color:var(--castor)}}a:hover{{color:#C7DAFF}}
h1,h2,h3{{font-weight:600;letter-spacing:-.01em;line-height:1.25}}h2{{font-size:19px;margin:2px 0 12px}}h3{{font-size:15.5px;margin:14px 0 6px}}
.brand{{display:inline-flex;align-items:center;gap:11px;text-decoration:none;color:var(--ink)}}
.brand .mark svg{{width:100%;height:100%;display:block}}.brand .mark{{flex:none}}
.wm{{display:flex;flex-direction:column;line-height:1.1}}.wm b{{font-size:17px;font-weight:700;letter-spacing:-.015em}}
.wm small{{font-size:12px;color:var(--mut);font-weight:400;margin-top:3px}}
label{{display:block;font-size:13px;color:var(--mut);margin:10px 0 4px}}
input,select,textarea,button{{font:inherit;font-size:15px;color:var(--ink);background:var(--deep);border:1px solid var(--line);
border-radius:var(--r-s);padding:9px 11px;max-width:100%}}
input::placeholder,textarea::placeholder{{color:#6E7BA0}}
input:focus,select:focus,textarea:focus{{outline:none;border-color:var(--castor);box-shadow:0 0 0 3px #9DC1FF33}}
button{{background:var(--panel2);cursor:pointer;transition:background .15s,border-color .15s}}
button:hover{{border-color:#4A5B8E;background:#28356180}}
button:focus-visible,a:focus-visible{{outline:2px solid var(--castor);outline-offset:2px}}
button.p{{background:var(--castor);border-color:var(--castor);color:#0F1A33;font-weight:600}}button.p:hover{{background:#B6D1FF}}
button.d{{color:var(--danger);border-color:#5A3346}}button.d:hover{{background:#F2706F1A}}
select option{{background:var(--deep)}}input[type=checkbox]{{width:19px;height:19px;accent-color:var(--castor);vertical-align:middle}}
.hint{{font-size:13px;color:var(--mut);line-height:1.45}}
table{{width:100%;border-collapse:collapse}}td,th{{padding:8px 6px;border-bottom:1px solid var(--line);text-align:left;font-size:14px}}
pre{{white-space:pre-wrap;font-size:12px;background:var(--deep);color:#C9D3EA;padding:12px;border-radius:var(--r-s);
border:1px solid var(--line);max-height:440px;overflow:auto}}
@media (prefers-reduced-motion:reduce){{*{{transition:none!important;animation:none!important}}}}
"""
