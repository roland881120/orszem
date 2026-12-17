"""Konfiguráció betöltése: YAML + ${KÖRNYEZETI_VÁLTOZÓ} behelyettesítés + alapértékek."""
from __future__ import annotations

import copy
import os
import re
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "timezone": "Europe/Budapest",
    "data_dir": "/data",
    "models_dir": "/app/models",
    "log_level": "INFO",
    "camera": {
        "name": "",
        "ip": "",                      # ha meg van adva, az RTSP-címeket a rendszer építi fel
        "port": 554,
        "username": "",                # kamerafiók (a titkok.yml-ből jön)
        "password": "",
        "stream_main": "stream1",
        "stream_sub": "stream2",
        "sub_stream": "",              # kézi RTSP-cím (felülírja az ip-alapút)
        "main_stream": "",
        "use_main_stream": True,       # HD kulcsképek arc/rendszám felismeréshez + klipek
        "idle_fps": 2.0,               # mozgásfigyelés üresjáratban
        "active_fps": 4.0,             # objektumdetektálás aktivitás közben
        "rtsp_transport": "tcp",
        "stream_down_alert_minutes": 10,
        "scene_check_minutes": 10,     # kamera elmozdulás (PTZ) figyelése
        "onvif": True,                 # a kamera saját jelzései (mozgás, emberfelismerés) ONVIF-en
        "onvif_port": 2020,            # Tapo: 2020
    },
    "clips": {"enabled": True, "pre_seconds": 4, "max_seconds": 90},
    "masks": [],
    "zones": [],
    "motion": {
        "threshold": 25,
        "min_area_ratio": 0.002,
        "global_change_ratio": 0.55,   # e fölött fényváltozás / IR-váltás, nem mozgás
        "hold_seconds": 4.0,
    },
    "detection": {
        "backend": "auto",             # auto (NPU, ha elérhető, különben tflite) | tflite | onnx_yolo | rknn
        "model_path": "/app/models/ssdlite_mobiledet_coco_qat_postprocess.tflite",
        "rknn_model_path": "/app/models/extra/yolov8n_rk3566.rknn",   # a képépítés készíti (ha sikerül)
        "rknn_input_size": 320,
        "labels_path": "/app/models/coco_labels.txt",
        "input_size": 320,             # onnx_yolo / rknn esetén
        "threads": 2,
        "min_score": 0.45,
        "confirm_score": 0.62,
        "confirm_hits": 3,
        "objects": ["person", "car", "truck", "bus", "motorcycle", "bicycle", "dog", "cat"],
        "min_area": {"person": 0.0012, "car": 0.004, "truck": 0.006, "bus": 0.006,
                     "motorcycle": 0.002, "bicycle": 0.0015, "dog": 0.0008, "cat": 0.0006},
        "max_area": 0.6,
        "refresh_seconds": 60,         # parkoló járművek periodikus ellenőrzése
    },
    "tracker": {
        "iou_threshold": 0.25,
        "max_lost_seconds": 4.0,
        "stationary_seconds": 8.0,
        "stationary_motion": 0.015,
        "parked_seconds": 60.0,
    },
    "events": {
        "quiet_seconds": 15,
        "vehicle_settle_seconds": 10,
        "ignore_outside_zones": True,     # ha vannak zónák: a zónákon kívüli forgalom (utca) nem esemény     # állva észlelt jármű ennyi idő után „már ott állt” (nem érkezés)
        "max_duration_seconds": 600,
        "night_hours": [22, 6],
        "snapshot_interval_seconds": 4,
        "max_snapshots": 10,
        "repeat_window_minutes": 30,
        "repeat_count": 3,
        "package_min_area_ratio": 0.08,
        "log_animals": True,
        "priority_rules": {
            "known_person": 0,
            "unknown_person": 2,
            "vehicle_arrival_known": 0,
            "vehicle_arrival_unknown": 2,
            "vehicle_departure": 1,
            "package": 2,
            "loitering": 3,
            "restricted_zone": 3,
            "night_bonus": 1,
            "animal": 0,
            "passing": 0,
            "repeat_pass": 2,
        },
    },
    "faces": {
        "enabled": True,
        "detector_model": "/app/models/face_detection_yunet_2023mar.onnx",
        "recognizer_model": "/app/models/face_recognition_sface_2021dec.onnx",
        "known_dir": "/config/known_faces",
        "threshold": 0.40,
        "min_face_px": 36,
        "score_threshold": 0.8,
        "scan_clip": True,                # felhő mód: a klip minden képkockáján is keres arcot
        "remember_unknown": True,         # ismeretlen arcok csoportosítása (helyben)
        "unknown_scope": "mindenhol",     # mindenhol | telek (csak a saját területen látott arcok)
        "unknown_days": 0,                # automatikus törlés ennyi nap után; 0 = nincs automatikus törlés
    },
    "plates": {
        "enabled": False,                  # kikapcsolva (a csomag nem tartalmazza a rendszámolvasót)
        "detector_model": "yolo-v9-t-384-license-plate-end2end",
        "ocr_model": "cct-xs-v2-global-model",
        "min_confidence": 0.6,
        "max_edit_distance": 1,
        "known": {},
    },
    "llm": {
        "provider": "cloudflare",      # cloudflare | gemini | none
        "cloudflare_account_id": "",
        "cloudflare_api_token": "",
        "model": "@cf/google/gemma-4-26b-a4b-it",
        "fallback_models": ["@cf/meta/llama-4-scout-17b-16e-instruct"],
        "neurons_per_m_input": 9091,
        "neurons_per_m_output": 27273,
        "daily_neuron_budget": 8500,
        "gemini_api_key": "",
        "gemini_model": "gemini-3.1-flash-lite",   # fizetős szint: 0,25 $ / 1M bemenő, 1,50 $ / 1M kimenő token
        "gemini_media_resolution": "MEDIA_RESOLUTION_MEDIUM",   # képenként ~560 token (Gemini 3)
        "gemini_thinking_level": "low",
        "gemini_price_in_per_m": 0.25,
        "gemini_price_out_per_m": 1.50,
        "max_usd_per_day": 0.50,          # napi költségplafon (Gemini) – e fölött másnapig helyi tartalék
        "shadow_model": "",               # teszt: ez a modell is dönt minden eseménynél, de csak naplózásra
        "escalate": True,                 # kétlépcsős döntés: ami levél lenne, azt az erősebb modell is megnézi
        "escalation_model": "gemini-3.8-flash",
        "gemini_prices": {                # USD / 1M token: [bemenet, kimenet] (fizetős szint, 2026. dec.)
            "gemini-3.1-flash-lite": [0.25, 1.50],
            "gemini-3.5-flash-lite": [0.30, 2.50],
            "gemini-2.5-flash-lite": [0.10, 0.40],
            "gemini-3-flash-preview": [0.50, 3.00],
            "gemini-3.8-flash": [1.50, 7.50],     # 2026.12.31-ig akciósan 0,75/3,75 – óvatosan a teljes árral számol
        },
        "max_images": 3,
        "image_max_side": 768,
        "redact_faces": False,            # arcok kitakarása a felhőbe küldött képeken/klipen (admin: MI-szolgáltatás)
        "redact_plates": False,
        "timeout_seconds": 90,
        "max_output_tokens": 8192,        # a válasz + a „gondolkodás” együttes kerete; kevés → csonka JSON
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        "min_priority": 1,
    },
    "email": {
        "enabled": True,
        "smtp_host": "smtp.gmail.com",
        "smtp_port": 587,
        "security": "starttls",        # starttls | ssl | none
        "username": "",
        "password": "",
        "from_addr": "",
        "to_addrs": [],
        "subject_prefix": "Gemini Guard",
        "urgent_gap_seconds": 60,         # 3-as prioritású (életvédelmi) riasztások közti legkisebb szünet azonos kamerán és típusnál
        "urgent_max_per_hour": 3,         # ugyanarról a kameráról/típusról óránként ennyi rendkívüli levél (a többi a naplóban)
        "compact_mail": True,             # levél: 1 fő kép + animáció + nagyítás (a többi kép a naplóban)
        "notify_gate": True,              # aki a kapun be- vagy kimegy: mindig levél (családtag is)
        "startup_mail": True,             # frissítés/újraindulás után rövid levél (verzió, kamerák, MI)
        "min_priority": 2,
        "max_attachments": 4,
        "max_per_hour": 12,
        "cooldown_seconds": 120,
    },
    "hazards": {
        "fire": {
            "enabled": True,
            "backend": "auto",            # auto (modell, ha van) | heuristic | model (YOLO ONNX, smoke/fire)
            "model_path": "/config/fire_smoke.onnx",       # saját modell (elsőbbséget élvez)
            "builtin_model_path": "/app/models/extra/fire_smoke.onnx",   # a képépítés készíti
            "model_labels": ["smoke", "fire"],
            "input_size": 416,
            "model_min_score": 0.35,
            "interval_seconds": 4,
            "confirm_checks": 3,          # ennyi egymást követő ellenőrzésen kell látszania
            "min_area_ratio": 0.0015,
            "min_flicker": 0.25,
            "smoke_heuristic": True,
            "smoke_min_saturation": 25,   # ennél színszegényebb képen (éjjel, szürkület) nincs füst-heurisztika
            "smoke_global_max": 0.20,     # ha a kép ennél nagyobb része változik egyszerre: köd/fényváltás
            "smoke_unverified_notify": False,   # heurisztikus füst megerősítés nélkül: csak napló, nincs e-mail
            "smoke_min_area_ratio": 0.01,
            "cooldown_minutes": 10,
        },
        "behavior": {"fall": True, "fight": True, "weapon": True, "fall_seconds": 6},
        "verify_with_llm": True,          # felhős képi megerősítés a riasztás előtt
        "notify_unverified": False,        # ha nincs ellenőrzés (nincs keret/hálózat): „nem megerősített” riasztás
    },
    "audio": {
        # Hangfelismerés a kamera mikrofonjából (YAMNet, helyben). Hang NEM kerül rögzítésre,
        # csak a felismert hangtípus (pl. „üvegtörés”) és a megbízhatósága.
        "enabled": True,
        "model_path": "/app/models/yamnet.tflite",
        "labels_path": "",                # üres = a csomagba épített AudioSet osztálylista
        "gate_dbfs": -50,                 # ennél halkabb hangra nem fut a modell (CPU-kímélés)
        "hop_seconds": 1.0,
        "threads": 1,
        "events": {
            "smoke_alarm": {"enabled": True, "min_score": 0.30, "hits": 3, "window": 8, "priority": 3, "cooldown_minutes": 10},
            "glass_break": {"enabled": True, "min_score": 0.35, "hits": 1, "window": 2, "priority": 3, "cooldown_minutes": 5},
            "scream": {"enabled": True, "min_score": 0.45, "hits": 2, "window": 5, "priority": 2, "cooldown_minutes": 5},
            "gunshot": {"enabled": True, "min_score": 0.45, "hits": 1, "window": 2, "priority": 3, "cooldown_minutes": 5},
            "car_alarm": {"enabled": True, "min_score": 0.35, "hits": 3, "window": 10, "priority": 2, "cooldown_minutes": 15},
            "dog_bark": {"enabled": True, "min_score": 0.50, "hits": 2, "window": 6, "priority": 0, "cooldown_minutes": 2},
        },
    },
    "presence": {
        # Otthon/távol mód: a háztartás telefonjainak jelenléte a Wi-Fi hálózaton.
        "enabled": False,
        "mode": "auto",                   # auto | home (kézi: otthon) | away (kézi: távol)
        "devices": [],                    # [{name: "Roland iPhone", ip: "192.168.1.23"}]
        "ports": [62078],                 # iPhone (iOS) hálózati szolgáltatásportja
        "interval_seconds": 60,
        "away_after_minutes": 20,         # ennyi ideig nem látott telefon = távol (az iPhone alvás közben ritkán válaszol)
        "home_min_priority": 3,           # otthon csak ettől a prioritástól megy e-mail (veszélyjelzés mindig)
    },
    "linking": {"enabled": True, "window_seconds": 180},   # két kamera eseményeinek összekötése
    "learning": {"enabled": True, "radius": 0.05, "min_marks": 2, "boring_min": 3, "boring_days": 60},
    "analysis": {"mode": "auto"},        # auto (felhő, ha van beállított MI) | cloud | local
    "cloud": {
        # Felhő mód: a NAS csak mozgást figyel és továbbít; az MI dönt (lásd cloud.py)
        "context": "",                    # a háztartás leírása az MI-nek (saját autó, háziállat, postás…)
        "min_motion_checks": 2,           # ennyi egymást követő mozgásos kép indít munkamenetet
        "frame_interval_seconds": 2.5,
        "max_frames": 12,
        "max_images": 4,                  # ennyi kép megy ki eseményenként
        "interim_after_seconds": 20,      # hosszabb eseménynél közbenső elemzés (gyorsabb riasztás)
        "quiet_seconds": 8,
        "max_session_seconds": 90,
        "max_calls_per_day": 400,
        "prefilter": True,                # helyi előszűrés: objektum és nagy mozgás nélkül nem hív MI-t
        "prefilter_min_area": 0.03,
        "prefilter_tiles": True,          # előszűrés csempézve is (távoli, kicsi alak a kapunál)
        "closeups": True,                 # a kicsi, távoli emberről nagyított kivágás is megy az MI-nek
        "night_person_confirm": True,     # éjjel/ködben 2+ prioritású személy-riasztáshoz a helyi detektor is lásson embert (vagy a lámpa kapcsoljon fel)
        "tapo_confirm": True,             # éjjel a Tapo emberfelismerője erősíti meg/cáfolja a személy-riasztást
        "lamp_jump": 25,                  # ennyi világosodás (0–255) = felkapcsolt a mozgásérzékelős lámpa
        "departure_hint": False,          # helyi „a parkoló autó elment” jelzés az MI-nek (megbízhatatlan, alapból ki)
        "fallback_notify": True,          # ha az MI nem elérhető: éjjel személynél értesít
        "perimeter": True,                # kerítés előtti sáv figyelése (ácsorgás, benézés)
        "perimeter_dwell_seconds": 12,    # a kerítés előtti sávban ennyi ideig tartó mozgás = ácsorgás
        "perimeter_gap_seconds": 6,
        "fence_link_seconds": 10,         # telekre lépés ennyin belül a sávbeli mozgás után = „kerítés felől”
        "video": True,                    # rövid klip (SD, ~2 kép/mp) az állóképek mellé – csak Gemininél
        "clip_fps": 2.0,
        "clip_max_seconds": 30,
        "clip_preroll_seconds": 4,
        "audio": True,                    # a kamera hangja a klip mellé (üvegtörés, kiabálás, füstjelző…)
        "day_context": True,              # az aznapi korábbi események az MI-nek (terepszemle felismerése)
        "static_minutes": 20,             # ennyi ideje ugyanott álló jármű (parkoló autó, talicska) nem számít az előszűrésnél
        "static_forget_hours": 6,
        "static_person_hits": 6,          # „személy” ugyanott ennyiszer és …
        "static_person_minutes": 45,      # … ennyi perc alatt → álló tárgy (kút, szék, betonkeverő), nem ember
        "recurrence_alert": 3,            # ugyanaz az idegen ennyiedszerre aznap → jelzés (arc alapján mindig)
        "recurrence_look": False,         # ruha alapján is (alapból KI: télen mindenki sötét kabátban jár)
    },
    "scene": {
        "use_curated": True,              # az alaprajz szerinti (kézzel rajzolt) területek az MI-rajz helyett
        # Helyszín-értelmezés: az MI egy nappali képből maga rajzolja a telek részeit, a kerítést,
        # a kerítés előtti sávot és a közterületet (helyszin.py). A kézi rajz mindig erősebb.
        "enabled": True,
        "refresh_days": 7,
        "retry_hours": 6,
        "mask_street": False,             # az MI által felismert közterület automatikus kitakarása (alapból nem)
    },
    "habits": {
        # Szokásfigyelés (habits.py): megszokott → csendes, szokatlan → éberebb
        "enabled": True,
        "window_days": 28,
        "warmup_days": 7,
        "tolerance_minutes": 60,
        "unusual_window_minutes": 120,
        "routine_min_days": 4,
        "routine_min_share": 0.4,
        "weekly_report": True,
        "report_weekday": 6,              # vasárnap
        "report_hour": 19,
    },
    "search": {"use_llm": True},          # természetes nyelvű keresés: felhős értelmezés, ha a helyi nem elég
    "digest": {"enabled": True, "time": "20:30", "use_llm": True,
               "shifts": ["06:00", "14:00", "22:00"]},   # napszak-jelentések határai (üres → egy napi összefoglaló)
    "storage": {"retention_days": 30, "max_gb": 20, "jpeg_quality": 82},
    "web": {"enabled": True, "port": 8080, "username": "", "password": "", "public_url": ""},
    "resources": {
        "memory_soft_limit_mb": 600,
        "guard": True,                    # memóriavédelem (induláskori tervezés + vészlekapcsolás)
        "reserve_mb": 350,                # ennyi szabad memóriát mindig meghagy a NAS-nak
        "low_watermark_mb": 150,          # ha a NAS szabad memóriája ez alá esik: funkciók lekapcsolása
    },
    "watch": {
        # Őrjárat (orjarat.py): rendszeres ellenőrzés mozgástól függetlenül – kutya kint?, kapu nyitva?, veszély?
        "enabled": True,
        "interval_minutes": 10,           # ellenőrzés ennyi percenként (kameránként egy kép)
        "model": "gemini-3.1-flash-lite", # olcsó modell elég hozzá
        "cameras": [],                    # üres = minden kamera; különben kameranevek vagy azonosítók listája
        "gate_alert_checks": 2,           # ennyi egymást követő ellenőrzésen nyitott kapu → levél
        "repeat_minutes": 15,             # ugyanarról a riasztásról legfeljebb ennyi percenként
    },
    # a tulajdonos saját helyszínleírása (az alaprajz alapján) – minden MI-elemzés, őrjárat és helyszín-értelmezés megkapja
    "helyszin_kezi": {
        "telek": 'Hosszú, keskeny telek, a rövid (délkeleti) oldala a Szent István útra néz. Körben saját kerítés. Az autós kapu és mellette a gyalogkapu a telek déli sarkán, az utcai oldalon van. A ház a telek utca felőli felén áll; a délnyugati hosszanti oldalon betonos beálló/járda fut a kaputól a hátsó udvarig (itt járnak be és ki autóval is). Hátul kert, melléképületek, üvegtetős rész. A kutya a telken belül szabadon mozog; ha a kapun vagy a kerítésen túl, az utcán látszik, az kiszökés.',
        "Utcafront": 'A kamera a ház utca felőli sarkán van, az előkertre és az utcára néz. SAJÁT terület: a kavicsos előkert (itt parkol a kék kombi), a kép jobb oldalán a ház melletti betonjárda és a kukák, a kép jobb felső részén a sötétkék autós kapu és a gyalogkapu. A SAJÁT kerítés a zöld drótháló a kép felső harmadában. Közvetlenül mögötte keskeny járda, majd a Szent István út úttestje, parkoló autókkal. Az út TÚLOLDALÁN lévő járda, a barna/vörös kerítés és a fák már NEM a mieink – ami ott történik, az utcai esemény. A kukák és a ház melletti járda a telken BELÜL van.',
        "Udvar": 'A kamera a hátsó udvarban van, és a ház, vagyis az utca felé néz. Középen a kerek medence, mögötte a ház terasza és bejárata. A kép jobb oldalán a betonos beálló/járda a kapuig fut: itt áll be és ki a család autóval (pl. a piros autó) – saját terület, a ki-beállás családi mozgás. Bal oldalon a barna fakerítés a szomszéd felé, mögötte a napelemes szomszéd ház – az nem a miénk. Jobb szélen a drótkerítésen túli épület a másik szomszéd. A teraszon lévő kút/szivattyú, a betonkeverő, a talicska, a hordó/víztartály és a székek tárgyak, nem emberek vagy járművek. A kép jobb felső sarkában, a beálló túlsó végén a kapu és mögötte az utca/szomszéd látszik: az ott elhaladó, induló vagy fékező autó NEM a mi autónk. A mi autónk (piros) a kép jobb alsó részén, a beálló elején áll – ha a képeken végig ott van, akkor NEM ment el.',
    },
    # a tulajdonos kézzel rajzolt területei az alaprajz alapján (az MI-rajz helyett; kézi zóna felülírja)
    "zonak_kezi": {"Utcafront": {"teruletek": [{"tipus": "kocsibeallo", "nev": "Kavicsos előkert", "poligon": [[85, 700], [150, 630], [200, 600], [300, 545], [400, 470], [500, 395], [620, 345], [780, 345], [930, 430], [900, 560], [860, 760], [820, 1000], [150, 1000], [85, 880]]}, {"tipus": "bejarat", "nev": "Járda, kukák, kapu belül", "poligon": [[610, 300], [650, 240], [720, 200], [830, 195], [880, 240], [960, 330], [960, 440], [930, 430], [780, 345], [620, 345]]}, {"tipus": "kerites", "nev": "Saját kerítés lába", "poligon": [[70, 560], [200, 500], [300, 455], [400, 380], [500, 322], [610, 270], [650, 215], [720, 175], [830, 175], [830, 195], [720, 200], [650, 240], [610, 300], [500, 352], [400, 412], [300, 485], [200, 532], [70, 592]]}, {"tipus": "kerites_elott", "nev": "Sáv a kerítés előtt", "poligon": [[70, 560], [200, 500], [300, 455], [400, 380], [500, 322], [610, 270], [650, 215], [720, 175], [830, 175], [830, 145], [715, 145], [630, 195], [595, 240], [495, 292], [395, 348], [295, 423], [195, 468], [70, 527]]}, {"tipus": "utca", "nev": "Szent István út és túloldal", "poligon": [[0, 0], [1000, 0], [1000, 70], [880, 70], [835, 100], [830, 145], [715, 145], [630, 195], [595, 240], [495, 292], [395, 348], [295, 423], [195, 468], [70, 527], [0, 540]]}]}, "Udvar": {"teruletek": [{"tipus": "udvar", "nev": "Udvar és medence", "poligon": [[0, 560], [50, 520], [200, 470], [300, 440], [420, 430], [650, 440], [700, 520], [760, 560], [850, 1000], [0, 1000]]}, {"tipus": "bejarat", "nev": "Terasz és bejárat", "poligon": [[250, 370], [300, 330], [430, 320], [440, 180], [680, 170], [690, 330], [810, 330], [800, 440], [700, 520], [650, 440], [420, 430], [300, 440]]}, {"tipus": "kocsibeallo", "nev": "Betonos beálló a kapuig", "poligon": [[700, 520], [800, 440], [810, 330], [820, 290], [860, 290], [1000, 600], [1000, 1000], [850, 1000], [760, 560]]}, {"tipus": "kerites", "nev": "Fakerítés (szomszéd felé)", "poligon": [[0, 240], [300, 190], [300, 420], [200, 470], [50, 520], [0, 540]]}, {"tipus": "kerites", "nev": "Drótkerítés (jobb oldal)", "poligon": [[820, 200], [870, 210], [1000, 420], [1000, 600], [860, 290], [820, 290]]}, {"tipus": "szomszed", "nev": "Szomszéd házak", "poligon": [[0, 0], [290, 0], [290, 190], [0, 240]]}, {"tipus": "szomszed", "nev": "Jobb oldali szomszéd", "poligon": [[920, 100], [1000, 100], [1000, 420], [930, 320]]}]}},
    "prompts": {
        # Az MI-nek szóló utasítások. Üres = a beépített szöveg (admin → Haladó → MI-utasítások).
        "esemeny": "",
        "helyszin": "",
        "kerdes": "",
        "orjarat": "",
    },
}

_ENV_RE = re.compile(r"\$\{([A-Z0-9_]+)(?::-([^}]*))?\}")


def _subst(value: Any) -> Any:
    if isinstance(value, str):
        return _ENV_RE.sub(lambda m: os.environ.get(m.group(1), m.group(2) or ""), value)
    if isinstance(value, list):
        return [_subst(v) for v in value]
    if isinstance(value, dict):
        return {k: _subst(v) for k, v in value.items()}
    return value


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k not in ("known",):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


OVERLAY_NAME = "beallitasok.yml"
OVERLAY_HEADER = ("# Ezt a fájlt a Gemini Guard admin felülete írja. A config.yml értékeit írja felül.\n"
                  "# Kézzel is szerkeszthető, de a felület mentéskor újraírja.\n")
# az admin felületről állítható szekciók és kulcsok (minden más csak config.yml-ben)
OVERLAY_ALLOWED = {
    "email": {"to_addrs", "min_priority", "max_per_hour", "cooldown_seconds", "subject_prefix", "enabled"},
    "digest": {"enabled", "time", "use_llm", "shifts"},
    "llm": {"provider", "daily_neuron_budget", "min_priority", "redact_faces", "redact_plates", "gemini_model",
            "max_usd_per_day", "escalate", "escalation_model", "shadow_model", "gemini_media_resolution",
            "gemini_thinking_level"},
    "storage": {"retention_days", "max_gb"},
    "events": {"night_hours", "quiet_seconds", "priority_rules"},
    "faces": {"enabled", "threshold", "remember_unknown", "scan_clip", "unknown_scope", "unknown_days"},
    "plates": {"enabled", "min_confidence", "known"},
    "clips": {"enabled", "max_seconds"},
    "hazards": {"fire", "behavior", "verify_with_llm", "notify_unverified"},
    "web": {"public_url"},
    "audio": {"enabled", "events", "gate_dbfs"},
    "presence": {"enabled", "mode", "devices", "away_after_minutes", "home_min_priority"},
    "linking": {"enabled", "window_seconds"},
    "learning": {"enabled"},
    "search": {"use_llm"},
    "analysis": {"mode"},
    "cloud": {"context", "max_calls_per_day", "prefilter", "max_images", "fallback_notify",
              "perimeter_dwell_seconds", "video", "audio", "day_context", "perimeter", "clip_max_seconds", "clip_fps"},
    "scene": {"enabled", "mask_street"},
    "habits": {"enabled", "weekly_report"},
}
CAMERA_OVERLAY_KEYS = {"name", "zones", "masks", "idle_fps", "active_fps", "use_main_stream",
                       "enabled", "ip", "port", "order"}

SECRETS_NAME = "titkok.yml"
SECRETS_HEADER = "# Gemini Guard titkok – a beállító varázsló írja. NE oszd meg. (jogosultság: 600)\n"


def secrets_path(config_path: str) -> str:
    return os.path.join(os.path.dirname(os.path.abspath(config_path)), SECRETS_NAME)


def load_secrets(config_path: str) -> dict:
    p = secrets_path(config_path)
    if not os.path.exists(p):
        return {}
    with open(p, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def save_secrets(config_path: str, sec: dict) -> None:
    p = secrets_path(config_path)
    tmp = p + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(SECRETS_HEADER)
        yaml.safe_dump(sec, fh, allow_unicode=True, sort_keys=False)
    os.replace(tmp, p)
    os.chmod(p, 0o600)


def apply_secrets(cfg: dict, sec: dict) -> None:
    """A titkok (jelszavak, kulcsok) a titkok.yml-ből; a .env/környezeti változók tartaléknak maradnak."""
    w = sec.get("web") or {}
    if w.get("username") and w.get("password"):
        cfg["web"]["username"], cfg["web"]["password"] = w["username"], w["password"]
    m = sec.get("smtp") or {}
    e = cfg["email"]
    for k_src, k_dst in (("host", "smtp_host"), ("port", "smtp_port"), ("security", "security"),
                         ("username", "username"), ("password", "password")):
        if m.get(k_src):
            e[k_dst] = m[k_src]
    if m.get("username") and not e.get("from_addr"):
        e["from_addr"] = m["username"]
    if m.get("to") and not [a for a in e.get("to_addrs") or [] if a]:
        e["to_addrs"] = list(m["to"]) if isinstance(m["to"], list) else [m["to"]]
    cf = sec.get("cloudflare") or {}
    if cf.get("account_id") and cf.get("api_token"):
        cfg["llm"]["cloudflare_account_id"], cfg["llm"]["cloudflare_api_token"] = cf["account_id"], cf["api_token"]
    if (sec.get("gemini") or {}).get("api_key"):
        cfg["llm"]["gemini_api_key"] = sec["gemini"]["api_key"]
    cfg["_camera_secrets"] = sec.get("cameras") or {}


def overlay_path(config_path: str) -> str:
    return os.path.join(os.path.dirname(os.path.abspath(config_path)), OVERLAY_NAME)


def load_overlay(config_path: str) -> dict:
    p = overlay_path(config_path)
    if not os.path.exists(p):
        return {}
    with open(p, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


_ADV_DENY = re.compile(r"password|api_key|token|secret|account_id|username")


def adv_allowed(sec: str, key: str) -> bool:
    """Az admin felületről (Haladó lap) állítható-e: minden beállítás, kivéve a titkokat, a fájlútvonalakat
    és a belépést/portot (ezeket a beállító varázsló kezeli)."""
    if key in OVERLAY_ALLOWED.get(sec, ()):
        return True
    d = DEFAULTS.get(sec)
    if not isinstance(d, dict) or key not in d or sec in ("web", "zonak_kezi"):
        return False
    if _ADV_DENY.search(key):
        return False
    v = d[key]
    return not (isinstance(v, str) and v.startswith("/"))


def defaults_help() -> dict:
    """A DEFAULTS soraihoz írt magyar megjegyzések (szekció → kulcs → szöveg) az admin Haladó lapjához."""
    out: dict = {}
    try:
        src = open(__file__, encoding="utf-8").read()
        body = src[src.index("DEFAULTS"):src.index("\nOVERLAY_NAME")]
    except Exception:
        return out
    sec, pending = None, []
    for line in body.splitlines():
        m = re.match(r'^    "(\w+)":\s*\{', line)
        if m:
            sec, pending = m.group(1), []
            continue
        c = re.match(r"^\s+#\s?(.*)$", line)
        if c and sec:
            pending.append(c.group(1).strip())
            continue
        m = re.match(r'^        "(\w+)":[^#]*?(?:#\s?(.*))?$', line)
        if m and sec:
            txt = (m.group(2) or "").strip() or " ".join(pending)
            if txt:
                out.setdefault(sec, {})[m.group(1)] = txt
            pending = []
        elif line.strip() and not c:
            pending = []
    return out


def clean_overlay(ov: dict) -> dict:
    """Csak az engedélyezett kulcsok maradnak (titkok, útvonalak, belépés nem írható felül innen)."""
    out: dict = {}
    for sec, val in ov.items():
        if sec == "cameras" or not isinstance(val, dict):
            continue
        d = {k: v for k, v in val.items() if adv_allowed(sec, k)}
        if d:
            out[sec] = d
    if isinstance(ov.get("cameras"), dict):
        cams = {}
        for cid, c in ov["cameras"].items():
            if isinstance(c, dict):
                d = {k: v for k, v in c.items() if k in CAMERA_OVERLAY_KEYS}
                if d:
                    cams[str(cid)] = d
        if cams:
            out["cameras"] = cams
    return out


def save_overlay(config_path: str, ov: dict) -> None:
    p = overlay_path(config_path)
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(OVERLAY_HEADER)
        yaml.safe_dump(clean_overlay(ov), fh, allow_unicode=True, sort_keys=False, default_flow_style=None)
    os.replace(tmp, p)


def load_config(path: str, overlay: dict | None = None, secrets: dict | None = None) -> dict:
    """config.yml + alapértékek + titkok.yml + beallitasok.yml (admin felület) felülírásai."""
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    cfg = _merge(DEFAULTS, _subst(raw))
    apply_secrets(cfg, load_secrets(path) if secrets is None else secrets)
    ov = clean_overlay(load_overlay(path) if overlay is None else overlay)
    cams = ov.pop("cameras", {})
    if ov:
        cfg = _merge(cfg, ov)
    # kamerák: a config.yml listája + a varázslóban/adminban felvett újak, az „enabled: false” kimarad
    lst = [dict(c) for c in (cfg.get("cameras") or [])]
    known = {str(c.get("id")) for c in lst}
    for cid, c in cams.items():
        if cid not in known:
            lst.append({"id": cid})
    merged = []
    for c in lst:
        c.update(copy.deepcopy(cams.get(str(c.get("id")), {})))
        if c.get("enabled", True) is False:
            continue
        merged.append(c)
    merged.sort(key=lambda c: c.get("order", 99))
    if merged or cfg.get("cameras"):
        cfg["cameras"] = merged
    if not cfg["web"].get("public_url"):
        cfg["web"]["public_url"] = os.environ.get("ORSZEM_WEB_URL", "")
    validate(cfg)
    cfg["_config_path"] = path
    return cfg


def setup_needed(cfg: dict) -> list[str]:
    """Mi hiányzik az induláshoz? Üres lista = minden megvan."""
    miss = []
    if not cfg["cameras"]:
        miss.append("legalább egy kamera (IP-cím és kamerafiók)")
    if not (cfg["web"]["username"] and cfg["web"]["password"]):
        miss.append("admin felhasználónév és jelszó")
    return miss


def _rtsp(cam: dict, path: str) -> str:
    from urllib.parse import quote
    auth = ""
    if cam.get("username"):
        auth = f"{quote(str(cam['username']), safe='')}:{quote(str(cam.get('password') or ''), safe='')}@"
    return f"rtsp://{auth}{cam['ip']}:{int(cam.get('port') or 554)}/{path}"


def _validate_zones(zones: list, cam: str) -> None:
    names = set()
    for z in zones:
        if "name" not in z or "polygon" not in z:
            raise ValueError(f"[{cam}] Minden zónához kell 'name' és 'polygon'.")
        if z["name"] in names:
            raise ValueError(f"[{cam}] Ismétlődő zónanév: {z['name']}")
        names.add(z["name"])
        if len(z["polygon"]) < 3:
            raise ValueError(f"[{cam}] A(z) {z['name']} zóna poligonja legalább 3 pont legyen.")
        for p in z["polygon"]:
            if not (0 <= p[0] <= 1 and 0 <= p[1] <= 1):
                raise ValueError(f"[{cam}] A(z) {z['name']} zóna koordinátái 0..1 közöttiek legyenek.")
        z.setdefault("title", z["name"])
        z.setdefault("hol", f"a(z) {z['title']} területén")
        z.setdefault("hova", f"a(z) {z['title']} területére")
        z.setdefault("role", "private")   # private | entrance | driveway | package | restricted | fence | perimeter | street | fire_ignore
        if z["role"] == "fire_ignore":
            z["objects"] = []             # csak a tűzfigyelésből zár ki, objektumot nem kezel
        z.setdefault("objects", None)
        z.setdefault("loiter_seconds", 0)
        z.setdefault("face_recognition", z["role"] not in ("street", "perimeter"))
        z.setdefault("plate_recognition", z["role"] in ("driveway", "street", "private"))


# kameránként felülírható globális szekciók
CAMERA_OVERRIDABLE = ("clips", "motion", "events", "tracker")


def validate(cfg: dict) -> None:
    """Egységesíti a kameralistát. Régi formátum (camera + zones + masks) = egy kamera.
    Hiányzó kamera vagy jelszó nem hiba: ilyenkor a rendszer beállító módban indul."""
    base = cfg.setdefault("_camera_defaults", copy.deepcopy(cfg["camera"]))
    cams = cfg.get("cameras")
    if cams is None:
        legacy = cfg["camera"]
        cams = [dict(legacy, zones=cfg.get("zones") or [], masks=cfg.get("masks") or [])] \
            if (legacy.get("sub_stream") or legacy.get("ip")) else []
    secrets = cfg.get("_camera_secrets") or {}
    ids = set()
    out = []
    for i, c in enumerate(cams):
        c = _merge(base, c)
        if not c.get("name"):
            c["name"] = f"Kamera {i + 1}"
        cid = c.get("id") or re.sub(r"[^a-z0-9]+", "_", c["name"].lower()).strip("_") or f"kamera{i + 1}"
        cid = re.sub(r"[^A-Za-z0-9_-]", "_", str(cid))
        if cid in ids:
            raise ValueError(f"Ismétlődő kamera-azonosító: {cid}")
        ids.add(cid)
        c["id"] = cid
        c["zones"] = c.get("zones") or []
        c["masks"] = c.get("masks") or []
        _validate_zones(c["zones"], c["name"])
        cs = secrets.get(cid) or {}
        if cs.get("username"):
            c["username"], c["password"] = cs["username"], cs.get("password", "")
        if c.get("ip"):
            if not c.get("sub_stream") or c.get("_auto_url"):
                c["sub_stream"] = _rtsp(c, c.get("stream_sub") or "stream2")
                c["main_stream"] = _rtsp(c, c.get("stream_main") or "stream1")
                c["_auto_url"] = True
        if not c.get("sub_stream"):
            continue                       # nincs elérhetőség: kimarad, a varázsló pótolja
        out.append(c)
    cfg["cameras"] = out
    # egykamerás kompatibilitás: az első kamera a „camera/zones/masks” kulcsokon is elérhető
    first = out[0] if out else dict(base, zones=[], masks=[], id="kamera1", name="Kamera 1")
    cfg["camera"], cfg["zones"], cfg["masks"] = first, first["zones"], first["masks"]
    cfg["email"]["to_addrs"] = [a for a in (cfg["email"].get("to_addrs") or []) if a]
    if cfg["email"]["enabled"] and not cfg["email"]["to_addrs"] and cfg["email"].get("username"):
        cfg["email"]["to_addrs"] = [cfg["email"]["username"]]
    if cfg["llm"]["provider"] not in ("cloudflare", "gemini", "none"):
        raise ValueError("llm.provider csak cloudflare | gemini | none lehet.")
    if cfg["analysis"].get("mode") not in ("auto", "cloud", "local"):
        raise ValueError("analysis.mode csak auto | cloud | local lehet.")
    cfg["cloud"]["context"] = str(cfg["cloud"].get("context") or "")[:1500]
    p = cfg["presence"]
    if p.get("mode") not in ("auto", "home", "away"):
        raise ValueError("presence.mode csak auto | home | away lehet.")
    devs = []
    for d in p.get("devices") or []:
        if not isinstance(d, dict) or not str(d.get("ip") or "").strip():
            continue
        ip = str(d["ip"]).strip()
        if not re.match(r"^[A-Za-z0-9.:_-]{3,64}$", ip):
            raise ValueError(f"Hibás eszközcím: {ip}")
        devs.append({"name": str(d.get("name") or ip).strip()[:40], "ip": ip})
    p["devices"] = devs


def camera_config(cfg: dict, cam: dict) -> dict:
    """Egy kamera teljes, önálló konfigurációja (globális + kamerára szabott szekciók)."""
    c = dict(cfg)
    c["camera"], c["zones"], c["masks"] = cam, cam["zones"], cam["masks"]
    for key in CAMERA_OVERRIDABLE:
        if isinstance(cam.get(key), dict):
            c[key] = _merge(cfg[key], cam[key])
    return c


def site_lines(cfg: dict, cam_name: str) -> list[str]:
    """A tulajdonos helyszínleírása az adott kamerához (üres, ha nincs)."""
    hk = cfg.get("helyszin_kezi") or {}
    out = []
    if str(hk.get("telek") or "").strip():
        out.append("A telek (a tulajdonos leírása): " + str(hk["telek"]).strip())
    if str(hk.get(cam_name) or "").strip():
        out.append(f"A(z) {cam_name} kamera képe (a tulajdonos leírása – ez a mérvadó): " + str(hk[cam_name]).strip())
    return out
