# Őrszem – helyi MI-alapú kameraelemző QNAP TS-133-ra

Tapo kamerák (egy vagy több) → Őrszem (detektálás, követés, zónák, arc, rendszám,
eseményértelmezés, tűz/füst, elesés, dulakodás) → magyar szöveg (Cloudflare Workers AI ingyenes
keret, vagy helyi sablon) → e-mail + kereshető napló + admin felület.

Nincs új hardver, előfizetés vagy fizetős API. A Tapo alkalmazás és a kamera SD-kártyás felvétele
változatlanul működik tovább.

**Telepítés: lásd [TELEPITES.md](TELEPITES.md)** – SSH és parancssor nélkül: a GitHub ingyenesen
megépíti a csomagot, a NAS-on a Container Station felületén egy szöveg beillesztésével települ,
a beállítás pedig böngészős varázslóval történik.

## 1.3 újdonságai

* **Hangfelismerés** a kamera mikrofonjából (helyben, YAMNet): füstjelző-sípolás, üvegtörés,
  sikoltás/kiabálás, lövésszerű hang, autóriasztó, kutyaugatás. Hang nem kerül rögzítésre.
  A hang a képi veszélyjelzéseket (dulakodás, tűz) is megerősíti.
* **Otthon/távol mód**: a telefonok Wi-Fi-jelenléte alapján otthon csak a fontos e-mailek jönnek.
* **Két kamera összekötése**: ugyanaz a személy/jármű mindkét kamerán = kapcsolt esemény, egy e-mail.
* **Tanulás a visszajelzésekből**: „Téves riasztás” / „Felesleges” gomb az eseményoldalon; a tanult
  szabályok az admin Rendszer lapján láthatók és törölhetők.
* **Természetes nyelvű keresés**: „tegnapi csomagok”, „fehér autó múlt héten”, „ismeretlen ember éjjel”.
* **Tűzmodell a képben** és **NPU automatikus használata**, ha a konténer eléri (kísérleti:
  `extra/docker-compose.npu.yml`).

## 1.2 újdonságai

* Első indítási **beállító varázsló** (kamerák kapcsolatteszttel, admin jelszó, e-mail teszttel,
  Cloudflare) – a jelszavak a `config/titkok.yml` fájlba kerülnek (jogosultság: 600).
* A kamerákhoz az Őrszem közvetlenül kapcsolódik: **egyetlen konténer**, go2rtc nélkül.
* A **modellek a képbe építve** – a NAS-on nincs külön letöltés.
* Admin felület: **Élőkép** lap és **Fiókok és kamerák** szerkesztése.
* GitHub Actions munkafolyamat az ARM64-es kép automatikus építéséhez.

## Mappaszerkezet

```
orszem/
├─ TELEPITES.md            lépésenkénti telepítési útmutató
├─ docker-compose.yml      ezt kell a Container Station-be beilleszteni
├─ Dockerfile, requirements.txt
├─ .github/workflows/kep-epitese.yml   automatikus képépítés (GitHub)
├─ config/config.yml       haladó paraméterek (a képbe is bekerül alapértékként)
├─ app/orszem/             a Python-szolgáltatás forrása
├─ scripts/
│  ├─ bake_models.py       modellek beépítése a képbe (építéskor fut)
│  ├─ build_extra_models.py tűzmodell és NPU-modell (építéskor, x86-on, opcionális)
│  ├─ npu_probe.sh         NPU-hozzáférés felmérése (haladó, SSH)
│  └─ tuz_modell_colab.py  opcionális tűz/füst YOLO-modell előállítása ingyenes Colabon
├─ extra/                  haladó: helyi építés SSH-n, opcionális go2rtc, NPU-s compose változat
└─ tests/                  szimulált jelenetes tesztek (pytest)
```

A NAS-on (`/share/Container/orszem`):

```
config/  config.yml, beallitasok.yml (admin felület), titkok.yml (varázsló), known_faces/
data/    orszem.db, events/ÉÉÉÉ/HH/NN/<esemény>/ (képek, klip, arcok)
```

## Hasznos parancsok (Container Station → orszem konténer → Terminál, vagy SSH)

```
python -m orszem teszt-email
python -m orszem teszt-llm /data/proba.jpg
python -m orszem benchmark          # detektor ms/kép
python -m orszem arcok              # betöltött ismert arcok
```

## Erőforrás-gazdálkodás

* Az `orszem` konténer: max. 750 MB RAM és 2 CPU-mag, alacsony CPU-prioritás (cpu_shares 512).
  Ha eléri a korlátot, csak a konténer indul újra, a NAS nem.
* Nyugalomban csak mozgásfigyelés fut (2 kép/s, 192×108 px); a neurális háló csak mozgáskor,
  illetve percenként egyszer (parkoló autók ellenőrzése) fut. A tűzfigyelés 4 mp-enként egy kis képen.
* A 2K folyamból csak a kulcsképek dekódolódnak; a klip újrakódolás nélkül íródik.

## Veszélyjelzések – fontos korlátok

* **Tűz/füst:** kiegészítő jelzés, NEM tűzjelző berendezés (nem EN 54 szerinti, nem köthető
  tűzjelző központra), a füstérzékelőt nem helyettesíti.
* **Elesés, dulakodás, fegyver:** állóképekből számolt gyanú, amit a felhős modell ellenőriz;
  téveszthet és kihagyhat, riasztásra való, bizonyításra nem.

## Adatvédelem

Magánszemély kamerája csak a saját ingatlant figyelheti; ha közterület is látszik, a GDPR teljes
körűen alkalmazandó. Használd a kitakarást, az arcfelismerésbe csak hozzájáruló személyeket vegyél
fel, és helyezz ki tájékoztató táblát. A felhőbe csak kitakart arcú/rendszámú képek és névtelenített
tények mennek; teljesen helyi működéshez a varázslóban válaszd: *Kihagyom*.

## Haladó: helyi építés GitHub nélkül

`extra/docker-compose.halado.yml` – SSH-n, a NAS-on építi a képet (5–15 perc), opcionálisan
go2rtc RTSP-újrasugárzóval. A beállítás ugyanúgy a varázslóval történik.

## Tesztek

```
cd app && python -m pytest ../tests -q
```
