<img src="app/orszem/static/logo.png" width="96" alt="Gemini Guard logó">

# Gemini Guard – MI-alapú otthonőr QNAP TS-133-ra

Tapo kamerák → a NAS mozgást figyel és közvetít → a Google Gemini értelmezi az eseményt (képek, rövid
videó, hang, aznapi előzmények, tanult szokások) → magyar nyelvű e-mail + kereshető, kérdezhető napló +
admin felület. Arcfelismerés, helyszín-értelmezés és szokástanulás helyben, a NAS-on.

A belső csomagnév és a Docker-image neve marad `orszem` (`ghcr.io/roland881120/orszem`), így a meglévő
telepítés változtatás nélkül frissíthető.

## 1.10 újdonságai: őrjárat és életvédelmi riasztás

- Őrjárat: 10 percenként (Haladó → Őrjárat) minden kamera aktuális képét megnézi az MI, mozgástól függetlenül:
  a kutya a telken kívül van-e (azonnali levél), nyitva maradt-e a kapu (két ellenőrzés után levél, ha a kutya
  az udvaron van: azonnali), van-e veszély (földön fekvő ember, gyerek egyedül a medencénél stb.). Olcsó modellel.
- A 3-as prioritású (életvédelmi) riasztásokra nem vonatkozik az óránkénti levélkorlát, és a szokások vagy a
  visszajelzések sem tompíthatják őket; ugyanarról legfeljebb percenként egy levél megy.
- Helyszín-értelmezés éjjel is (infrás képből), ha még nincs; az első nappal pontosítja.
- Ha az MI nem válaszol: egyszer újrapróbálja videó nélkül; a helyi tartalék csak ismeretlen személynél jelez,
  minden más csak naplóbejegyzés. Az áttekintés kiírja az MI-hibák számát és az utolsó hibaüzenetet.
- Haladó lap: a program minden beállítása és az MI-utasítások szerkeszthetők a felületen.

## 1.8 újdonságai: Gemini Guard

- Új név, logó (a ♊ Ikrek-jel a két ikercsillaggal, Castor és Pollux) és sötét, modern admin felület,
  eseménynapló és beállító varázsló. Az áttekintés a kamerákat „csillagképként” mutatja, állapot szerinti színnel.
- A betűtípus (Sora, OFL) a programmal együtt érkezik – internet nélkül is működik a helyi hálón.
- Adatvédelmi korlátozások nincsenek beégetve, mind az adminban állítható: az utca automatikus
  kitakarása (alapból ki), arcok kitakarása a felhő előtt (alapból ki), ismeretlen arcok köre
  (mindenhol / csak a telken) és megőrzése (alapból nincs automatikus törlés). Amit nem akarsz
  rögzíteni, azt a „Kamerák és zónák” lapon kézi kitakarással jelöld ki.

## 1.7 újdonságai: arcfelismerés felhő módban (teljesen helyben)

- Arckeresés az állóképeken (HD) és a klip képkockáin (ha személy látszik), személyenként a legjobb arckép.
- Az eseményoldalon megjelennek az arcok („Felvesz” gombbal ismerőssé tehetők).
- Ismeretlen arcok megjegyzése: csak a telken belül (utca, kerítés előtti sáv soha), helyben, csoportosítva
  („ismeretlen #3”), 30 nap után automatikus törlés. Admin → Arcok: névadás egy kattintással vagy törlés.
- Ugyanaz az ismeretlen arc aznap 3. alkalommal → levél. Az MI csak a számlálót kapja, arcot soha.
- Ismerősök: a levélben név szerint, a szokásokat személyenként tanulja.

## 1.6 újdonságai: a Gemini teljes kihasználása

- **Videó + hang:** az állóképek mellé egy rövid klip (SD, ~2 kép/mp, max. 30 mp, arcok kitakarva) és a
  kamera mikrofonjának hangja is megy. Az MI így a mozgást (átmászás, próbálgatás, benézés, elesés) és a
  hangokat (üvegtörés, segélykérés, füstjelző) is érti. A Tapo appban a mikrofon legyen bekapcsolva.
- **Kétlépcsős ellenőrzés:** az olcsó Flash-Lite mindent megnéz; ami levél lenne (vagy veszély/gyanú),
  azt a 3.8 Flash még egyszer önállóan átnézi, és az ő döntése érvényes.
- **Aznapi összefüggések:** az MI látja az aznapi korábbi eseményeket (idő, címke, külső jegyek). Ha
  ugyanaz az idegen többször elhalad/benéz, vagy egy jármű többször megáll: terepszemle → jelzés.
  Helyi védőháló is van: ugyanaz a külső aznap 3. alkalommal → levél.
- **Kiemelés:** a levél első képén keret jelöli, kiről/miről szól az esemény.
- **Kérdezhető napló:** a webes napló keresőjébe kérdést írva („Járt ma futár?”, „Mi volt tegnap este?”)
  az MI az eseménynaplóból válaszol, linkekkel.
- Becsült költség: hívásonként kb. 0,2 cent (Flash-Lite), ellenőrzésenként kb. 1,2 cent (3.8 Flash);
  átlagos forgalomnál havi kb. 5–14 dollár. A napi plafon (alapból 0,50 $) ezt felülről korlátozza.

## 1.5 újdonságai: magától értelmez és tanul

- **Helyszín-értelmezés:** nappal (9–15 óra között), hetente egyszer az MI egy képből maga felismeri a
  telek részeit, a kerítést és kaput, a kerítés előtti keskeny sávot és az utcát. Ebből automatikus zónák
  és utcai kitakarás lesznek. Kézzel csak azt kell kijelölni, amit NE figyeljen (kitakarás) – a kézi rajz
  mindig erősebb.
- **Kerítés:** átmászás (a telekre lépő mozgás a kerítés felől indult) → az MI külön ellenőrzi, prioritás 3.
  A kerítés előtt 12 mp-nél tovább ácsorgó személyről az MI dönti el, hogy befelé figyel-e (gyanús) vagy
  csak elhalad/telefonál (semmi).
- **Szokásfigyelés:** ki, mi, mikor szokott lenni (ismerős arcok, visszatérő szereplők, pl. „kék kombi”,
  „futár”; hétköznap/hétvége, napszak). Megszokott → nincs levél; szokatlan időpont vagy csendes napszakban
  mozgás → fontosabb. Veszélyre és gyanús viselkedésre soha nem hat. Az első 7 nap csak tanulás. Vasárnap
  19 órakor heti összefoglaló e-mail arról, mit tanult.
- **Gemini:** alapmodell `gemini-3.1-flash-lite`, közepes képfelbontás, valós költségszámítás, napi plafon.

## 1.4 újdonsága: felhő mód – a NAS csak közvetít

Ha be van állítva felhős MI (Cloudflare Workers AI ingyenes kerettel, vagy Gemini), a Gemini Guard
automatikusan felhő módban fut:

* a NAS csak olcsó mozgásfigyelést végez a saját területen (zónák), folyamatos neurális háló nélkül;
* mozgáskor néhány kulcsképet gyűjt (2K-ból, ha van), az ismerős arcokat helyben azonosítja;
* a képeket (arcok és rendszámok kitakarva) az MI-nek küldi, ami eldönti, mi történt, mennyire fontos
  és kell-e e-mail; a „Felesleges” jelöléseidet példaként megkapja, és a háztartás leírását is
  (admin → Rendszer → MI-elemzés);
* ha az MI nem elérhető, óvatos helyi tartalék működik.

A helyi mód (admin → Rendszer → MI-elemzés → helyi) továbbra is választható.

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
* A kamerákhoz a Gemini Guard közvetlenül kapcsolódik: **egyetlen konténer**, go2rtc nélkül.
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
