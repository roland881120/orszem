# Gemini Guard – telepítés lépésről lépésre (SSH és parancssor nélkül)

Teljes idő: kb. 30–45 perc, ebből kb. 15 perc várakozás. Minden böngészőből történik.
Kell hozzá: a NAS, a két Tapo kamera, egy számítógép (az 1–2. részhez), és a telefonod.

---

## 1. rész – A kamerák előkészítése (5 perc, Tapo app)

1. Kameránként: **Beállítások → Speciális → Kamerafiók** → hozz létre felhasználónevet és jelszót.
   Ez nem a Tapo-fiókod; a két kamerán lehet ugyanaz.
2. Ugyanitt kapcsold ki a **mozgáskövetést** és a **járőrözést** (a zónák fix látószöget feltételeznek).
3. Jegyezd fel a kamerák IP-címét (Beállítások → Eszközinformáció). Ajánlott a routerben
   „fix IP-t” (DHCP-foglalást) adni nekik, hogy ne változzon.

## 2. rész – A program felrakása a GitHubra (10 perc + 10–20 perc automatikus építés)

A GitHub ingyenesen elkészíti a NAS-ra telepíthető csomagot (Docker-képet). Ezt egyszer kell megcsinálni.

1. **Fiók:** https://github.com → *Sign up* (ingyenes). A felhasználóneved lesz a csomag neve része.
2. **Tároló:** jobb felül **+** → *New repository* → név: `orszem` → **Public** → *Create repository*.
   (A kód nem tartalmaz jelszót vagy személyes adatot; azok csak a NAS-on lesznek.)
3. **Feltöltés:** a megjelenő oldalon kattints az *uploading an existing file* linkre. Bontsd ki
   az `Orszem.zip`-et a gépeden, nyisd meg az `orszem` mappát, jelöld ki **a benne lévő összes
   fájlt és mappát**, és húzd be a böngészőablakba. Lent: *Commit changes*.
4. **Az építő szkript ellenőrzése:** a rejtett `.github` mappát a gépek néha kihagyják.
   Ha a tároló főoldalán nincs `.github` mappa: *Add file → Create new file* → a név mezőbe írd:
   `.github/workflows/kep-epitese.yml` → másold be a zip-ben lévő azonos nevű fájl tartalmát
   (vagy a jelen útmutató végén lévő szöveget) → *Commit changes*.
5. **Építés:** felül *Actions* fül → „Kép építése” → ha nem indult el magától: *Run workflow*.
   Az első építés 10–20 perc. Zöld pipa = kész.
6. **A csomag legyen nyilvános** (különben a NAS nem tudja letölteni): a profilodban
   (jobb felül a képed → *Your profile*) → *Packages* → `orszem` → *Package settings* →
   lent *Change visibility* → **Public** → erősítsd meg a csomag nevével.

## 3. rész – Telepítés a NAS-ra (5 perc + letöltés)

1. QNAP **App Center** → *Container Station* telepítése (ha még nincs).
2. Container Station → bal oldalt **Alkalmazások** (Applications) → **Létrehozás** (Create).
3. Alkalmazás neve: `orszem`. A szövegmezőbe másold be a zip-ben lévő `docker-compose.yml`
   tartalmát, és cseréld ki benne a `SAJAT-GITHUB-NEV` részt a GitHub-felhasználónevedre,
   **csupa kisbetűvel** (pl. `ghcr.io/kovacsjanos/orszem:latest`).
4. *Létrehozás*. A NAS letölti a kb. 0,5–0,7 GB-os csomagot (internetsebességtől függően pár perc),
   és elindítja. Az adatok helye: `/share/Container/orszem` (magától létrejön).

## 4. rész – Beállító varázsló (5 perc, telefonról is)

1. Böngészőben: `http://NAS-IP:8080` (a NAS IP-címét a Qfinderben vagy a routerben látod).
2. A varázsló kéri:
   * **admin felhasználónév és jelszó** – ezzel lépsz majd be;
   * **kamerák:** név, IP-cím, kamerafiók – a *Kapcsolat tesztelése* gomb azonnal mutat egy képet;
   * **e-mail:** Gmail-cím és **alkalmazásjelszó** (Google-fiók → Biztonság → kétlépcsős
     azonosítás → Alkalmazásjelszavak). A *Teszt-e-mail* gombbal kipróbálhatod;
   * **Cloudflare** (magyar szöveges leírás, ingyenes): Account ID + API-token, vagy *Kihagyom*.
3. *Mentés és indítás* → a rendszer újraindul (1–2 perc), és az oldal magától továbblép az
   admin felületre.

## 5. rész – Zónák és ismert személyek (10 perc, admin felület)

* **Kamerák és zónák:** ujjal rajzold a friss képre a kaput, behajtót, udvart; az utcát és a szomszédot
  **kitakarással** zárd ki; grill/kémény köré „Tűzfigyelés kizárva” zóna.
* **Személyek:** a háztartás tagjainak fotói (3–10 db/fő), csak hozzájárulással.
* **Járművek:** saját rendszámok.
* **Értesítések:** címzettek, mikor jöjjön e-mail, napi összefoglaló ideje.

Kész. Innentől a rendszer magától fut, újraindul, takarít, és e-mailben szól, ha egy kamera kiesik.

## 6. rész – Hang és otthon/távol mód (5 perc, opcionális)

**Hangfelismerés:** a Tapo alkalmazásban a kamera beállításainál legyen bekapcsolva a **mikrofon**
(hangrögzítés). A Gemini Guard nem rögzít hangot, csak felismeri a típusát. Ellenőrzés: admin →
Áttekintés / Rendszer → az állapotban a kamerához „hang: … dBFS” sor jelenik meg.

**Otthon/távol mód:**

1. A routerben adj a telefonodnak **fix IP-címet** (DHCP-foglalás), és jegyezd fel.
2. iPhone: Beállítások → Wi-Fi → az otthoni hálózat ⓘ → **Privát Wi-Fi-cím**: „Ki” vagy „Rögzített”
   (ne „Váltakozó”).
3. Admin → **Értesítések** → *Otthon/távol mód*: Bekapcsolva = be, „+ Telefon”, név és IP-cím → Mentés.
4. Néhány perc múlva az állapot „otthon (…)” lesz. Ha „nem megbízható a hálózaton” jelenik meg, a
   hálózat nem teszi lehetővé az érzékelést – ilyenkor a kézi gombok („Most otthon vagyok”) használhatók.

## Mit kell beállítani 1.5-től?

Gyakorlatilag semmit: a varázslóban add meg a Gemini API-kulcsot. Az első napon (9–15 óra között) az MI
értelmezi a helyszínt, az első héten megtanulja a szokásokat. Kézzel csak azt jelöld ki a „Zónák” lapon
kitakarásként, amit ne figyeljen (pl. lengő zászló, fa, szomszéd ablaka). Az MI által rajzolt területek
szaggatott vonallal látszanak; ha valamelyik rossz, rajzold meg kézzel – az felülírja.

## Felhő mód (ajánlott a TS-133-on)

Ha a beállító varázslóban megadtad a Cloudflare adatait, a Gemini Guard magától felhő módban indul: a NAS
csak mozgást figyel és továbbít. Utána admin → **Rendszer** → **MI-elemzés**: írd le röviden a
háztartást (saját autó, háziállat, rendszeres látogatók). Ezt az MI minden döntésnél figyelembe veszi.

## NPU (opcionális, kísérleti)

A rendszer alapból a processzoron fut. Ha ki akarod próbálni a hardveres gyorsítót: Container Station →
az `orszem` alkalmazás → Szerkesztés → az `extra/docker-compose.npu.yml` szövegét illeszd be (a
GitHub-név cseréjével) → Frissítés. Ha a konténer **nem indul el**, a QTS nem adja át az eszközt: tedd
vissza a normál `docker-compose.yml` szövegét, semmi nem sérül. Ha elindul, az admin → Rendszer →
*NPU* kártya mutatja, hogy használja-e.

---

## Frissítés

Ha új verziót töltesz fel a GitHubra, az automatikusan megépül. A NAS-on a Container Station-ben
az `orszem` alkalmazásnál válaszd az újratelepítést/frissítést úgy, hogy a kép újra letöltődjön.
A beállítások és az eseménynapló a `/share/Container/orszem` mappában megmaradnak.

## Ha elakadsz

| Tünet | Teendő |
|---|---|
| A NAS nem tudja letölteni a csomagot („denied”, „unauthorized”) | A GitHub-csomag nem nyilvános (2. rész 6. pont), vagy a név nem csupa kisbetű. |
| Az *Actions* építés piros | Kattints rá, és küldd el a hibaüzenetet. |
| A Container Station nem fogadja el a szöveget | Ellenőrizd, hogy a behúzások szóközök maradtak-e; a `mem_limit`, `cpus` sorok törölhetők, ha a felület ezekre panaszkodik. |
| A kamerateszt hibát ad | „Hibás kamerafiók”: a Tapo appban újra add meg; „nem érhető el”: IP-cím, áram, Wi-Fi. |
| Nem jön teszt-e-mail | Gmailnél csak alkalmazásjelszó működik; nézd meg a spam mappát is. |
| Nincs hangfelismerés | A Tapo appban kapcsold be a kamera mikrofonját; admin → Értesítések → Hangfelismerés: be (újraindítás kell). |
| Túl sok hangjelzés (pl. TV, tűzijáték) | Admin → Értesítések → Hangfelismerés: az adott hang küszöbét emeld (pl. 0,5–0,6) vagy kapcsold ki. |
| Az oldal nem nyílik meg | A konténer fut-e a Container Station-ben; a 8080-as portot más alkalmazás nem foglalja-e. |

## Melléklet: `.github/workflows/kep-epitese.yml`

Ha a feltöltésből kimaradt, ezt a szöveget kell a 2. rész 4. pontjában beilleszteni:

```yaml
# A Gemini Guard Docker-képének automatikus építése (ARM64, a QNAP TS-133-hoz) a GitHub ingyenes
# szolgáltatásával. Minden feltöltés (push) után lefut; kézzel is indítható: Actions → Run workflow.
name: Kép építése

on:
  push:
    branches: [main]
    tags: ["v*"]
  workflow_dispatch:

permissions:
  contents: read
  packages: write

jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Képnév (kisbetűvel)
        run: echo "IMAGE=ghcr.io/${GITHUB_REPOSITORY_OWNER,,}/orszem" >> "$GITHUB_ENV"

      - uses: docker/setup-qemu-action@v3
      - uses: docker/setup-buildx-action@v3

      - uses: docker/login-action@v3
        with:
          registry: ghcr.io
          username: ${{ github.actor }}
          password: ${{ secrets.GITHUB_TOKEN }}

      - name: Címkék
        id: tags
        run: |
          T="${IMAGE}:latest"
          if [[ "$GITHUB_REF" == refs/tags/v* ]]; then T="$T,${IMAGE}:${GITHUB_REF#refs/tags/}"; fi
          echo "tags=$T" >> "$GITHUB_OUTPUT"

      - uses: docker/build-push-action@v6
        with:
          context: .
          platforms: linux/arm64
          push: true
          tags: ${{ steps.tags.outputs.tags }}
          cache-from: type=gha
          cache-to: type=gha,mode=max
```

