"""GIF "What goes in, and where" del README: ogni dato che entra nella rete, in che forma e per dove.

In alto i campi veri della finestra di `previsione_vera.py`, una fonte alla volta, lungo i 21 istanti
d'ingresso; in basso lo schema della rete, sempre lo stesso, con accesa la strada della fonte
mostrata. Testi in inglese, come il README.

Uso:
    python scripts/presentazione/gif_ingressi.py --dati datasets/presentazione/previsione_vera.npz
"""

# I testi delle figure restano interi e usano i segni tipografici di per, meno e intervallo.
# ruff: noqa: E501, RUF001
from __future__ import annotations

import math
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np

QUI = Path(__file__).resolve().parent
sys.path.insert(0, str(QUI))
sys.path.insert(0, str(QUI.parents[1] / "src"))

from grafica import (  # noqa: E402
    ACCENTO,
    BORDO,
    GELO,
    GRIGIO_MEDIO,
    LAGO,
    LARICE,
    PANNELLO,
    PRUGNA,
    SFONDO,
    TESTO,
    TESTO_TENUE,
)
from scene_comuni import (  # noqa: E402
    COLORI_COMUNI,
    FORMA_REGIONE,
    INGRESSI,
    LARGHEZZA,
    MARGINE,
    SCADENZE,
    SCALA_NUVOLE,
    SCALA_QUOTE,
    SCALA_T,
    SCALA_VENTO,
    TINTE,
    Dati,
    Fotogramma,
    attese,
    binario,
    dipingi_globo,
    esegui,
    istante,
    legenda_gradi,
    numero,
    ore,
    pagina,
    riquadro_della_regione,
    tavola,
    vista_regionale,
)
from tela import (  # noqa: E402
    BLU,
    CORALLO,
    COSTA_TENUE,
    MARE,
    SEGNATA,
    TERMICA,
    TERRENO,
    TERRENO_TENUE,
    TURCHESE,
    VIOLA,
    Mappa,
    Scala,
    Tela,
    mescola,
    punti,
    rgb,
    ridimensiona,
    tratteggio,
)

from dwf.data.solar import solar_geometry  # noqa: E402

GRAVITA = 9.80665
# fmt: off
CAMPI_GLOBALI = (
    "u250", "v250", "z250", "u500", "v500", "z500", "t500", "u850", "v850", "z850", "t850",
    "msl", "t2m", "tcwv", "u10", "v10",
)
# fmt: on
GIA_REGIONALI = {"z500", "t500", "u850", "v850", "t850", "msl", "t2m", "tcwv", "u10", "v10"}
QUOTE_TERRENO = (150, 300, 500, 800, 1100, 1500, 2000, 2600)

SCALA_MSL = SEGNATA.passo(-27, 27)
SCALA_T500 = TERMICA.passo(-46, -2)
SCALA_Z500 = VIOLA.passo(504, 592)
SCALA_VENTO_10 = SEGNATA(-14, -10, -7, -4, -1.5, 1.5, 4, 7, 10, 14)
SCALA_VENTO_QUOTA = SEGNATA(-30, -20, -13, -7, -2, 2, 7, 13, 20, 30)
SCALA_VENTO_250 = SEGNATA(-60, -45, -30, -15, -5, 5, 15, 30, 45, 60)
SCALA_GETTO = VIOLA.passo(10, 70)

# Nome mostrato, scala, zero e fattore: si dipinge (valore - zero) * fattore.
Aspetto = tuple[str, Scala, float, float]
ANALISI: dict[str, Aspetto] = {
    "t2m": ("temperature 2 m", SCALA_T, 0.0, 1.0),
    "d2m": ("dew point 2 m", SCALA_T, 0.0, 1.0),
    "tcc": ("cloud cover", SCALA_NUVOLE, 0.0, 1.0),
    "msl": ("sea-level press.", SCALA_MSL, 101300.0, 0.01),
    "sp": ("surface pressure", VIOLA(700, 800, 880, 930, 965, 990, 1005, 1020), 0.0, 0.01),
    "sd": ("snow depth", BLU(0.003, 0.01, 0.03, 0.06, 0.1, 0.2, 0.4, 0.8, 2.0), 0.0, 1.0),
    "u10": ("wind W–E 10 m", SCALA_VENTO_10, 0.0, 1.0),
    "v10": ("wind S–N 10 m", SCALA_VENTO_10, 0.0, 1.0),
    "tcwv": ("water vapour", TURCHESE(4, 8, 12, 16, 22, 30, 38, 48), 0.0, 1.0),
    "u850": ("wind W–E 850", SCALA_VENTO_QUOTA, 0.0, 1.0),
    "v850": ("wind S–N 850", SCALA_VENTO_QUOTA, 0.0, 1.0),
    "q850": ("humidity 850", TURCHESE(1, 2, 3, 4, 5.5, 7, 9, 12), 0.0, 1000.0),
    "u700": ("wind W–E 700", SCALA_VENTO_QUOTA, 0.0, 1.0),
    "v700": ("wind S–N 700", SCALA_VENTO_QUOTA, 0.0, 1.0),
    "q700": ("humidity 700", TURCHESE(0.5, 1, 1.5, 2, 3, 4, 5.5, 8), 0.0, 1000.0),
    "t850": ("temperature 850", SCALA_T, 0.0, 1.0),
    "t500": ("temperature 500", SCALA_T500, 0.0, 1.0),
    "z500": ("height 500", SCALA_Z500, 0.0, 0.1 / GRAVITA),
}
GLOBALI: dict[str, Aspetto] = {
    "u250": ("wind W–E 250", SCALA_VENTO_250, 0.0, 1.0),
    "v250": ("wind S–N 250", SCALA_VENTO_250, 0.0, 1.0),
    "z250": ("height 250", VIOLA.passo(930, 1100), 0.0, 0.1 / GRAVITA),
    "z850": ("height 850", VIOLA.passo(116, 160), 0.0, 0.1 / GRAVITA),
    "u500": ("wind W–E 500", SCALA_VENTO_QUOTA, 0.0, 1.0),
    "v500": ("wind S–N 500", SCALA_VENTO_QUOTA, 0.0, 1.0),
    "z500": ("height 500", SCALA_Z500, 0.0, 0.1 / GRAVITA),
    "t500": ("temperature 500", SCALA_T500, 273.15, 1.0),
    "u850": ("wind W–E 850", SCALA_VENTO_QUOTA, 0.0, 1.0),
    "v850": ("wind S–N 850", SCALA_VENTO_QUOTA, 0.0, 1.0),
    "t850": ("temperature 850", SCALA_T, 273.15, 1.0),
    "tcwv": ("water vapour", TURCHESE(4, 8, 14, 20, 28, 36, 46, 56), 0.0, 1.0),
    "u10": ("wind W–E 10 m", SCALA_VENTO_10, 0.0, 1.0),
    "v10": ("wind S–N 10 m", SCALA_VENTO_10, 0.0, 1.0),
    "t2m": ("temperature 2 m", SCALA_T, 273.15, 1.0),
    "msl": ("sea-level pressure", SCALA_MSL, 101300.0, 0.01),
}
# Campi fissi: nome mostrato e se il segno conta (scala centrata sullo zero).
FISSI = {
    "statico_z": ("terrain height", False),
    "statico_lsm": ("land or sea", False),
    "statico_cl": ("lakes", False),
    "statico_cvh": ("tall vegetation", False),
    "statico_cvl": ("low vegetation", False),
    "topografia_topo_slope_ns": ("slope N–S", True),
    "topografia_topo_slope_we": ("slope W–E", True),
    "topografia_topo_tpi_r2": ("peak/dip ±55 km", True),
    "topografia_topo_tpi_r6": ("peak/dip ±165 km", True),
    "topografia_topo_std_r2": ("rough. ±55 km", False),
    "topografia_topo_std_r6": ("rough. ±165 km", False),
    "topografia_topo_relief_r2": ("range ±55 km", False),
    "topografia_topo_relief_r6": ("range ±165 km", False),
    "statico_sdor": ("fine relief: size", False),
    "statico_sdfor": ("fine relief: small", False),
    "statico_slor": ("fine relief: slope", False),
    "statico_anor": ("fine relief: angle", False),
    "statico_isor": ("fine relief: shape", False),
}
SCENE = 9
# Una stazione d'alta quota: latitudine, longitudine, metri.
SANTIS = (47.249, 9.343, 2502.0)


# --------------------------------------------------------------------------- #
# Schema della rete
# --------------------------------------------------------------------------- #

PRIMA_RIGA, PASSO_RIGHE, ALTEZZA_RIGA = 896, 66, 58
TOKEN, BLOCCHI, USCITE = (706, 906), 966, (1534, 1844)
CANALI_REGIONALI = {"analisi": 526, "satelliti": 86, "fissi": 148}
# Gli stessi canali, coi nomi dei gruppi nei metadati della rete.
GRUPPI = {
    "analisi": ("state", "tendency", "correzione_ifs", "provenienza_ifs", "wind_speed"),
    "satelliti": (
        "imerg",
        "imerg_disponibile",
        "nuvole_satellite",
        "nuvole_disponibile",
        "neve_satellite",
    ),
    "fissi": ("static", "topography", "latitude", "longitude", "time", "solar"),
}


def controlla_numeri(dati: Dati) -> None:
    """Ferma il disegno se un numero scritto nella GIF non e' quello dei dati e della rete."""
    gruppi, lato = dati["canali_gruppo"].tolist(), int(dati["lato_patch"])
    regione, inca, globo = dati.terra.shape, dati["inca_quota"].shape, dati["globale"].shape
    fissi = [gruppi.count(gruppo) for gruppo in GRUPPI["fissi"]]
    confronti = {
        "canali regionali": (
            CANALI_REGIONALI,
            {nome: sum(map(gruppi.count, parte)) for nome, parte in GRUPPI.items()},
        ),
        "terreno, posizione, data, sole": (
            (18, 3, 4, 123),
            (fissi[0] + fissi[1], fissi[2] + fissi[3], fissi[4], fissi[5]),
        ),
        "griglie": (((261, 401), (172, 203), (16, 21, 91, 180)), (regione, inca, globo)),
        "stazioni": ((1501, 97), dati["stazioni_token"].shape),
        "canali di INCA e globo": (
            (5 * 21 + 105 + 2, 339),
            (len(dati["norma_inca"]), len(dati["norma_globale"])),
        ),
        "token": (
            (6666, 2193, 1035),
            tuple(math.prod(-(-n // lato) for n in forma) for forma in (regione, inca, globo[2:])),
        ),
        "patch, finestra, numeri per token, blocchi": (
            (4, 8, 256, 4),
            (lato, *(int(dati[k]) for k in ("lato_finestra", "numeri_per_token", "blocchi"))),
        ),
        "mappe in uscita": ((280, 160), tuple(dati["mappe_in_uscita"].tolist())),
        "analisi": ((18, len(ANALISI)), (len(set(dati["canali_variabile"][: 18 * 21])), 18)),
    }
    for nome, (scritto, vero) in confronti.items():
        if scritto != vero:
            raise SystemExit(f"{nome}: nella GIF {scritto}, nei dati {vero}")


def _riga(posto: int) -> tuple[float, float]:
    alto = PRIMA_RIGA + posto * PASSO_RIGHE
    return alto, alto + ALTEZZA_RIGA


def schema(tela: Tela, accese: Sequence[str] = (), canali_accesi: str | None = None) -> None:
    """La rete in una striscia: ingressi, token, blocchi, uscite. `accese` sono le parti in
    evidenza (le griglie, "blocchi", "uscite"): vuota le accende tutte. `canali_accesi` e' una voce
    di `CANALI_REGIONALI`."""

    def viva(nome: str) -> bool:
        return not accese or nome in accese

    def tinta(nome: str) -> str:
        colore = ACCENTO if nome == "uscite" else TINTE[nome]
        return colore if viva(nome) else mescola(colore, PANNELLO, 0.72)

    def inchiostro(nome: str, colore: str = TESTO) -> str:
        return colore if viva(nome) else GRIGIO_MEDIO

    tela.rettangolo((MARGINE, 836, LARGHEZZA - MARGINE, 1172), PANNELLO, BORDO, 1.5, 14)
    for x, scritta in (
        (76, "Input"),
        (TOKEN[0], "Tokens of 256 numbers"),
        (BLOCCHI, "4 blocks, the same weights for all grids"),
        (USCITE[0], "Forecast, 20 lead times at once"),
    ):
        tela.testo(x, 876, scritta, 21, TESTO_TENUE, "semibold")

    ingressi = (
        ("regionale", "Regional grid", "0.25°, 261 × 401 cells", 760, "channels", "4 × 4 cells"),
        ("stazioni", "Weather stations", "1,501 points, no grid", 97, "numbers each", "attention"),
        ("inca", "INCA, eastern Alps", "1 km, 172 × 203 cells", 212, "channels", "4 × 4 cells"),
        ("globale", "Globe", "2°, 91 × 180 cells", 339, "channels", "4 × 4 cells"),
    )
    for posto, (nome, titolo, forma, canali, unita, modo) in enumerate(ingressi):
        alto, basso = _riga(posto)
        velo = 0.9 if viva(nome) else 0.97
        tela.rettangolo((76, alto, 596, basso), mescola(TINTE[nome], PANNELLO, velo), raggio=8)
        tela.rettangolo((76, alto, 83, basso), tinta(nome))
        tela.testo(100, alto + 25, titolo, 25, inchiostro(nome), "semibold")
        tela.testo(100, alto + 49, forma, 20, inchiostro(nome, TESTO_TENUE))
        # Barra lunga quanto i canali; quella regionale divisa per provenienza.
        inizio, scala = 360.0, 220 / 760
        for parte, quanti in (CANALI_REGIONALI if nome == "regionale" else {nome: canali}).items():
            fine = inizio + quanti * scala
            piena = viva(nome) and (canali_accesi in (None, parte) or nome != "regionale")
            colore = TINTE[nome] if piena else mescola(TINTE[nome], PANNELLO, 0.72)
            tela.rettangolo((round(inizio), alto + 9, round(fine) - 2, alto + 25), colore)
            inizio = fine
        tela.testo(360, alto + 49, f"{canali} {unita}", 20, inchiostro(nome, TESTO_TENUE))
        mezzo = (alto + basso) / 2
        tela.freccia((596, mezzo), (TOKEN[0], mezzo), tinta(nome), 4)
        tela.testo(645, mezzo - 10, modo, 18, inchiostro(nome, TESTO_TENUE), ancora="ms")

    token = (
        ("regionale", _riga(0)[0], _riga(1)[1], "6,666 tokens", "1° × 1° each"),
        ("inca", *_riga(2), "2,193 tokens", "4 × 4 km each"),
        ("globale", *_riga(3), "1,035 tokens", "8° × 8° each"),
    )
    for nome, alto, basso, quanti, copre in token:
        accesa = viva(nome) or (nome == "regionale" and viva("stazioni"))
        colore = TINTE[nome] if accesa else mescola(TINTE[nome], PANNELLO, 0.72)
        scuro, tenue = (TESTO, TESTO_TENUE) if accesa else (GRIGIO_MEDIO, GRIGIO_MEDIO)
        tela.rettangolo((TOKEN[0], alto, TOKEN[1], basso), PANNELLO, colore, 3, 8)
        mezzo, centro = (alto + basso) / 2, sum(TOKEN) / 2
        tela.testo(centro, mezzo - 3, quanti, 25, scuro, "semibold", "ms")
        tela.testo(centro, mezzo + 21, copre, 20, tenue, ancora="ms")
        tela.freccia((TOKEN[1], mezzo), (BLOCCHI, mezzo), colore, 4)

    alto, basso = _riga(0)[0], _riga(3)[1]
    mezzo, largo, passo = (alto + basso) / 2, 108, 122
    fondo = TESTO if viva("blocchi") else mescola(TESTO, PANNELLO, 0.72)
    parti = (("near", "8 × 8 tokens"), ("far", "all grids"), ("mix", "MLP"))
    for blocco in range(4):
        x = BLOCCHI + blocco * passo
        tela.rettangolo((x, alto, x + largo, basso), fondo, raggio=8)
        for quota, (prima, seconda) in zip((0.17, 0.5, 0.83), parti, strict=True):
            centro = alto + (basso - alto) * quota
            tela.testo(x + largo / 2, centro - 2, prima, 24, PANNELLO, "semibold", "ms")
            tela.testo(x + largo / 2, centro + 20, seconda, 17, PANNELLO, ancora="ms")
        if blocco < 3:
            tela.freccia((x + largo, mezzo), (x + passo, mezzo), fondo, 3)

    fine = BLOCCHI + 3 * passo + largo
    uscite = (
        (
            _riga(0)[0],
            _riga(1)[1],
            "Region: 280 maps",
            ("temperature, cloud, wind;", "rain and snow as chances"),
        ),
        (*_riga(2), "1 km Alps: 160 maps", ("temperature, dew point, wind",)),
    )
    for alto, basso, titolo, righe in uscite:
        mezzo = (alto + basso) / 2
        tela.freccia((fine, mezzo), (USCITE[0], mezzo), tinta("uscite"), 4)
        tela.rettangolo((USCITE[0], alto, USCITE[1], basso), PANNELLO, tinta("uscite"), 3, 8)
        prima = alto + (25 if len(righe) == 1 else 38)
        tela.testo(USCITE[0] + 18, prima, titolo, 25, inchiostro("uscite"), "semibold")
        for posto, scritta in enumerate(righe):
            y = prima + (24 if len(righe) == 1 else 30) + posto * 26
            tela.testo(USCITE[0] + 18, y, scritta, 20, inchiostro("uscite", TESTO_TENUE))
    y = sum(_riga(3)) / 2 + 7
    tela.testo(USCITE[0], y, "No output for the globe.", 20, inchiostro("uscite", TESTO_TENUE))


def scena(posto: int, titolo: str, sotto: str, *accese: str, canali: str | None = None) -> Tela:
    """Pagina con lo schema gia' disegnato."""
    tela = pagina(posto, SCENE, titolo, sotto)
    schema(tela, accese, canali)
    return tela


# --------------------------------------------------------------------------- #
# Scene
# --------------------------------------------------------------------------- #


def mappa_delle_stazioni(dati: Dati, altezza: int) -> tuple[Mappa, np.ndarray]:
    """Il riquadro delle stazioni e il suo fondo: rilievo schiarito e mare piatto."""
    ovest, est, sud, nord = 5.0, 17.6, 44.5, 55.3
    larghezza = round(altezza * (est - ovest) * np.cos(np.radians(50.0)) / (nord - sud))
    mappa = Mappa(dati.terra, larghezza, altezza, vista=vista_regionale(ovest, est, sud, nord))
    fondo = mappa.campo(dati["statico_z"] / GRAVITA, TERRENO_TENUE(*QUOTE_TERRENO))
    fondo[~mappa.terra] = rgb(MARE)
    return mappa, mappa.con_costa(fondo)


def con_stazioni(
    mappa: Mappa, fondo: np.ndarray, gradi: np.ndarray, token: np.ndarray, raggio: float
) -> np.ndarray:
    """Le stazioni con una temperatura, colorate, sopra una copia del fondo."""
    pixel, presenti = fondo.copy(), np.isfinite(gradi)
    x, y = mappa.posto(token[presenti, 0], token[presenti, 1])
    punti(pixel, x, y, SCALA_T.dipingi(gradi[presenti]), raggio)
    return pixel


def scena_apertura(dati: Dati) -> Iterator[Fotogramma]:
    controlla_numeri(dati)
    tela = scena(
        0,
        "What goes in, and where",
        "Three grids and 1,501 weather stations meet in one network. "
        "No forecast from another model is among them.",
    )
    ultimo, alto, altezza = INGRESSI - 1, 246, 424
    regione = Mappa(dati.terra, round(altezza * FORMA_REGIONE), altezza)
    centro, fondo = mappa_delle_stazioni(dati, altezza)
    globo = Mappa(dati.globo, 412, 206, costa=COSTA_TENUE)
    campi = dati["globale"][:, ultimo]
    dentro = dati["globale_riquadro"].astype(bool)
    fuori = np.where(dentro, np.nan, campi[CAMPI_GLOBALI.index("t2m")] - 273.15)
    mappe = (
        regione.campo(dati["storia_t2m"][ultimo], SCALA_T),
        con_stazioni(centro, fondo, dati["stazioni_t2m"][ultimo], dati["stazioni_token"], 3.0),
        SCALA_T.dipingi(ridimensiona(dati["inca_t2m"][ultimo][::-1], 500, altezza)),
        dipingi_globo(globo, np.hypot(campi[0], campi[1]), SCALA_GETTO),
    )
    titoli = (
        ("regionale", "Regional grid", "analyses, satellites, terrain, sun"),
        ("stazioni", "Weather stations", "what was measured on site"),
        ("inca", "INCA", "a 1 km analysis of the eastern Alps"),
        ("globale", "Globe", "the weather outside the region"),
    )
    larghezze = [pixel.shape[1] for pixel in mappe]
    spazio = (LARGHEZZA - 2 * MARGINE - sum(larghezze)) / 3
    colonne = [round(MARGINE + sum(larghezze[:k]) + k * spazio) for k in range(4)]
    for x, pixel, (nome, titolo, sotto) in zip(colonne, mappe, titoli, strict=True):
        tela.rettangolo((x, 180, x + 14, 202), TINTE[nome])
        tela.testo(x + 26, 201, titolo, 30, TESTO, "semibold")
        tela.testo(x, 233, sotto, 22, TESTO_TENUE)
        tela.incolla(x, alto, pixel)
    x = colonne[3]
    tela.incolla(x, alto + 218, dipingi_globo(globo, fuori, SCALA_T))
    for y in (alto, alto + 218):
        riquadro_della_regione(tela, x, y, globo)
    legenda_gradi(tela, MARGINE, 704)
    tela.testo(colonne[1], 716, "temperature at 2 m, same colours on every map", 22, TESTO_TENUE)
    tela.paragrafo(
        x,
        704,
        "Above, the jet-stream wind. Below, temperature: empty where the regional grid has it.",
        412,
        22,
    )
    ora = dati.quando(ultimo, anno=True)
    tela.testo(
        MARGINE, 796, f"Every map is real: {ora}, the last input time of one forecast.", 24, TESTO
    )
    yield tela, 5000


def scena_analisi(dati: Dati) -> Iterator[Fotogramma]:
    base = scena(
        1,
        "Regional grid: the ECMWF analyses",
        "18 fields every 6 hours for 5 days, their recent changes, wind speed and the usual ECMWF–ERA5 offset: "
        "526 channels.",
        "regionale",
        canali="analisi",
    )
    grande = Mappa(dati.terra, 612, 556)
    piccola = Mappa(dati.terra, 180, 164, costa=COSTA_TENUE)
    storie = {nome: dati[f"ridotta_{nome}"] for nome in ANALISI}
    storia = dati["storia_t2m"]
    base.testo(MARGINE, 190, "temperature 2 m", 25, TESTO, "semibold")
    legenda_gradi(base, MARGINE, 774)
    nota = "500, 700, 850: level in hPa. Wind: ochre from W or S, violet from E or N"
    base.testo(1872, 158, nota, 21, TESTO_TENUE, ancora="rs")
    for posto, attesa in enumerate(attese(INGRESSI, 260, 2200)):
        tela = base.copia()
        istante(tela, 660, 190, dati, posto)
        tela.incolla(MARGINE, 204, grande.campo(storia[posto], SCALA_T))
        riquadri = [
            (nome, piccola.campo((storie[chiave][posto] - zero) * fattore, scala))
            for chiave, (nome, scala, zero, fattore) in ANALISI.items()
        ]
        tavola(tela, 700, 204, 1172, 6, riquadri, passo_righe=196)
        binario(tela, 730, 788, 1112, posto)
        yield tela, attesa


def scena_satelliti(dati: Dati) -> Iterator[Fotogramma]:
    base = scena(
        2,
        "Regional grid: the satellites",
        "Rain, cloud and snow seen from space: 86 channels. "
        "What is late or unseen enters as zero, with a flag that says so.",
        "regionale",
        canali="satelliti",
    )
    mappa = Mappa(dati.terra, 552, 502)
    ignoto = mappa.con_costa(tratteggio(502, 552))
    pioggia, nuvole, (neve, eta) = dati["imerg_mm"], dati["meteosat"], dati["neve"]
    scala_mm = BLU(0.1, 0.5, 1, 2, 4, 7, 12, 20, 30)
    colonne = (48, 684, 1320)
    testi = (
        ("Rain, GPM IMERG", "mm in 6 h, about 15 h late"),
        ("Cloud, Meteosat", "share of the cell, minutes late"),
        ("Snow cover, VIIRS", "last clear view, 2 to 11 days old, with its age"),
    )
    for x, (titolo, sotto) in zip(colonne, testi, strict=True):
        base.testo(x, 184, titolo, 26, TESTO, "semibold")
        base.testo(x, 214, sotto, 22, TESTO_TENUE)
    quote = [(v, f"{100 * v:.0f}") for v in (0.1, 0.5, 0.9)]
    base.legenda(48, 742, 400, scala_mm, [(v, str(v)) for v in (0.1, 1, 4, 12, 30)], "mm")
    base.legenda(684, 742, 400, SCALA_NUVOLE, quote, "%")
    base.legenda(1320, 742, 400, SCALA_QUOTE, quote, "%")
    vista = np.where((dati.terra >= 0.5) & (eta < 1.0), neve, np.nan)
    pixel = mappa.campo(vista, SCALA_QUOTE, vuoto=None)
    pixel[~mappa.terra] = rgb(MARE)
    base.incolla(1320, 226, mappa.con_costa(pixel))
    base.testo(1320, 812, "One picture, not a history.", 22, TESTO_TENUE)
    base.incolla(1642, 795, tratteggio(20, 28), GRIGIO_MEDIO)
    base.testo(1678, 812, "no clear view", 22, TESTO_TENUE)
    non_pubblicati = (INGRESSI - 2, INGRESSI - 1)
    for posto, attesa in enumerate(attese(INGRESSI, 260, 2600)):
        tela = base.copia()
        if posto in non_pubblicati:
            tela.incolla(48, 226, ignoto)
            tela.rettangolo((144, 436, 504, 516), PANNELLO, BORDO, 1.5, 8)
            tela.testo(324, 470, "not published yet", 26, TESTO, "semibold", "ms")
            tela.testo(324, 500, "value 0, flag 0", 22, TESTO_TENUE, ancora="ms")
        else:
            tela.incolla(48, 226, mappa.campo(pioggia[posto], scala_mm))
        tela.incolla(684, 226, mappa.campo(nuvole[posto], SCALA_NUVOLE, vuoto=None))
        for x in colonne[:2]:
            tela.testo(x + 552, 214, ore(posto), 26, TESTO, "semibold", "rs")
            binario(
                tela, x + 10, 808, 532, posto, vuoti=non_pubblicati if x == 48 else (), etichette=()
            )
        yield tela, attesa


def scena_fissi(dati: Dati) -> Iterator[Fotogramma]:
    base = scena(
        3,
        "Regional grid: terrain, position, date and sun",
        "148 channels, never late: 18 terrain, 3 position, 4 date and time, 123 sun. "
        "Only the sun is known 5 days ahead.",
        "regionale",
        canali="fissi",
    )
    piccola = Mappa(dati.terra, 180, 164, costa=COSTA_TENUE)
    terra = dati.terra >= 0.5
    riquadri = []
    for chiave, (nome, con_segno) in FISSI.items():
        campo = dati[chiave]
        if chiave == "statico_z":
            campo, scala = campo / GRAVITA, TERRENO(*QUOTE_TERRENO)
        elif con_segno:
            limite = float(np.percentile(np.abs(campo[terra]), 97))
            scala = SEGNATA.passo(-limite, limite)
        else:
            minimo, massimo = np.percentile(campo[terra], (4, 97))
            scala = TERRENO.passo(minimo + 1e-4, massimo + 2e-4)
        if chiave != "statico_lsm":
            campo = np.where(terra, campo, np.nan)
        riquadri.append((nome, piccola.campo(campo, scala, vuoto=MARE)))
    tavola(base, 700, 204, 1172, 6, riquadri, passo_righe=196)
    nota = "each map on its own scale, dark is high; slopes and peaks: ochre +, violet −"
    base.testo(1872, 158, nota, 21, TESTO_TENUE, ancora="rs")
    base.testo(MARGINE, 190, "height of the sun", 25, TESTO, "semibold")
    quanti, latitudini, longitudini = INGRESSI + SCADENZE, dati["latitudini"], dati["longitudini"]
    scala_sole = CORALLO.passo(0.02, 0.86)
    quarto = Mappa(dati.terra, 299, 271)
    posti = [(48 + colonna * 313, 204 + riga * 285) for riga in range(2) for colonna in range(2)]

    def sole(posto: int) -> np.ndarray:
        _, coseno, _ = solar_geometry(dati.tempi[posto], latitudini, longitudini)
        return quarto.campo(np.where(coseno > 0, coseno, np.nan), scala_sole, vuoto=GRIGIO_MEDIO)

    # Quattro mappe, una per ora UTC: a ogni istante cambia solo quella della sua ora.
    mappe = {dati.tempi[posto].hour // 6: sole(posto) for posto in range(4)}
    etichette = (
        (0, "−120 h"),
        (10, "past: every input"),
        (INGRESSI - 1, "now"),
        (30, "future: only the sun"),
        (quanti - 1, "+120 h"),
    )
    for posto, attesa in enumerate(attese(quanti, 190, 2400)):
        tela = base.copia()
        attiva = dati.tempi[posto].hour // 6
        mappe[attiva] = sole(posto)
        istante(tela, 660, 190, dati, posto)
        for quale, (x, y) in enumerate(posti):
            tela.incolla(x, y, mappe[quale])
            tela.rettangolo((x + 8, y + 8, x + 100, y + 40), PANNELLO, None, raggio=6)
            tela.testo(x + 54, y + 32, f"{6 * quale:02d} UTC", 22, TESTO, "semibold", "ms")
        x, y = posti[attiva]
        colore = LARICE if posto >= INGRESSI else LAGO
        tela.rettangolo((x - 4, y - 4, x + 303, y + 275), None, colore, 5)
        binario(
            tela,
            90,
            788,
            1740,
            posto,
            quanti=quanti,
            etichette=etichette,
            futuro=(INGRESSI, LARICE),
        )
        yield tela, attesa


def scena_stazioni(dati: Dati) -> Iterator[Fotogramma]:
    base = scena(
        4,
        "1,501 weather stations, each at its exact place",
        "One station is one token of 97 numbers. It is never averaged onto the grid: "
        "the regional tokens look it up by attention.",
        "stazioni",
    )
    alto_mappa = 176
    mappa, fondo = mappa_delle_stazioni(dati, 584)
    token, gradi, pioggia = dati["stazioni_token"], dati["stazioni_t2m"], dati["stazioni_mm"]
    quota = token[:, 3] * 1000.0
    distanza = np.hypot(token[:, 6] * 90.0 - SANTIS[0], token[:, 7] * 180.0 - SANTIS[1])
    scelta = int(np.argmin(distanza + np.abs(quota - SANTIS[2]) / 100))
    if abs(quota[scelta] - SANTIS[2]) > 5:
        raise SystemExit("Santis assente dalle stazioni")
    riga, colonna, coseno = (float(valore) for valore in token[scelta, :3])
    in_griglia = dati["storia_t2m"][:, round(riga), round(colonna)]
    x_scelta, y_scelta = (float(valore) for valore in mappa.posto(riga, colonna))
    legenda_gradi(base, MARGINE, 774, 380)

    # A destra i 97 numeri di una stazione, con accanto quello che ne sa la griglia.
    sinistra, x0, x1 = 560, 860, 1846
    passo = (x1 - x0) / (INGRESSI - 1)
    metri = [numero(1000 * float(valore)) for valore in token[scelta, 3:6]]
    base.testo(sinistra, 194, "Säntis, Switzerland: its 97 numbers", 30, TESTO, "semibold")
    for y, quanti, nome, descrizione in (
        (
            236,
            3,
            "where",
            f"row {riga:.1f}, column {colonna:.1f} of the grid, cosine of latitude {coseno:.2f}",
        ),
        (
            274,
            10,
            "what it is",
            f"height {metri[0]} m, grid cell {metri[1]} m, difference +{metri[2]} m, latitude, longitude, "
            "network (one of 5)",
        ),
        (348, 21, "temperature", ""),
        (556, 21, "rain in 6 h", ""),
        (692, 42, "measured?", ""),
    ):
        base.testo(sinistra + 36, y, str(quanti), 26, TESTO, "semibold", "rs")
        base.testo(sinistra + 52, y, nome, 24, TESTO, "semibold")
        base.testo(sinistra + 200, y, descrizione, 22, TESTO_TENUE)
    base.cerchio(x0 + 6, 311, 7, LARICE)
    x = base.testo(x0 + 22, 318, f"the station, {metri[0]} m", 22, TESTO)
    base.linea([(x + 34, 311), (x + 66, 311)], LAGO, 3)
    base.testo(x + 78, 318, f"for comparison, the regional grid there, {metri[1]} m", 22, TESTO)

    def asse(alto: float, basso: float, minimo: float, massimo: float, unita: str) -> None:
        for valore, y in ((massimo, alto), (minimo, basso)):
            base.linea([(x0 - 14, y), (x1 + 14, y)], BORDO, 1.5)
            base.testo(x0 - 26, y + 7, numero(valore), 21, TESTO_TENUE, ancora="rs")
        base.testo(x0 - 26, (alto + basso) / 2 + 7, unita, 21, TESTO_TENUE, ancora="rs")

    alto_t, basso_t, alto_p, basso_p = 340, 500, 540, 634
    tutti = np.concatenate([gradi[:, scelta], in_griglia])
    minimo, massimo = float(np.floor(tutti.min())), float(np.ceil(tutti.max()))
    massimo_mm = max(1.0, float(np.ceil(pioggia[:, scelta].max())))
    asse(alto_t, basso_t, minimo, massimo, "°C")
    asse(alto_p, basso_p, 0.0, massimo_mm, "mm")
    misurati = token[scelta, -2 * INGRESSI :].reshape(2, INGRESSI) > 0
    for quale, (nome, presenti) in enumerate(zip(("temp.", "rain"), misurati, strict=True)):
        y = 674 + quale * 28
        base.testo(x0 - 26, y + 17, nome, 20, TESTO_TENUE, ancora="rs")
        for posto, presente in enumerate(presenti):
            x = x0 + posto * passo
            pieno, bordo = (LARICE, None) if presente else (SFONDO, GRIGIO_MEDIO)
            base.rettangolo((x - 10, y, x + 10, y + 20), pieno, bordo, 2, 3)

    for posto, attesa in enumerate(attese(INGRESSI, 260, 2800)):
        tela = base.copia()
        tela.incolla(MARGINE, alto_mappa, con_stazioni(mappa, fondo, gradi[posto], token, 4.0))
        x, y = MARGINE + x_scelta, alto_mappa + y_scelta
        tela.cerchio(x, y, 14, None, TESTO, 3)
        tela.rettangolo((x - 42, y + 18, x + 42, y + 48), PANNELLO, None, raggio=6)
        tela.testo(x, y + 41, "Säntis", 22, TESTO, "semibold", "ms")
        ascisse = [x0 + k * passo for k in range(posto + 1)]
        for serie, colore in ((in_griglia, LAGO), (gradi[:, scelta], LARICE)):
            quote = (
                basso_t - (serie[: posto + 1] - minimo) / (massimo - minimo) * (basso_t - alto_t)
            ).tolist()
            linea = list(zip(ascisse, quote, strict=True))
            tela.linea(linea, colore, 3)
            for x, y in linea if colore == LARICE else ():
                tela.cerchio(x, y, 7, LARICE, SFONDO, 2)
        for x, caduta in zip(ascisse, pioggia[: posto + 1, scelta].tolist(), strict=True):
            if caduta > 0:
                y = basso_p - caduta / massimo_mm * (basso_p - alto_p)
                tela.rettangolo((x - 14, y, x + 14, basso_p), LARICE)
        binario(tela, x0, 774, x1 - x0, posto, tinta=LARICE)
        yield tela, attesa


def scena_inca(dati: Dati) -> Iterator[Fotogramma]:
    base = scena(
        5,
        "INCA: the eastern Alps at 1 km",
        "The same hours in two grids: at 1 km the valleys appear. "
        "5 fields over time, 105 flags, 2 maps of height: 212 channels.",
        "inca",
    )
    larghezza, altezza = 609, 516
    gradi = dati["inca_t2m"][:, ::-1]
    righe = np.rint(dati["inca_righe"]).astype(int)[::-1]
    colonne = np.rint(dati["inca_colonne"]).astype(int)[::-1]
    regionale = dati["storia_t2m"][:, righe, colonne]
    quota = dati["inca_quota"][::-1]
    scarto = quota - (dati["statico_z"] / GRAVITA)[righe, colonne]
    base.testo(48, 190, "temperature 2 m, 1 km", 25, TESTO, "semibold")
    base.testo(690, 190, "the same on the regional grid, 0.25°", 25, TESTO, "semibold")
    legenda_gradi(base, MARGINE, 752)

    def ridotto(campo: np.ndarray, scala: Scala) -> np.ndarray:
        return scala.dipingi(ridimensiona(campo, 201, 170))

    venti = SEGNATA(-8, -5, -3, -1.5, -0.5, 0.5, 1.5, 3, 5, 8)
    radiazione = dati["inca_gl"][:, ::-1]
    serie = (
        ("dew point 2 m", dati["inca_td2m"][:, ::-1], SCALA_T),
        ("solar radiation", radiazione, CORALLO(20, 80, 150, 230, 320, 420, 530, 660)),
        ("wind W–E 10 m", dati["inca_u10"][:, ::-1], venti),
        ("wind S–N 10 m", dati["inca_v10"][:, ::-1], venti),
    )
    fissi = (
        ("height, 1 km", ridotto(quota, TERRENO(200, 500, 800, 1100, 1450, 1800, 2200, 2700))),
        (
            "minus grid height",
            ridotto(scarto, SEGNATA(-1200, -800, -500, -250, -80, 80, 250, 500, 800, 1200)),
        ),
    )
    for posto, attesa in enumerate(attese(INGRESSI, 260, 2400)):
        tela = base.copia()
        istante(tela, 48 + larghezza, 190, dati, posto)
        for x, campo in ((48, gradi), (690, regionale)):
            pixel = SCALA_T.dipingi(ridimensiona(campo[posto], larghezza, altezza, celle=True))
            tela.incolla(x, 204, pixel)
        riquadri = [(nome, ridotto(campo[posto], scala)) for nome, campo, scala in serie]
        tavola(tela, 1404, 204, 468, 2, [*riquadri, *fissi], passo_righe=206)
        if radiazione[posto].max() < 1:
            tela.testo(1771, 296, "night", 22, TESTO_TENUE, ancora="ms")
        binario(tela, 720, 772, 549, posto, tinta=GELO)
        yield tela, attesa


def scena_globale(dati: Dati) -> Iterator[Fotogramma]:
    base = scena(
        6,
        "The rest of the world at 2°",
        "16 fields show what is about to enter the region: 339 channels. "
        "In the box, what the regional grid already has is set to zero.",
        "globale",
    )
    grande = Mappa(dati.globo, 900, 450)
    piccola = Mappa(dati.globo, 206, 103, costa=COSTA_TENUE)
    campi, dentro = dati["globale"], dati["globale_riquadro"].astype(bool)
    base.testo(48, 190, "wind speed at 250 hPa: the jet streams", 25, TESTO, "semibold")
    base.legenda(48, 676, 420, SCALA_GETTO, [(v, str(v)) for v in (10, 30, 50, 70)], "m/s")
    base.testo(
        1872, 158, "250 to 850: level in hPa. White box: set to zero", 21, TESTO_TENUE, ancora="rs"
    )
    # Un istante ogni due: con tutti il file supera i 10 MB e GitHub non lo serve piu' come immagine.
    istanti = range(0, INGRESSI, 2)
    for posto, attesa in zip(istanti, attese(len(istanti), 520, 2400), strict=True):
        tela = base.copia()
        istante(tela, 948, 190, dati, posto)
        getto = np.hypot(campi[0, posto], campi[1, posto])
        tela.incolla(48, 204, dipingi_globo(grande, getto, SCALA_GETTO))
        riquadro_della_regione(tela, 48, 204, grande)
        riquadri = []
        for chiave, (nome, scala, zero, fattore) in GLOBALI.items():
            valori = (campi[CAMPI_GLOBALI.index(chiave), posto] - zero) * fattore
            if chiave in GIA_REGIONALI:
                valori = np.where(dentro, np.nan, valori)
            riquadri.append((nome, dipingi_globo(piccola, valori, scala)))
        tavola(tela, 1000, 204, 872, 4, riquadri, passo_righe=142)
        binario(tela, 78, 776, 840, posto, tinta=PRUGNA)
        yield tela, attesa


def scena_token(dati: Dati) -> Iterator[Fotogramma]:
    base = scena(
        7,
        "From grids to tokens",
        "Each patch of 4 × 4 cells, with all its channels and all its times, becomes one token of 256 numbers.",
        "regionale",
        "inca",
        "globale",
    )
    ultimo, x0, y0, altezza = INGRESSI - 1, MARGINE, 176, 584
    ovest, est, sud, nord = -8.0, 24.0, 38.0, 58.0
    larghezza = round(altezza * (est - ovest) * np.cos(np.radians(48.0)) / (nord - sud))
    europa = Mappa(dati.terra, larghezza, altezza, vista=vista_regionale(ovest, est, sud, nord))
    pixel = europa.campo(dati["storia_t2m"][ultimo], SCALA_T)

    def su_mappa(lat: float, lon: float) -> tuple[float, float]:
        return x0 + (lon - ovest) / (est - ovest) * larghezza, y0 + (nord - lat) / (
            nord - sud
        ) * altezza

    def maglia(
        tela: Tela, primo_nord: float, primo_ovest: float, lato: float, colore: str, filo: float
    ) -> None:
        for lat in np.arange(primo_nord, sud, -lato):
            if lat < nord:
                tela.linea([su_mappa(lat, ovest), su_mappa(lat, est)], colore, filo)
        for lon in np.arange(primo_ovest, est, lato):
            if lon > ovest:
                tela.linea([su_mappa(nord, lon), su_mappa(sud, lon)], colore, filo)

    righe, colonne = dati["inca_righe"], dati["inca_colonne"]
    angolo = su_mappa(75 - 0.25 * float(righe.min()), 0.25 * float(colonne.min()) - 40)
    opposto = su_mappa(75 - 0.25 * float(righe.max()), 0.25 * float(colonne.max()) - 40)
    x_inca, y_inca, lato_token = 768, 204, 12
    inca = SCALA_T.dipingi(ridimensiona(dati["inca_t2m"][ultimo][::-1], 609, 516, celle=True))
    reticolo = mescola(GELO, PANNELLO, 0.2)
    voci = (
        (
            "globale",
            "Globe: 8° × 8°",
            "16 cells × 339 channels → 256",
            "1,035 tokens for the planet",
        ),
        (
            "regionale",
            "Region: 1° × 1°",
            "16 cells × 760 channels → 256",
            "6,666 tokens, 40° W to 60° E",
        ),
        ("inca", "INCA: 4 × 4 km", "16 cells × 212 channels → 256", "2,193 tokens in the blue box"),
    )
    for passo, attesa in enumerate((1700, 1700, 4600)):
        tela = base.copia()
        tela.incolla(x0, y0, pixel)
        # I confini cadono a meta' fra i nodi: 91 N e 181 O a 2 gradi, 75,125 N e 40,125 O a 0,25.
        if passo >= 1:
            maglia(tela, 75.125, -40.125, 1.0, LAGO, 1)
        maglia(tela, 91.0, -181.0, 8.0, PRUGNA, 4)
        if passo >= 2:
            tela.rettangolo((*angolo, *opposto), None, GELO, 4)
            tela.linea([(opposto[0], angolo[1]), (x_inca, y_inca)], GELO, 2)
            tela.linea([opposto, (x_inca, y_inca + 516)], GELO, 2)
            tela.incolla(x_inca, y_inca, inca)
            for k in range(1, 43):
                y = y_inca + 516 - k * lato_token
                tela.linea([(x_inca, y), (x_inca + 608, y)], reticolo, 1)
            for k in range(1, 51):
                x = x_inca + k * lato_token
                tela.linea([(x, y_inca), (x, y_inca + 515)], reticolo, 1)
            tela.testo(
                x_inca, y_inca - 14, "inside the blue box, INCA at 1 km", 25, TESTO, "semibold"
            )
        for posto, (nome, titolo, conto, quanti) in enumerate(voci[: passo + 1]):
            y = 250 + posto * 164
            tela.rettangolo((1430, y - 22, 1444, y), TINTE[nome])
            tela.testo(1456, y, titolo, 30, TESTO, "semibold")
            tela.testo(1430, y + 38, conto, 24, TESTO_TENUE)
            tela.testo(1430, y + 72, quanti, 24, TESTO_TENUE)
        yield tela, attesa


def scena_uscite(dati: Dati) -> Iterator[Fotogramma]:
    base = scena(
        8,
        "What comes out",
        "One pass gives all 20 lead times, from +6 to +120 hours. "
        "Nothing is rolled forward, so no error is fed back in.",
        "blocchi",
        "uscite",
    )
    mappa = Mappa(dati.terra, 284, 258)
    piccola = Mappa(dati.terra, 144, 131, costa=COSTA_TENUE)
    fini = dati["previsto_inca_t2m"][:, ::-1]
    voci = (
        ("temperature 2 m", dati["previsto_t2m"], SCALA_T),
        (
            f"chance of > {float(dati['soglia_pioggia_mm']):g} mm in 6 h",
            dati["previsto_prob_pioggia"],
            SCALA_QUOTE,
        ),
        ("share falling as snow", dati["previsto_quota_neve"], SCALA_QUOTE),
        ("cloud cover", dati["previsto_tcc"], SCALA_NUVOLE),
        ("wind speed 10 m", np.hypot(dati["previsto_u10"], dati["previsto_v10"]), SCALA_VENTO),
    )
    passo = (LARGHEZZA - 2 * MARGINE - mappa.larghezza) / 5
    ascisse = [round(MARGINE + colonna * passo) for colonna in range(6)]
    for x, nome in zip(
        ascisse, [*(voce[0] for voce in voci), "temperature, 1 km Alps"], strict=True
    ):
        base.testo(x, 190, nome, 23, TESTO, "semibold")
    base.testo(MARGINE, 506, "temperature 2 m at all 20 lead times", 23, TESTO, "semibold")
    passo_piccole = (LARGHEZZA - 2 * MARGINE - piccola.larghezza) / 9
    posti = []
    for scadenza in range(SCADENZE):
        x, y = round(MARGINE + scadenza % 10 * passo_piccole), 520 + scadenza // 10 * 150
        base.incolla(x, y, piccola.campo(voci[0][1][scadenza], SCALA_T))
        base.rettangolo((x + 4, y + 4, x + 66, y + 28), PANNELLO, None, raggio=5)
        base.testo(x + 35, y + 22, ore(INGRESSI + scadenza), 18, TESTO, "semibold", "ms")
        posti.append((x, y))
    scadenze = range(1, SCADENZE, 2)
    for scadenza, attesa in zip(scadenze, attese(len(scadenze), 480, 3000), strict=True):
        tela = base.copia()
        for x, (_, campo, scala) in zip(ascisse[:5], voci, strict=True):
            tela.incolla(x, 204, mappa.campo(campo[scadenza], scala))
        tela.incolla(ascisse[5], 204, SCALA_T.dipingi(ridimensiona(fini[scadenza], 284, 241)))
        x, y = posti[scadenza]
        tela.rettangolo((x - 5, y - 5, x + 149, y + 136), None, ACCENTO, 5)
        istante(tela, LARGHEZZA - MARGINE, 506, dati, INGRESSI + scadenza)
        yield tela, attesa


SCENE_IN_ORDINE = (
    scena_apertura,
    scena_analisi,
    scena_satelliti,
    scena_fissi,
    scena_stazioni,
    scena_inca,
    scena_globale,
    scena_token,
    scena_uscite,
)
COLORI = (
    *COLORI_COMUNI,
    *(mescola(tinta, PANNELLO, quota) for tinta in TINTE.values() for quota in (0.72, 0.9, 0.97)),
    mescola(ACCENTO, PANNELLO, 0.72),
    mescola(TESTO, PANNELLO, 0.72),
)

if __name__ == "__main__":
    esegui(__doc__.splitlines()[0], SCENE_IN_ORDINE, COLORI, "what_goes_in.gif")
