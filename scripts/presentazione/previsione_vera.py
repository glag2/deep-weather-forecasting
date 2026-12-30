"""Una previsione vera della rete a tre griglie, con tutto cio' che le entra e come ci arriva.

Ricostruisce gli ingressi di una finestra come in esercizio (analisi IFS grezze con la correzione
accanto, IMERG senza gli ultimi due istanti, neve di almeno due giorni prima), calcola la previsione
con i pesi salvati e la ripete togliendo una fonte alla volta. Salva in un `.npz` ingressi e uscite
in unita' fisiche, ERA5 alle scadenze, pesi d'attenzione di alcuni token e norme del primo strato:
sono i dati di `gif_ingressi.py` e `gif_comportamento.py`.

La rete gira in NumPy (`rete_numpy.py`) e gli ingressi entrano una variabile alla volta: bastano
circa 0,7 GB e nessuna scheda video, anche con un addestramento in corso.

Uso:
    python scripts/presentazione/previsione_vera.py --modello models/<config>/fold_94 --dati datasets
"""

# Le righe d'uso restano intere.
# ruff: noqa: E501
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import zipfile
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
import xarray as xr

QUI = Path(__file__).resolve().parent
sys.path.insert(0, str(QUI))
sys.path.insert(0, str(QUI.parents[1] / "src"))

from rete_numpy import ReteNumpy  # noqa: E402

from dwf.data.era5_globale import (  # noqa: E402
    CAMPI_ERA5_GLOBALE,
    LettoreEra5Globale,
    geometria_era5_globale,
    ingresso_era5_globale,
)
from dwf.data.features import (  # noqa: E402
    NormStats,
    latitude_channels,
    longitude_channel,
    to_working_units,
    token_stazioni,
    wind_speed,
)
from dwf.data.inca import (  # noqa: E402
    GeometriaInnesto,
    LettoreInca,
    geometria_innesto,
    ingresso_inca,
    statici_inca,
)
from dwf.data.ingressi_ifs import GIORNI_ANNO, MESI, PASSO_ORE  # noqa: E402
from dwf.data.neve_satellite import GIORNI_INDIETRO, ultimo_sereno  # noqa: E402
from dwf.data.solar import SOLAR_CONSTANT_W_M2, solar_geometry  # noqa: E402
from dwf.data.stazioni_ingresso import celle_dello_store, metadati_stazioni  # noqa: E402
from dwf.data.topography import descrittori  # noqa: E402
from dwf.slots import diurnal_reference_index, time_encoding  # noqa: E402

# Archivi e scelte di esercizio della configurazione a tre griglie (`h_6h_5g_globale_crps`).
ERA5, IFS = "era5_slots_g_6h_quota.zarr", "era5_slots_ifs_oper_quota.zarr"
IFS_GLOBALE, STATICI = "ifs_globale_2p0.zarr", "era5_static.zarr"
IMERG, NUVOLE, NEVE = "imerg_late_6h.zarr", "msg_clm_griglia_2004.zarr", "neve_satellite.zarr"
STAZIONI, INCA = "stazioni_punti_6h.zarr", "inca_pdi_6h.zarr"
CORREZIONE = "correzione_ifs_era5_mensile.npz"
NORD, OVEST, PASSO = 75.0, -40.0, 0.25
INGRESSI, SCADENZE, AL_GIORNO = 21, 20, 4
ORE = (0, 6, 12, 18)
RITARDI_TENDENZE = (1, 3, 9)
IMERG_MASCHERATI, NEVE_RITARDO, RAGGI_TOPOGRAFICI = 2, 2, (2, 6)
INCA_VARIABILI = ("t2m", "td2m", "u10", "v10", "gl")
# Come `dwf.data.dataset.frazione_nuvolosa`, che pero' si porta dietro torch.
CLASSI_NUVOLE, OSSERVATE_MINIME = ("sereno_acqua", "sereno_terra", "nuvola"), 0.5
# Limiti dolci della log-varianza nella perdita (`dwf.models.losses.soft_clamp`).
LOG_VAR_MINIMA, LOG_VAR_MASSIMA = -10.0, 10.0

# Token di cui salvare dove guardano: citta' note, un punto a 1 km e uno fuori dalla regione.
LUOGHI = {
    "Paris": (48.86, 2.35),
    "Vienna": (48.21, 16.37),
    "Munich": (48.14, 11.58),
    "Zurich": (47.38, 8.54),
    "Rome": (41.90, 12.50),
    "London": (51.51, -0.13),
    "Berlin": (52.52, 13.41),
    "Madrid": (40.42, -3.70),
}
LUOGO_INCA, LUOGO_GLOBALE = ("Innsbruck", (47.27, 11.39)), ("Newfoundland", (50.0, -56.0))

FONTI_REGIONALI = frozenset(
    {"analisi", "imerg", "meteosat", "neve", "terreno", "coordinate", "sole", "calendario"}
)
# Prove: una fonte in meno, oppure le analisi piu' vecchie di 24 ore sostituite dall'ultimo giorno.
SENZA = ("stazioni", "inca", "globale", "meteosat", "imerg", "neve", "storia")

Canali = tuple[str, list[str], np.ndarray]


def _apri(cartella: Path, nome: str) -> xr.Dataset:
    return xr.open_zarr(cartella / nome, consolidated=True, chunks=None)


def _ritardi(nome: str, quanti: int = INGRESSI) -> list[str]:
    return [f"{nome}_t-{ritardo}" for ritardo in range(quanti)]


def correzioni_ifs(percorso: Path, variabili: tuple[str, ...], ultimo: datetime) -> np.ndarray:
    """`(variabile, ritardo 0-3, H, W)`: `CorrezioneMensileIfs.correzione` di tutte le variabili,
    leggendo dal file un campo alla volta (intero occupa 0,4 GB)."""
    # 0 al centro di gennaio, 1 al centro di febbraio...
    posizione = (ultimo.timetuple().tm_yday - 0.5) / GIORNI_ANNO * MESI - 0.5
    primo = math.floor(posizione)
    dopo = np.float32(posizione - primo)
    pesi_mesi = {primo % MESI: np.float32(1.0) - dopo, (primo + 1) % MESI: dopo}
    ritardo_dell_ora = {
        ORE.index((ultimo.hour - PASSO_ORE * ritardo) % 24): ritardo for ritardo in range(AL_GIORNO)
    }
    with np.load(percorso) as dati:
        nomi = [str(nome) for nome in dati["variabili"]]
        if tuple(int(ora) for ora in dati["ore"]) != ORE:
            raise SystemExit(f"{percorso}: ore diverse da {ORE}")
    with zipfile.ZipFile(percorso) as archivio, archivio.open("scarto.npy") as flusso:
        versione = np.lib.format.read_magic(flusso)
        leggi = (
            np.lib.format.read_array_header_1_0
            if versione == (1, 0)
            else np.lib.format.read_array_header_2_0
        )
        forma, per_colonne, tipo = leggi(flusso)
        if per_colonne or forma[:3] != (len(nomi), MESI, len(ORE)):
            raise SystemExit(f"{percorso}: scarto di forma {forma}")
        somma = np.zeros((len(variabili), AL_GIORNO, *forma[3:]), dtype=np.float32)
        byte = math.prod(forma[3:]) * tipo.itemsize
        for variabile, mese, ora in np.ndindex(*forma[:3]):
            letti = flusso.read(byte)
            if mese in pesi_mesi and nomi[variabile] in variabili:
                campo = np.frombuffer(letti, dtype=tipo).reshape(forma[3:])
                posto = variabili.index(nomi[variabile]), ritardo_dell_ora[ora]
                somma[posto] -= pesi_mesi[mese] * campo
    return somma


class Finestra:
    """Ingressi e bersagli della finestra il cui ultimo istante osservato e' `ultimo` (UTC).

    I campi letti restano in `fisici`, in unita' fisiche, per le figure.
    """

    def __init__(self, cartella: Path, modello: Path, ultimo: datetime) -> None:
        self.cartella, self.ultimo = cartella, ultimo
        self.stats = NormStats.from_table(pl.read_parquet(modello / "norm_stats.parquet"))
        self.metadati = json.loads((modello / "metadata.json").read_text(encoding="utf-8"))
        self.canali = self.metadati["channels"]
        self.posto = {canale["name"]: canale["channel_index"] for canale in self.canali}
        self.variabili = self._variabili_del_gruppo("state")
        self.era5 = _apri(cartella, ERA5)
        tempi = self.era5["valid_time"].values
        cercato = np.datetime64(ultimo.replace(tzinfo=None), "ns")
        fine = int(np.searchsorted(tempi, cercato))
        if tempi[fine] != cercato:
            raise SystemExit(f"{ultimo:%Y-%m-%d %H} UTC non e' un istante dello store")
        self.inizio = fine - INGRESSI + 1
        self.fetta = slice(self.inizio, self.inizio + INGRESSI)
        self.tempi = tempi[self.inizio : self.inizio + INGRESSI + SCADENZE]
        self.latitudini = self.era5["latitude"].values.astype(np.float32)
        self.longitudini = self.era5["longitude"].values.astype(np.float32)
        self.forma = (len(self.latitudini), len(self.longitudini))
        statici = _apri(cartella, STATICI)
        self.statici = {
            nome: statici[nome].values.astype(np.float32)
            for nome in self._variabili_del_gruppo("static")
        }
        self.riferimento_diurno = [
            diurnal_reference_index(scadenza, INGRESSI, AL_GIORNO) for scadenza in range(SCADENZE)
        ]
        self.ancore: dict[str, np.ndarray] = {}
        self.fisici: dict[str, np.ndarray] = {}

    def _variabili_del_gruppo(self, gruppo: str) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(c["source_variable"] for c in self.canali if c["group"] == gruppo)
        )

    def istante(self, posto: int) -> datetime:
        return datetime.fromtimestamp(
            int(self.tempi[posto].astype("datetime64[s]").astype(int)), UTC
        )

    # Griglia regionale --------------------------------------------------------------------------

    def canali_regionali(self) -> Iterator[Canali]:
        """(fonte, nomi dei canali, campi `(n, H, W)` normalizzati), poche decine di MB alla volta."""
        yield from self._analisi()
        yield from self._satelliti()
        yield from self._fissi()

    def _analisi(self) -> Iterator[Canali]:
        """Stato, tendenze, vento e correzioni delle analisi IFS; accanto, come fonte "storia", gli
        stessi canali con l'ultimo giorno ripetuto, ora per ora, al posto di cio' che lo precede."""
        ifs = _apri(self.cartella, IFS)
        posti = np.searchsorted(ifs["valid_time"].values, self.tempi[:INGRESSI])
        if not np.array_equal(ifs["valid_time"].values[posti], self.tempi[:INGRESSI]):
            raise SystemExit("Analisi IFS assenti per la finestra")
        # Restano i ritardi da 0 a 24 ore; dopo ricominciano da 6 ore, alla stessa ora del giorno.
        ritardi = [r if r <= AL_GIORNO else (r - 1) % AL_GIORNO + 1 for r in range(INGRESSI)]
        ripetuti = [INGRESSI - 1 - ritardo for ritardo in reversed(ritardi)]
        correzioni = correzioni_ifs(self.cartella / CORREZIONE, self.variabili, self.ultimo)
        vento = {}
        for numero, nome in enumerate(self.variabili):
            grezzi = to_working_units(nome, ifs[nome].isel(slot=posti).values.astype(np.float32))
            if not np.isfinite(grezzi).all():
                raise SystemExit(f"Valori non finiti in {nome} IFS")
            if nome in ("u10", "v10"):
                vento[nome] = grezzi
            if nome in ("t2m", "tcc", "u10", "v10"):
                self.ancore[nome] = grezzi[self.riferimento_diurno]
            if nome == "t2m":
                self.fisici["storia_t2m"] = grezzi
            # Per i riquadri piccoli basta un punto ogni due.
            self.fisici[f"ridotta_{nome}"] = grezzi[:, ::2, ::2].copy()
            self.fisici[f"correzione_{nome}"] = correzioni[numero, 0]
            norma = self.stats.normalize(nome, grezzi)
            nomi = _ritardi(nome) + [f"{nome}_delta{ritardo}" for ritardo in RITARDI_TENDENZE]
            nomi_correzione = _ritardi(f"{nome}_corr", AL_GIORNO)
            accanto = (correzioni[numero] / self.stats.std[nome]).astype(np.float32)
            for fonte, serie in (("analisi", norma), ("storia", norma[ripetuti])):
                tendenze = np.stack(
                    [serie[-1] - serie[-1 - ritardo] for ritardo in RITARDI_TENDENZE]
                )
                yield fonte, nomi, np.concatenate([serie[::-1], tendenze])
                yield fonte, nomi_correzione, accanto
        velocita = self.stats.normalize("wspd", wind_speed(vento["u10"], vento["v10"]))
        for fonte, serie in (("analisi", velocita), ("storia", velocita[ripetuti])):
            yield fonte, _ritardi("wspd"), serie[::-1]
            yield fonte, ["provenienza_ifs"], np.ones((1, *self.forma), dtype=np.float32)

    def _satelliti(self) -> Iterator[Canali]:
        """IMERG, nuvole Meteosat e neve; "neve_assente" e' il canale di una neve mai vista."""

        def con_disponibilita(
            fonte: str, nome: str, valori: np.ndarray, nota: np.ndarray
        ) -> Canali:
            nomi = _ritardi(nome) + _ritardi(f"{nome}_disp")
            campi = np.concatenate([np.where(nota, valori, 0.0)[::-1], nota[::-1]])
            return fonte, nomi, campi.astype(np.float32)

        imerg = _apri(self.cartella, IMERG)["tp_imerg"].isel(time=self.fetta).values
        imerg = imerg.astype(np.float32)
        self.fisici["imerg_mm"] = imerg * 1000.0
        nota = np.isfinite(imerg)
        nota[-IMERG_MASCHERATI:] = False
        norma = self.stats.normalize("tp_imerg", np.nan_to_num(imerg))
        yield con_disponibilita("imerg", "tp_imerg", norma, nota)

        store = _apri(self.cartella, NUVOLE)
        classi = [str(nome) for nome in store["classe"].values]
        quote = store["frazioni"].isel(slot=self.fetta).values
        quote = quote[:, [classi.index(nome) for nome in CLASSI_NUVOLE]].astype(np.float32) / 255.0
        osservate = quote.sum(axis=1)
        nota = store["osservato"].isel(slot=self.fetta).values[:, None, None] > 0
        nota = nota & (osservate >= OSSERVATE_MINIME)
        frazione = quote[:, 2] / np.maximum(osservate, 1e-6)
        self.fisici["meteosat"] = np.where(nota, frazione, np.nan).astype(np.float32)
        yield con_disponibilita("meteosat", "nuvole_sat", frazione, nota)

        store = _apri(self.cartella, NEVE)
        primo = store["giorno"].values[0].astype("datetime64[D]")
        fine = int((np.datetime64(self.ultimo.date()) - primo).astype(int)) - NEVE_RITARDO + 1
        giorni = slice(fine - GIORNI_INDIETRO, fine)
        neve, sereno = (
            store[nome].isel(giorno=giorni).values.astype(np.float32) / 100.0
            for nome in ("neve", "sereno")
        )
        composita = ultimo_sereno(neve, sereno, self.statici["lsm"], NEVE_RITARDO)
        self.fisici["neve"] = composita
        yield "neve", ["neve_sat", "neve_sat_eta"], composita
        yield "neve_assente", ["neve_sat_eta"], np.ones((1, *self.forma), dtype=np.float32)

    def _fissi(self) -> Iterator[Canali]:
        """Campi statici, topografia, coordinate, sole ai 41 istanti e calendario."""
        for nome, campo in self.statici.items():
            yield "terreno", [nome], self.stats.normalize(nome, campo)[None]
        topografia = descrittori(self.statici["z"], RAGGI_TOPOGRAFICI)
        self.fisici |= {f"topografia_{nome}": campo for nome, campo in topografia.items()}
        yield "terreno", list(topografia), np.stack(list(topografia.values()))
        righe, colonne = self.forma
        yield "coordinate", ["lat_norm", "lat_cos"], latitude_channels(self.latitudini, colonne)
        yield "coordinate", ["lon_norm"], longitude_channel(self.longitudini, righe)[None]
        nomi_sole = ("solar_declination_rad", "solar_zenith_cos", "toa_insolation_ratio")
        for ritardo in range(-SCADENZE, INGRESSI):
            istante = self.istante(INGRESSI - 1 - ritardo)
            declinazione, zenit, toa = solar_geometry(istante, self.latitudini, self.longitudini)
            campi = [np.full(self.forma, declinazione), zenit, toa / SOLAR_CONSTANT_W_M2]
            quando = f"t{-ritardo:+d}" if ritardo else "t0"
            yield (
                "sole",
                [f"{nome}_{quando}" for nome in nomi_sole],
                np.stack(campi).astype(np.float32),
            )
        nomi_tempo = ["year_sin", "year_cos", "day_sin", "day_cos"]
        calendario = np.asarray(time_encoding([self.ultimo], ORE)[0], dtype=np.float32)
        campi = np.broadcast_to(calendario[:, None, None], (len(nomi_tempo), *self.forma))
        yield "calendario", nomi_tempo, campi

    # Le altre fonti -----------------------------------------------------------------------------

    def stazioni(self) -> np.ndarray:
        """`(stazione, 97)`: i token delle stazioni."""
        store = _apri(self.cartella, STAZIONI)
        t2m = store["t2m"].isel(slot=self.fetta).values.astype(np.float32)
        pioggia = store["tp6"].isel(slot=self.fetta).values.astype(np.float32)
        celle = celle_dello_store(self.cartella / STAZIONI)
        self.fisici |= {
            "stazioni_t2m": t2m,
            "stazioni_mm": pioggia,
            "stazioni_rete": np.array([cella.fonte for cella in celle]),
        }
        metadati = metadati_stazioni(celle, self.latitudini, self.longitudini)
        return token_stazioni(t2m, pioggia * np.float32(1e-3), metadati, self.stats)

    def inca(self) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
        """`(212, y, x)` a 1 km e righe e colonne dei suoi punti sulla griglia regionale."""
        lettore = LettoreInca(self.cartella / INCA)
        geometria = geometria_innesto(lettore.lat, lettore.lon, north=NORD, west=OVEST, grid=PASSO)
        valori = lettore.finestra(self.inizio, INGRESSI + SCADENZE, INCA_VARIABILI)
        ingresso = {nome: campo[:INGRESSI] for nome, campo in valori.items()}
        self.fisici |= {f"inca_{nome}": campo for nome, campo in ingresso.items()}
        self.fisici |= {"inca_vero_t2m": valori["t2m"][INGRESSI:], "inca_quota": lettore.quota}
        self.ancore["inca_t2m"] = ingresso["t2m"][self.riferimento_diurno]
        fissi = statici_inca(
            lettore.quota, GeometriaInnesto(geometria.righe, geometria.colonne), self.statici["z"]
        )
        canali = ingresso_inca(ingresso, INCA_VARIABILI, self.stats, fissi)
        return canali, (geometria.righe, geometria.colonne)

    def globale(self) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
        """`(339, 91, 180)` a 2 gradi e righe e colonne delle sue celle sulla griglia regionale."""
        lettore = LettoreEra5Globale(
            self.cartella / IFS_GLOBALE, tempi_regionali=self.era5["valid_time"].values
        )
        valori = lettore.finestra(self.inizio, INGRESSI)
        self.fisici["globale"] = np.stack([valori[campo] for campo in CAMPI_ERA5_GLOBALE])
        self.fisici["globale_riquadro"] = lettore.riquadro
        canali = ingresso_era5_globale(valori, self.stats, lettore.riquadro)
        return canali, geometria_era5_globale(north=NORD, west=OVEST, grid=PASSO)

    def bersagli(self) -> dict[str, np.ndarray]:
        """ERA5 alle scadenze: gradi C, frazione, m/s, mm in 6 ore."""
        fetta = slice(self.inizio + INGRESSI, self.inizio + INGRESSI + SCADENZE)
        campi = {
            nome: to_working_units(nome, self.era5[nome].isel(slot=fetta).values.astype(np.float32))
            for nome in ("t2m", "tcc", "u10", "v10", "tp")
        }
        campi["tp"] = campi["tp"] * 1000.0
        return campi


def _deviazione(log_varianza: np.ndarray, dev: float) -> np.ndarray:
    basso = LOG_VAR_MINIMA + np.logaddexp(0.0, log_varianza - LOG_VAR_MINIMA)
    limitata = LOG_VAR_MASSIMA - np.logaddexp(0.0, LOG_VAR_MASSIMA - basso)
    return np.exp(0.5 * limitata) * dev


def leggi_uscite(
    rete: ReteNumpy, griglie: dict[str, np.ndarray], finestra: Finestra, *, con_inca: bool = True
) -> dict[str, np.ndarray]:
    """Previsioni in unita' fisiche: gradi C, frazione, m/s, probabilita', mm in 6 ore."""
    stats = finestra.stats
    inizio = {(o["variable"], o["component"]): o["start"] for o in finestra.metadati["outputs"]}

    def canali(variabile: str, componente: str) -> np.ndarray:
        primo = inizio[variabile, componente]
        return rete.uscita("regionale", griglie["regionale"], range(primo, primo + SCADENZE))

    uscite = {}
    for nome in ("t2m", "tcc", "u10", "v10"):
        # Trasformazione identita': la media e' l'ancora diurna piu' lo scarto dato dalla rete.
        uscite[nome] = canali(nome, "mean") * stats.std[nome] + finestra.ancore[nome]
        uscite[f"{nome}_dev"] = _deviazione(canali(nome, "log_var"), stats.std[nome])
    uscite["tcc"] = np.clip(uscite["tcc"], 0.0, 1.0)
    uscite["prob_pioggia"] = 1.0 / (1.0 + np.exp(-canali("tp", "occurrence_logit")))
    uscite["pioggia_mm"] = 1000.0 * np.clip(
        stats.denormalize("tp", canali("tp", "amount")), 0, None
    )
    uscite["quota_neve"] = 1.0 / (1.0 + np.exp(-canali("sf", "fraction_logit")))
    # Senza INCA l'ancora a 1 km vale 0 in unita' normalizzate, come in addestramento.
    ancora = finestra.ancore["inca_t2m"]
    ancora = np.where(np.isfinite(ancora) & con_inca, ancora, stats.mean["t2m"])
    fini = rete.uscita("inca", griglie["inca"], range(2 * SCADENZE))
    uscite["inca_t2m"] = fini[:SCADENZE] * stats.std["t2m"] + ancora
    uscite["inca_t2m_dev"] = _deviazione(fini[SCADENZE:], stats.std["t2m"])
    return uscite


def norme_del_primo_strato(rete: ReteNumpy, nucleo: np.ndarray) -> dict[str, np.ndarray]:
    """Per ogni canale d'ingresso, la norma dei pesi che lo leggono (miscelatore compreso)."""

    def norma(pesi: np.ndarray, canale: int) -> np.ndarray:
        assi = tuple(asse for asse in range(pesi.ndim) if asse != canale)
        return np.sqrt(np.square(pesi, dtype=np.float64).sum(axis=assi))

    return {
        "norma_regionale": norma(nucleo, 0),
        "norma_stazioni": norma(rete.pesi["stazioni_puntuali.embed.0.weight"], 1),
        "norma_inca": norma(rete.pesi["innesto.embed.weight"], 1),
        "norma_globale": norma(rete.pesi["griglia_globale.embed.weight"], 1),
    }


def _token_dei_luoghi(rete: ReteNumpy) -> list[tuple[str, int, int]]:
    """I token (griglia, riga, colonna) il cui centro e' il piu' vicino a ogni luogo."""
    cercati = [("regionale", luogo) for luogo in LUOGHI.values()]
    cercati += [("inca", LUOGO_INCA[1]), ("globale", LUOGO_GLOBALE[1])]
    centro = (rete.patch - 1) / 2
    token = []
    for griglia, (lat, lon) in cercati:
        punto = np.array([(NORD - lat) / PASSO, (lon - OVEST) / PASSO])
        distanze = np.square(rete.posizioni[griglia] * rete.patch + centro - punto).sum(axis=1)
        riga, colonna = divmod(int(np.argmin(distanze)), rete.token[griglia][1])
        token.append((griglia, riga, colonna))
    return token


def _contributi(finestra: Finestra, rete: ReteNumpy, nucleo: np.ndarray) -> dict[str, np.ndarray]:
    """Token regionali di ogni fonte da sola; ogni canale deve essere riempito una volta."""
    contributi: dict[str, np.ndarray] = {}
    riempiti = np.zeros(len(nucleo), dtype=int)
    for fonte, nomi, campi in finestra.canali_regionali():
        if campi.shape != (len(nomi), *finestra.forma):
            raise SystemExit(f"{fonte}: {len(nomi)} canali e campi {campi.shape}")
        indici = [finestra.posto[nome] for nome in nomi]
        if fonte in FONTI_REGIONALI:
            riempiti[indici] += 1
        parte = rete.token_regionali([(indici, campi)], nucleo)
        contributi[fonte] = contributi[fonte] + parte if fonte in contributi else parte
    if not (riempiti == 1).all():
        raise SystemExit(f"Canali non riempiti una volta: {np.flatnonzero(riempiti != 1)[:20]}")
    return contributi


def calcola(cartella: Path, modello: Path, ultimo: datetime) -> dict[str, np.ndarray]:
    """La previsione completa, quelle senza una fonte e tutto cio' che le figure mostrano."""
    finestra = Finestra(cartella, modello, ultimo)
    inca, geometria_inca = finestra.inca()
    globale, geometria_globale = finestra.globale()
    stazioni = finestra.stazioni()
    with np.load(modello / "weights.npz") as pesi:
        rete = ReteNumpy(
            {nome: pesi[nome] for nome in pesi.files},
            forma=finestra.forma,
            geometria_inca=geometria_inca,
            geometria_globale=geometria_globale,
            pezzo=256,
        )
    nucleo = rete.nucleo_regionale()
    contributi = _contributi(finestra, rete, nucleo)
    guarda = _token_dei_luoghi(rete)
    risultati: dict[str, np.ndarray] = {
        "luoghi": np.array([*LUOGHI, LUOGO_INCA[0], LUOGO_GLOBALE[0]]),
        "luoghi_griglia": np.array([griglia for griglia, _, _ in guarda]),
        "luoghi_token": np.array([posto for _, *posto in guarda]),
    }
    intera: dict[str, np.ndarray] = {}
    for senza in ("", *SENZA):
        avvio = time.monotonic()
        sostituta = {"storia": "storia", "neve": "neve_assente"}.get(senza)
        fonti = FONTI_REGIONALI - {senza if senza != "storia" else "analisi"}
        fonti |= {sostituta} if sostituta else set()
        token = rete.termine_noto + sum(contributi[fonte] for fonte in sorted(fonti))
        ferme, vicini, lontani = stazioni, inca, globale
        if senza == "stazioni":
            ferme = stazioni.copy()
            ferme[:, -4 * INGRESSI :] = 0.0
        elif senza == "inca":
            # Valori e disponibilita' a zero; quota e scarto di quota restano.
            vicini = np.concatenate([np.zeros_like(inca[:-2]), inca[-2:]])
        elif senza == "globale":
            # Ogni campo alla sua media; restano il riquadro e la latitudine.
            lontani = np.concatenate([np.zeros_like(globale[:-3]), globale[-3:]])
        segui = guarda if not senza else []
        regionali = [(riga, colonna) for griglia, riga, colonna in segui if griglia == "regionale"]
        token, sulle_stazioni = rete.stazioni(token, ferme, regionali)
        griglie = {
            "regionale": token,
            "inca": rete.incorpora("inca", vicini),
            "globale": rete.incorpora("globale", lontani),
        }
        for numero in range(rete.blocchi):
            griglie, dettagli = rete.blocco(numero, griglie, segui)
            if not senza:
                risultati |= {
                    f"locale_{numero}": np.stack([voce["locale"] for voce in dettagli]),
                    f"locale_origine_{numero}": np.array([voce["origine"] for voce in dettagli]),
                    f"globale_{numero}": np.stack([voce["globale"] for voce in dettagli]),
                    f"quote_{numero}": np.stack([rete.quote[numero][nome] for nome in rete.token]),
                }
        uscite = leggi_uscite(rete, griglie, finestra, con_inca=senza != "inca")
        if not senza:
            intera = uscite
            risultati["attenzione_stazioni"] = np.stack(sulle_stazioni)
            risultati |= {f"previsto_{nome}": campo for nome, campo in uscite.items()}
        else:
            for nome in ("t2m", "prob_pioggia", "inca_t2m"):
                risultati[f"senza_{senza}_{nome}"] = uscite[nome] - intera[nome]
        nome = f"senza {senza}" if senza else "intera"
        print(f"{nome}: {time.monotonic() - avvio:.0f} s", flush=True)

    provenienza = finestra.metadati["provenienza"]
    soglia_pioggia = next(b["threshold"] for b in provenienza["bersagli"] if b["name"] == "tp")
    risultati |= {f"vero_{nome}": campo for nome, campo in finestra.bersagli().items()}
    risultati |= finestra.fisici
    risultati |= {f"statico_{nome}": campo for nome, campo in finestra.statici.items()}
    risultati |= norme_del_primo_strato(rete, nucleo)
    risultati |= {
        "stazioni_token": stazioni,
        "stazioni_raggi": np.exp(rete.pesi["stazioni_puntuali.log_scala"]),
        "canali_nome": np.array([canale["name"] for canale in finestra.canali]),
        "canali_gruppo": np.array([canale["group"] for canale in finestra.canali]),
        "canali_variabile": np.array([canale["source_variable"] for canale in finestra.canali]),
        "canali_ritardo": np.array([canale["lag"] for canale in finestra.canali]),
        "tempi": finestra.tempi.astype("datetime64[h]"),
        "latitudini": finestra.latitudini,
        "longitudini": finestra.longitudini,
        "inca_righe": geometria_inca[0],
        "inca_colonne": geometria_inca[1],
        "chiavi_per_sorgente": np.array(rete.chiavi_per_sorgente),
        "vicini": np.array(rete.vicini),
        # Le epoche dei metadati partono da zero.
        "epoca": np.array(int(finestra.metadati["epoch"]) + 1),
        "epoche_previste": np.array(provenienza["addestramento"]["epochs"]),
        "soglia_pioggia_mm": np.array(1000.0 * soglia_pioggia),
        # Misure della rete scritte nelle figure.
        "lato_patch": np.array(rete.patch),
        "lato_finestra": np.array(rete.finestra),
        "numeri_per_token": np.array(rete.dim),
        "blocchi": np.array(rete.blocchi),
        "mappe_in_uscita": np.array(
            [len(rete.pesi[f"{testa}.weight"]) for testa in ("head", "innesto.testa")]
        )
        // rete.patch**2,
    }
    return risultati


def _leggero(valori: np.ndarray) -> np.ndarray:
    """Mezza precisione ai campi: bastano per le figure."""
    if valori.dtype.kind != "f" or valori.ndim < 2:
        return valori
    return valori.astype(np.float16 if np.nanmax(np.abs(valori)) < 6.0e4 else np.float32)


def main() -> None:
    argomenti = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    argomenti.add_argument("--modello", type=Path, required=True, help="cartella con weights.npz")
    argomenti.add_argument(
        "--dati", type=Path, default=Path("datasets"), help="cartella degli store"
    )
    argomenti.add_argument(
        "--ultimo", default="2026-02-10T00", help="ultimo istante osservato, UTC"
    )
    argomenti.add_argument(
        "--uscita", type=Path, help="di norma <dati>/presentazione/previsione_vera.npz"
    )
    scelte = argomenti.parse_args()
    ultimo = datetime.fromisoformat(scelte.ultimo).replace(tzinfo=UTC)
    uscita = scelte.uscita or scelte.dati / "presentazione" / "previsione_vera.npz"
    risultati = calcola(scelte.dati, scelte.modello, ultimo)
    uscita.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(uscita, **{nome: _leggero(valori) for nome, valori in risultati.items()})
    peso = np.cos(np.radians(risultati["latitudini"]))[:, None]
    quadrati = np.square(risultati["previsto_t2m"] - risultati["vero_t2m"]) * peso
    errore = np.sqrt(quadrati.mean(axis=(1, 2)) / peso.mean())
    print(f"{uscita}: {uscita.stat().st_size / 1e6:.0f} MB")
    print("errore quadratico medio della temperatura per scadenza (C):", np.round(errore, 2))


if __name__ == "__main__":
    main()
