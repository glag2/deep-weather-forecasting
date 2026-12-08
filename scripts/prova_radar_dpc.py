"""Prova della SRI radar della Protezione Civile come bersaglio di pioggia a 1 km sulle Dolomiti.

Scopo: dire, con una regola fissata prima di guardare il radar, se la SRI (Surface Rainfall
Intensity del mosaico radar nazionale DPC: 1 km, 5 minuti, mm/h, solo radar, senza pluviometri)
regge contro i pluviometri ARPAV del riquadro 45,9-47,4 N 11,0-13,9 E, con INCA-v1 per paragone.

Dati, in sola lettura: archivio IT-DPC-SRI v0.1.0 (CC BY-SA 4.0, DPC e FBK), Zarr v2 anonimo in
`URL_SRI`, un chunk Blosc/Zstd per fotogramma 1400 x 1200 letto in streaming e ritagliato (nessun
fotogramma salvato); `tp6` e `t2m` ARPAV di `datasets/stazioni_punti_6h.zarr`; `tp6` INCA-v1 di
`datasets/inca_vigo_6h.zarr`. La settimana (7 giorni UTC fra 01/10 e 30/11/2025) si sceglie sui
soli pluviometri: la piu' piovosa per media del riquadro o, se sopra 1.500 m meno del 30% della
pioggia cade con t2m <= 1 C, la piu' piovosa con neve che ne raggiunga l'80%. Somme (t-6h, t]
dai 72 fotogrammi (tasso x 5/60 mm), valide con almeno 66 finiti e riscalate per 72/n.
Candidati: (a) SRI cella piu' vicina, (b) massimo SRI 3 x 3, (c) INCA-v1 pixel piu' vicino; fuori
i pluviometri con (a) valida in meno del 50% degli slot; metriche sulle coppie con tutti validi.

Regola (fissata prima, non si cambia): la SRI passa se per (a) il rapporto delle somme e' fra
0,75 e 1,25, r di Pearson delle somme a 6 h >= 0,75 e nessuna fascia di quota (<1.000,
1.000-1.700, >1.700 m) ha rapporto < 0,6; una fascia senza coppie non passa. Per (b) e (c) la
stessa regola e' solo descrittiva.

Uso:
    python scripts/prova_radar_dpc.py --solo-settimana    # solo la scelta, niente radar
    python scripts/prova_radar_dpc.py [--paralleli 8] [--uscita datasets/radar_dpc]
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import repeat
from pathlib import Path
from typing import Any

import numcodecs
import numpy as np
import pandas as pd
import requests
import xarray as xr
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from dwf.registro import registra_esecuzione

PROJECT_ROOT = Path(__file__).resolve().parents[1]
URL_SRI = (
    "https://object-store.os-api.cci2.ecmwf.int/mlcast-source-datasets/IT-DPC-SRI/v0.1.0/"
    "italian-radar-dpc-sri.zarr/"
)
STORE_STAZIONI = PROJECT_ROOT / "datasets" / "stazioni_punti_6h.zarr"
STORE_INCA = PROJECT_ROOT / "datasets" / "inca_vigo_6h.zarr"
LAT_RIQUADRO = (45.9, 47.4)
LON_RIQUADRO = (11.0, 13.9)
PRIMO_GIORNO = np.datetime64("2025-10-01", "D")
ULTIMO_GIORNO = np.datetime64("2025-11-30", "D")
GIORNI = 7
SLOT_PER_GIORNO = 4
ORIGINE_SLOT = np.datetime64("2002-01-01T00:00", "m")
PASSO_SLOT = np.timedelta64(6, "h")
# L'asse `time` dello Zarr SRI e' in minuti dal 2010-01-01 e salta i fotogrammi mancanti.
ORIGINE_SRI = np.datetime64("2010-01-01T00:00", "m")
MINUTI_FOTOGRAMMA = 5
FOTOGRAMMI_PER_SLOT = 72
FOTOGRAMMI_MINIMI = 66
FORMA_CHUNK_RR = [1, 1400, 1200]
# Quota di pluviometri presenti perche' uno slot conti nella scelta della settimana.
PRESENZA_MINIMA = 0.5
QUOTA_NEVE_M = 1500.0
T_NEVE_C = 1.0
FRAZIONE_NEVE = 0.3
FRAZIONE_DELLA_PIU_PIOVOSA = 0.8
VALIDITA_MINIMA_SRI = 0.5
SOGLIA_MM = 1.0
# Poco piu' di mezza diagonale di una cella da 1 km: oltre, il punto e' fuori dalla griglia.
DISTANZA_MASSIMA_KM = 0.75
RAGGIO_TERRA_KM = 6371.0
FASCE = ("<1000", "1000-1700", ">1700")
CADORE = ("Domegge di Cadore", "Auronzo", "Santo Stefano di Cadore")
RAPPORTO_AMMESSO = (0.75, 1.25)
R_MINIMO = 0.75
RAPPORTO_FASCIA_MINIMO = 0.6
CANDIDATI = {
    "a": "SRI cella piu' vicina",
    "b": "SRI massimo 3x3",
    "c": "INCA-v1 pixel piu' vicino",
}


def slot_di(tempo: np.datetime64) -> int:
    """Indice dello slot ERA5 che finisce a `tempo`."""
    return int((tempo - ORIGINE_SLOT) // PASSO_SLOT)


def asse_slot(primo: int, n_slot: int) -> np.ndarray:
    """Fine degli slot da `primo` per `n_slot` slot."""
    return ORIGINE_SLOT + PASSO_SLOT * np.arange(primo, primo + n_slot)


def distanza_km(lat: np.ndarray, lon: np.ndarray, lat0: float, lon0: float) -> np.ndarray:
    """La distanza equirettangolare di `dwf.data.stazioni.distanza_km`, su array."""
    medio = np.radians((lat + lat0) / 2.0)
    return RAGGIO_TERRA_KM * np.hypot(
        np.radians(lat - lat0), np.radians(lon - lon0) * np.cos(medio)
    )


def piu_vicini(
    lat: np.ndarray, lon: np.ndarray, punti_lat: np.ndarray, punti_lon: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Riga, colonna e distanza in km della cella di `lat`/`lon` (2D) piu' vicina a ogni punto."""
    righe, colonne, distanze = [], [], []
    for punto_lat, punto_lon in zip(punti_lat, punti_lon, strict=True):
        tutte = distanza_km(lat, lon, punto_lat, punto_lon)
        riga, colonna = np.unravel_index(int(np.argmin(tutte)), tutte.shape)
        righe.append(int(riga))
        colonne.append(int(colonna))
        distanze.append(float(tutte[riga, colonna]))
    return np.array(righe), np.array(colonne), np.array(distanze)


def numero(valore: float) -> float | None:
    """Per il JSON: None al posto di NaN e infiniti."""
    valore = float(valore)
    return valore if np.isfinite(valore) else None


def testo(valore: float | None, cifre: int = 2) -> str:
    return "-" if valore is None else f"{valore:.{cifre}f}"


def maschera_fascia(quota: np.ndarray, fascia: str) -> np.ndarray:
    return {
        "<1000": quota < 1000.0,
        "1000-1700": (quota >= 1000.0) & (quota <= 1700.0),
        ">1700": quota > 1700.0,
    }[fascia]


def leggi_pluviometri() -> dict[str, Any]:
    """Pluviometri ARPAV del riquadro: `tp6` (mm) sugli slot del periodo e `t_media`, media della
    `t2m` (C, media dell'ora che finisce allo slot) a inizio e fine di ogni slot."""
    primo = slot_di(PRIMO_GIORNO + PASSO_SLOT)
    ultimo = slot_di(ULTIMO_GIORNO + np.timedelta64(1, "D"))
    with xr.open_zarr(STORE_STAZIONI, consolidated=True, chunks=None) as store:
        voci = json.loads(store.attrs["stazioni"])
        scelti = [
            indice
            for indice, voce in enumerate(voci)
            if voce["fonte"] == "arpav"
            and LAT_RIQUADRO[0] <= voce["lat"] <= LAT_RIQUADRO[1]
            and LON_RIQUADRO[0] <= voce["lon"] <= LON_RIQUADRO[1]
        ]
        tempi = store["valid_time"].values[primo - 1 : ultimo + 1].astype("datetime64[m]")
        if not np.array_equal(tempi, asse_slot(primo - 1, ultimo - primo + 2)):
            raise RuntimeError(f"{STORE_STAZIONI} non e' sull'asse degli slot ERA5")
        tp6 = store["tp6"].isel(slot=slice(primo, ultimo + 1), stazione=scelti).values
        t2m = store["t2m"].isel(slot=slice(primo - 1, ultimo + 1), stazione=scelti).values
    voci = [voci[indice] for indice in scelti]
    t2m = t2m.astype(np.float64)
    return {
        "voci": voci,
        "lat": np.array([voce["lat"] for voce in voci]),
        "lon": np.array([voce["lon"] for voce in voci]),
        "quota": np.array([voce["quota_m"] for voce in voci]),
        "primo_slot": primo,
        "fine_slot": tempi[1:],
        "tp6": tp6.astype(np.float64),
        "t_media": 0.5 * (t2m[:-1] + t2m[1:]),
    }


def quota_di_un_grado(t_media: np.ndarray, quota: np.ndarray) -> float:
    """Quota (m) dove la retta t2m-quota dei pluviometri vale `T_NEVE_C`; NaN se non scende."""
    validi = np.isfinite(t_media)
    if validi.sum() < 3:
        return float("nan")
    pendenza, intercetta = np.polyfit(quota[validi], t_media[validi], 1)
    return float((T_NEVE_C - intercetta) / pendenza) if pendenza < 0 else float("nan")


def scegli_settimana(pluviometri: dict[str, Any]) -> dict[str, Any]:
    """La settimana della prova dai soli pluviometri, con la regola della docstring del modulo."""
    tp6, t_media, quota = pluviometri["tp6"], pluviometri["t_media"], pluviometri["quota"]
    contano = np.isfinite(tp6).mean(axis=1) >= PRESENZA_MINIMA
    media = np.full(len(tp6), np.nan)
    media[contano] = np.nanmean(tp6[contano], axis=1)
    alte = np.isfinite(tp6) & np.isfinite(t_media) & (quota > QUOTA_NEVE_M)[None, :]
    pioggia_alta = np.where(alte, tp6, 0.0).sum(axis=1)
    neve_alta = np.where(alte & (t_media <= T_NEVE_C), tp6, 0.0).sum(axis=1)

    def riassunto(inizio: int, n_slot: int) -> dict[str, Any]:
        tratto = slice(inizio, inizio + n_slot)
        pioggia = float(pioggia_alta[tratto].sum())
        return {
            "primo_giorno": str(PRIMO_GIORNO + np.timedelta64(inizio // SLOT_PER_GIORNO, "D")),
            "indice": inizio,
            "media_riquadro_mm": float(media[tratto].sum()),
            "frazione_neve_sopra_1500": (
                float(neve_alta[tratto].sum()) / pioggia if pioggia > 0 else 0.0
            ),
        }

    lunghezza = GIORNI * SLOT_PER_GIORNO
    finestre = [
        riassunto(inizio, lunghezza)
        for inizio in range(0, len(tp6) - lunghezza + 1, SLOT_PER_GIORNO)
    ]
    ordinate = sorted(
        (finestra for finestra in finestre if np.isfinite(finestra["media_riquadro_mm"])),
        key=lambda finestra: -finestra["media_riquadro_mm"],
    )
    piu_piovosa = ordinate[0]
    scelta, motivo = piu_piovosa, "la piu' piovosa, con neve sopra 1.500 m"
    if piu_piovosa["frazione_neve_sopra_1500"] < FRAZIONE_NEVE:
        minimo = FRAZIONE_DELLA_PIU_PIOVOSA * piu_piovosa["media_riquadro_mm"]
        con_neve = [
            finestra
            for finestra in ordinate
            if finestra["frazione_neve_sopra_1500"] >= FRAZIONE_NEVE
            and finestra["media_riquadro_mm"] >= minimo
        ]
        if con_neve:
            scelta = con_neve[0]
            motivo = "la piu' piovosa ha poca neve sopra 1.500 m: la piu' piovosa con neve"
        else:
            motivo = "nessuna settimana con neve arriva all'80% della piu' piovosa"
    giorni = []
    for giorno in range(GIORNI):
        inizio = scelta["indice"] + giorno * SLOT_PER_GIORNO
        quote = [
            quota_di_un_grado(t_media[slot], quota)
            for slot in range(inizio, inizio + SLOT_PER_GIORNO)
            if media[slot] >= SOGLIA_MM
        ]
        quote = [valore for valore in quote if np.isfinite(valore)]
        giorni.append(
            {
                **riassunto(inizio, SLOT_PER_GIORNO),
                "quota_piu_1C_m": float(np.median(quote)) if quote else None,
            }
        )
    return {
        "scelta": scelta,
        "piu_piovosa": piu_piovosa,
        "motivo": motivo,
        "classifica": ordinate[:10],
        "giorni": giorni,
    }


def stampa_settimana(settimana: dict[str, Any], pluviometri: dict[str, Any]) -> None:
    quota = pluviometri["quota"]
    fasce = ", ".join(f"{fascia} m {maschera_fascia(quota, fascia).sum()}" for fascia in FASCE)
    print(f"pluviometri ARPAV nel riquadro: {quota.size} ({fasce})")
    print("settimane piu' piovose (media del riquadro; frazione con neve della pioggia > 1.500 m):")
    for finestra in settimana["classifica"]:
        print(
            f"  {finestra['primo_giorno']}  {finestra['media_riquadro_mm']:6.1f} mm"
            f"  neve {finestra['frazione_neve_sopra_1500']:.2f}"
        )
    scelta = settimana["scelta"]
    print(f"SCELTA {scelta['primo_giorno']} per {GIORNI} giorni: {settimana['motivo']}")
    for giorno in settimana["giorni"]:
        print(
            f"  {giorno['primo_giorno']}  {giorno['media_riquadro_mm']:5.1f} mm"
            f"  neve>1500 {giorno['frazione_neve_sopra_1500']:.2f}"
            f"  quota di +1 C {testo(giorno['quota_piu_1C_m'], 0)} m"
        )


class ArchivioSri:
    """Letture HTTP anonime dello Zarr v2 IT-DPC-SRI, con il conto dei byte scaricati."""

    def __init__(self, url: str, paralleli: int) -> None:
        self.url = url
        self.paralleli = paralleli
        self.byte_scaricati = 0
        self.richieste = 0
        self._locale = threading.local()
        self._lucchetto = threading.Lock()
        indice = self._scarica(".zmetadata")
        if indice is None:
            raise RuntimeError(f"{url}.zmetadata assente")
        self.metadati = json.loads(indice)["metadata"]
        rr = self.metadati["RR/.zarray"]
        if (rr["chunks"], rr["dtype"], rr["order"], rr["filters"]) != (
            FORMA_CHUNK_RR,
            "<f4",
            "C",
            None,
        ):
            raise RuntimeError(f"Layout di RR inatteso: {rr}")
        self._codec = {
            chiave.split("/")[0]: numcodecs.get_codec(dict(info["compressor"]))
            for chiave, info in self.metadati.items()
            if chiave.endswith("/.zarray") and info["compressor"] is not None
        }

    def _sessione(self) -> requests.Session:
        """Una sessione per thread, che ritenta gli errori temporanei del server."""
        sessione = getattr(self._locale, "sessione", None)
        if sessione is None:
            sessione = requests.Session()
            tentativi = Retry(
                total=6, backoff_factor=1.0, status_forcelist=(429, 500, 502, 503, 504)
            )
            sessione.mount("https://", HTTPAdapter(max_retries=tentativi))
            self._locale.sessione = sessione
        return sessione

    def _scarica(self, chiave: str) -> bytes | None:
        """Il contenuto di `chiave`; None se non esiste (un chunk mai scritto vale fill_value)."""
        risposta = self._sessione().get(self.url + chiave, timeout=(20, 120))
        if risposta.status_code == 404:
            return None
        risposta.raise_for_status()
        with self._lucchetto:
            self.byte_scaricati += len(risposta.content)
            self.richieste += 1
        return risposta.content

    def _decodifica(self, nome: str, contenuto: bytes) -> np.ndarray:
        info = self.metadati[f"{nome}/.zarray"]
        if nome in self._codec:
            contenuto = self._codec[nome].decode(contenuto)
        return np.frombuffer(contenuto, dtype=info["dtype"]).reshape(info["chunks"])

    def array(self, nome: str) -> np.ndarray:
        """Un array a chunk unico (`time`, `lat`, `lon`)."""
        info = self.metadati[f"{nome}/.zarray"]
        if info["chunks"] != info["shape"] or info["filters"] is not None:
            raise RuntimeError(f"{nome}: atteso un solo chunk senza filtri, trovato {info}")
        contenuto = self._scarica(f"{nome}/" + ".".join("0" * len(info["shape"])))
        if contenuto is None:
            raise RuntimeError(f"{nome}: chunk assente")
        return self._decodifica(nome, contenuto)

    def fotogramma(self, indice: int, righe: slice, colonne: slice) -> np.ndarray:
        """Il fotogramma `indice` di RR (mm/h) ritagliato; tutto NaN se il chunk non esiste."""
        contenuto = self._scarica(f"RR/{int(indice)}.0.0")
        if contenuto is None:
            forma = (righe.stop - righe.start, colonne.stop - colonne.start)
            return np.full(forma, np.nan, dtype=np.float32)
        return np.array(self._decodifica("RR", contenuto)[0, righe, colonne], dtype=np.float32)


def somme_sri(
    archivio: ArchivioSri,
    tempi_sri: np.ndarray,
    fine_slot: np.ndarray,
    righe: slice,
    colonne: slice,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Per ogni fine slot t la somma SRI di (t-6h, t] in mm sul ritaglio, NaN dove i fotogrammi
    finiti sono meno di `FOTOGRAMMI_MINIMI`, e il numero di fotogrammi finiti per cella."""
    forma = (len(fine_slot), righe.stop - righe.start, colonne.stop - colonne.start)
    somme = np.full(forma, np.nan, dtype=np.float32)
    finiti = np.zeros(forma, dtype=np.int16)
    diario = []
    ritardi = MINUTI_FOTOGRAMMA * np.arange(FOTOGRAMMI_PER_SLOT - 1, -1, -1)
    avvio = time.perf_counter()
    with ThreadPoolExecutor(max_workers=archivio.paralleli) as esecutore:
        for posizione, fine in enumerate(fine_slot):
            nominali = int((fine - ORIGINE_SRI) // np.timedelta64(1, "m")) - ritardi
            trovati = np.minimum(np.searchsorted(tempi_sri, nominali), tempi_sri.size - 1)
            presenti = tempi_sri[trovati] == nominali
            somma = np.zeros(forma[1:])
            minimo, massimo = np.inf, -np.inf
            for valori in esecutore.map(
                archivio.fotogramma, trovati[presenti], repeat(righe), repeat(colonne)
            ):
                validi = np.isfinite(valori)
                somma += np.where(validi, valori, 0.0)
                finiti[posizione] += validi
                if validi.any():
                    minimo = min(minimo, float(valori[validi].min()))
                    massimo = max(massimo, float(valori[validi].max()))
            conta = finiti[posizione]
            somme[posizione] = np.where(
                conta >= FOTOGRAMMI_MINIMI,
                somma * (MINUTI_FOTOGRAMMA / 60.0) * FOTOGRAMMI_PER_SLOT / np.maximum(conta, 1),
                np.nan,
            )
            diario.append(
                {
                    "fine": str(fine),
                    "fotogrammi_in_archivio": int(presenti.sum()),
                    "tasso_minimo_mm_h": numero(minimo),
                    "tasso_massimo_mm_h": numero(massimo),
                }
            )
            print(
                f"  slot {posizione + 1}/{len(fine_slot)} {fine}: fotogrammi "
                f"{presenti.sum()}/{FOTOGRAMMI_PER_SLOT}, {archivio.byte_scaricati / 1e6:.0f} MB, "
                f"{time.perf_counter() - avvio:.0f} s",
                flush=True,
            )
    return somme, finiti, diario


def estrai(
    somme: np.ndarray, righe: np.ndarray, colonne: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """`(slot, pluviometro)`: (a) la cella del pluviometro e (b) il massimo delle celle valide
    del 3 x 3 attorno, solo dove (a) e' valida."""
    cella = somme[:, righe, colonne].astype(np.float64)
    intorno = np.stack(
        [
            somme[:, righe + passo_riga, colonne + passo_colonna]
            for passo_riga in (-1, 0, 1)
            for passo_colonna in (-1, 0, 1)
        ]
    ).astype(np.float64)
    massimo = np.where(np.isfinite(intorno), intorno, -np.inf).max(axis=0)
    return cella, np.where(np.isfinite(cella), massimo, np.nan)


def inca_ai_pluviometri(
    pluviometri: dict[str, Any], primo_slot: int, n_slot: int
) -> dict[str, Any]:
    """`tp6` INCA-v1 (mm) al pixel piu' vicino a ogni pluviometro, `(slot, pluviometro)`."""
    with xr.open_zarr(STORE_INCA, consolidated=True, chunks=None) as store:
        tempi = store["valid_time"].values[primo_slot : primo_slot + n_slot]
        if not np.array_equal(tempi.astype("datetime64[m]"), asse_slot(primo_slot, n_slot)):
            raise RuntimeError(f"{STORE_INCA} non e' sull'asse degli slot ERA5")
        righe, colonne, distanze = piu_vicini(
            store["lat"].values.astype(np.float64),
            store["lon"].values.astype(np.float64),
            pluviometri["lat"],
            pluviometri["lon"],
        )
        tp6 = store["tp6"].isel(slot=slice(primo_slot, primo_slot + n_slot)).values
    valori = tp6[:, righe, colonne].astype(np.float64)
    valori[:, distanze > DISTANZA_MASSIMA_KM] = np.nan
    return {"valori": valori, "righe": righe, "colonne": colonne, "distanze": distanze}


def metriche(osservati: np.ndarray, stimati: np.ndarray) -> dict[str, Any]:
    """Rapporto delle somme, r di Pearson, MAE, POD e FAR (rapporto di falsi allarmi) a
    `SOGLIA_MM` sulle coppie date."""
    coppie = int(osservati.size)
    somma_osservata, somma_stimata = float(osservati.sum()), float(stimati.sum())
    variano = coppie >= 3 and osservati.std() > 0 and stimati.std() > 0
    evento_osservato, evento_stimato = osservati >= SOGLIA_MM, stimati >= SOGLIA_MM
    successi = int((evento_osservato & evento_stimato).sum())
    mancati = int((evento_osservato & ~evento_stimato).sum())
    falsi = int((~evento_osservato & evento_stimato).sum())
    return {
        "coppie": coppie,
        "somma_osservata_mm": somma_osservata,
        "somma_stimata_mm": somma_stimata,
        "rapporto": somma_stimata / somma_osservata if somma_osservata > 0 else None,
        "r": float(np.corrcoef(osservati, stimati)[0, 1]) if variano else None,
        "mae_mm": float(np.abs(stimati - osservati).mean()) if coppie else None,
        "pod": successi / (successi + mancati) if successi + mancati else None,
        "far": falsi / (successi + falsi) if successi + falsi else None,
        "successi": successi,
        "mancati": mancati,
        "falsi_allarmi": falsi,
    }


def gruppi(pluviometri: dict[str, Any], tenuti: np.ndarray) -> dict[str, np.ndarray]:
    """Pluviometri tenuti per gruppo: tutti, fasce di quota, i tre del Cadore insieme e da soli."""
    nomi = np.array([voce["nome"] for voce in pluviometri["voci"]])
    mancanti = sorted(set(CADORE) - set(nomi))
    if mancanti:
        raise RuntimeError(f"Pluviometri del Cadore non trovati: {mancanti}")
    insiemi = {"tutti": tenuti}
    for fascia in FASCE:
        insiemi[f"quota {fascia} m"] = tenuti & maschera_fascia(pluviometri["quota"], fascia)
    insiemi["Cadore (3)"] = tenuti & np.isin(nomi, CADORE)
    for nome in CADORE:
        insiemi[nome] = tenuti & (nomi == nome)
    return insiemi


def verdetto(per_gruppo: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """La regola fissata in anticipo; un valore mancante non la soddisfa."""
    motivi = []
    rapporto, pearson = per_gruppo["tutti"]["rapporto"], per_gruppo["tutti"]["r"]
    if rapporto is None or not RAPPORTO_AMMESSO[0] <= rapporto <= RAPPORTO_AMMESSO[1]:
        motivi.append(f"rapporto complessivo {testo(rapporto)} fuori da 0,75-1,25")
    if pearson is None or pearson < R_MINIMO:
        motivi.append(f"r {testo(pearson)} < {R_MINIMO}")
    for fascia in FASCE:
        valore = per_gruppo[f"quota {fascia} m"]["rapporto"]
        if valore is None or valore < RAPPORTO_FASCIA_MINIMO:
            motivi.append(f"fascia {fascia} m: rapporto {testo(valore)} < {RAPPORTO_FASCIA_MINIMO}")
    return {"esito": "NON PASSA" if motivi else "PASSA", "motivi": motivi}


def stampa_metriche(
    risultati: dict[str, dict[str, dict[str, Any]]], verdetti: dict[str, dict[str, Any]]
) -> None:
    colonne = ("pluv", "coppie", "oss mm", "stima mm", "rapp", "r", "MAE", "POD", "FAR")
    larghezze = (5, 7, 9, 9, 6, 6, 6, 6, 6)
    for chiave, nome in CANDIDATI.items():
        print(f"\n({chiave}) {nome}: {verdetti[chiave]['esito']}")
        print(
            f"{'gruppo':<26}"
            + "".join(f"{c:>{n}}" for c, n in zip(colonne, larghezze, strict=True))
        )
        for gruppo, valori in risultati[chiave].items():
            celle = (
                str(valori["pluviometri"]),
                str(valori["coppie"]),
                testo(valori["somma_osservata_mm"], 1),
                testo(valori["somma_stimata_mm"], 1),
                testo(valori["rapporto"]),
                testo(valori["r"]),
                testo(valori["mae_mm"]),
                testo(valori["pod"]),
                testo(valori["far"]),
            )
            print(
                f"{gruppo:<26}"
                + "".join(f"{c:>{n}}" for c, n in zip(celle, larghezze, strict=True))
            )
        for motivo in verdetti[chiave]["motivi"]:
            print(f"  - {motivo}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--solo-settimana", action="store_true", help="sceglie la settimana e si ferma (no radar)"
    )
    parser.add_argument("--paralleli", type=int, default=8, help="letture HTTP in parallelo")
    parser.add_argument("--uscita", type=Path, default=PROJECT_ROOT / "datasets" / "radar_dpc")
    args = parser.parse_args()
    avvio = time.perf_counter()

    pluviometri = leggi_pluviometri()
    settimana = scegli_settimana(pluviometri)
    stampa_settimana(settimana, pluviometri)
    if args.solo_settimana:
        return

    inizio = settimana["scelta"]["indice"]
    tratto = slice(inizio, inizio + GIORNI * SLOT_PER_GIORNO)
    fine_slot = pluviometri["fine_slot"][tratto]
    osservati = pluviometri["tp6"][tratto]
    archivio = ArchivioSri(URL_SRI, args.paralleli)
    tempi_sri = archivio.array("time")
    lat, lon = archivio.array("lat"), archivio.array("lon")
    righe, colonne, distanze = piu_vicini(lat, lon, pluviometri["lat"], pluviometri["lon"])
    if (distanze > DISTANZA_MASSIMA_KM).any():
        raise RuntimeError("Un pluviometro e' fuori dalla griglia SRI")
    ritaglio = (
        slice(righe.min() - 1, righe.max() + 2),
        slice(colonne.min() - 1, colonne.max() + 2),
    )
    print(
        f"\nSRI: ritaglio righe {ritaglio[0].start}-{ritaglio[0].stop - 1}, colonne "
        f"{ritaglio[1].start}-{ritaglio[1].stop - 1}; pluviometro-centro cella <= "
        f"{distanze.max():.2f} km; {len(fine_slot)} slot da {FOTOGRAMMI_PER_SLOT} fotogrammi"
    )
    avvio_radar = time.perf_counter()
    somme, finiti, diario = somme_sri(archivio, tempi_sri, fine_slot, *ritaglio)
    durata_radar = time.perf_counter() - avvio_radar
    righe_ritaglio, colonne_ritaglio = righe - ritaglio[0].start, colonne - ritaglio[1].start
    sri_cella, sri_massimo = estrai(somme, righe_ritaglio, colonne_ritaglio)
    inca = inca_ai_pluviometri(pluviometri, pluviometri["primo_slot"] + inizio, len(fine_slot))

    validita = np.isfinite(sri_cella).mean(axis=0)
    tenuti = validita >= VALIDITA_MINIMA_SRI
    candidati = {"a": sri_cella, "b": sri_massimo, "c": inca["valori"]}
    con_sri = np.isfinite(osservati) & np.isfinite(sri_cella) & tenuti[None, :]
    coppie = con_sri & np.isfinite(inca["valori"])
    insiemi = gruppi(pluviometri, tenuti)
    risultati: dict[str, dict[str, dict[str, Any]]] = {}
    for chiave, valori in candidati.items():
        risultati[chiave] = {}
        for nome, insieme in insiemi.items():
            maschera = coppie & insieme[None, :]
            risultati[chiave][nome] = {
                "pluviometri": int(maschera.any(axis=0).sum()),
                **metriche(osservati[maschera], valori[maschera]),
            }
    verdetti = {chiave: verdetto(risultati[chiave]) for chiave in CANDIDATI}
    tabella = []
    for indice, voce in enumerate(pluviometri["voci"]):
        sue = coppie[:, indice]
        tabella.append(
            {
                "id": voce["id"],
                "nome": voce["nome"],
                "lat": voce["lat"],
                "lon": voce["lon"],
                "quota_m": voce["quota_m"],
                "sri_riga": int(righe[indice]),
                "sri_colonna": int(colonne[indice]),
                "sri_distanza_km": round(float(distanze[indice]), 3),
                "inca_riga": int(inca["righe"][indice]),
                "inca_colonna": int(inca["colonne"][indice]),
                "inca_distanza_km": round(float(inca["distanze"][indice]), 3),
                "validita_sri": round(float(validita[indice]), 3),
                "tenuto": bool(tenuti[indice]),
                "coppie": int(sue.sum()),
                "osservata_mm": float(osservati[sue, indice].sum()),
                **{
                    f"{chiave}_mm": float(valori[sue, indice].sum())
                    for chiave, valori in candidati.items()
                },
            }
        )
    print("\npluviometri per quota (SRI = quota di slot con (a) valida; somme in mm sulle coppie):")
    print(
        f"{'id':>5} {'nome':<30}{'quota':>6}{'SRI':>6}{'coppie':>7}"
        f"{'oss':>7}{'(a)':>7}{'(b)':>7}{'(c)':>7}"
    )
    for riga in sorted(tabella, key=lambda voce: voce["quota_m"]):
        print(
            f"{riga['id']:>5} {riga['nome'][:29]:<30}{riga['quota_m']:>6.0f}"
            f"{riga['validita_sri']:>6.2f}{riga['coppie']:>7}{riga['osservata_mm']:>7.1f}"
            f"{riga['a_mm']:>7.1f}{riga['b_mm']:>7.1f}{riga['c_mm']:>7.1f}"
            + ("" if riga["tenuto"] else "  escluso: SRI valida < 50%")
        )
    conteggi = {
        "pluviometri_riquadro": int(tenuti.size),
        "pluviometri_tenuti": int(tenuti.sum()),
        "pluviometri_con_coppie": int(coppie.any(axis=0).sum()),
        "slot": len(fine_slot),
        "coppie": int(coppie.sum()),
        "coppie_perse_per_inca": int((con_sri & ~np.isfinite(inca["valori"])).sum()),
        "osservazioni_valide": int(np.isfinite(osservati).sum()),
        "fotogrammi_attesi": len(fine_slot) * FOTOGRAMMI_PER_SLOT,
        "fotogrammi_in_archivio": sum(voce["fotogrammi_in_archivio"] for voce in diario),
    }
    print("\n" + ", ".join(f"{chiave} {valore}" for chiave, valore in conteggi.items()))
    stampa_metriche(risultati, verdetti)

    args.uscita.mkdir(parents=True, exist_ok=True)
    etichetta = settimana["scelta"]["primo_giorno"].replace("-", "")
    n_slot, n_pluviometri = osservati.shape
    pd.DataFrame(
        {
            "fine_slot": np.repeat(fine_slot.astype(str), n_pluviometri),
            "id": np.tile([voce["id"] for voce in pluviometri["voci"]], n_slot),
            "nome": np.tile([voce["nome"] for voce in pluviometri["voci"]], n_slot),
            "quota_m": np.tile(pluviometri["quota"], n_slot),
            "osservata_mm": osservati.ravel(),
            "sri_cella_mm": sri_cella.ravel(),
            "sri_massimo_3x3_mm": sri_massimo.ravel(),
            "inca_mm": inca["valori"].ravel(),
            "fotogrammi_sri_finiti": finiti[:, righe_ritaglio, colonne_ritaglio].ravel(),
            "tenuto": np.tile(tenuti, n_slot),
            "coppia": coppie.ravel(),
        }
    ).to_csv(args.uscita / f"coppie_{etichetta}.csv", index=False)
    np.savez_compressed(
        args.uscita / f"somme_sri_{etichetta}.npz",
        somme_mm=somme,
        fotogrammi_finiti=finiti,
        lat=lat[ritaglio].astype(np.float32),
        lon=lon[ritaglio].astype(np.float32),
        origine_ritaglio=np.array([ritaglio[0].start, ritaglio[1].start]),
        fine_slot=fine_slot,
    )
    esito = {
        "creato_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "fonti": {
            "sri": f"{URL_SRI} (IT-DPC-SRI v0.1.0, CC BY-SA 4.0, DPC e FBK; solo radar)",
            "pluviometri": "datasets/stazioni_punti_6h.zarr (ARPAV)",
            "inca": "datasets/inca_vigo_6h.zarr (INCA-v1 tp6, CC BY 4.0 GeoSphere Austria)",
        },
        "regola": {
            "candidato": "a",
            "rapporto_ammesso": RAPPORTO_AMMESSO,
            "r_minimo": R_MINIMO,
            "rapporto_fascia_minimo": RAPPORTO_FASCIA_MINIMO,
            "fasce_m": FASCE,
            "soglia_mm": SOGLIA_MM,
            "fotogrammi_minimi": FOTOGRAMMI_MINIMI,
            "validita_minima_sri": VALIDITA_MINIMA_SRI,
        },
        "settimana": {**settimana, "fine_slot": [str(tempo) for tempo in fine_slot]},
        "conteggi": conteggi,
        "metriche": risultati,
        "verdetti": verdetti,
        "pluviometri": tabella,
        "slot_sri": diario,
        "scaricati_mb": round(archivio.byte_scaricati / 1e6, 1),
        "richieste_http": archivio.richieste,
        "durata_radar_s": round(durata_radar, 1),
        "durata_s": round(time.perf_counter() - avvio, 1),
    }
    percorso = args.uscita / f"prova_radar_dpc_{etichetta}.json"
    percorso.write_text(json.dumps(esito, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"\nVERDETTO SRI (a): {verdetti['a']['esito']}; scaricati {esito['scaricati_mb']} MB in "
        f"{archivio.richieste} richieste; radar {durata_radar:.0f} s, totale {esito['durata_s']} s"
    )
    print(f"risultati in {args.uscita}")


if __name__ == "__main__":
    with registra_esecuzione("prova_radar_dpc"):
        main()
