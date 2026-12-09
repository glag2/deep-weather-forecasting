"""Corse IFS delle 00 UTC come canali in coda all'ingresso a 1 km di WindowGist con INCA (D41 v1).

Per una finestra il cui istante di riferimento T0 (l'ultimo slot d'ingresso) cade alle 00 UTC
si legge la corsa IFS di quel giorno in `datasets/ifs_corse_dolomiti`
(`scripts/scarica_storico_ifs.py`: riquadro a 0,25 gradi 45,25-48,0 N e 10,5-14,5 E con le
latitudini da nord a sud, step +6...+120 h, t2m in gradi, vento in m/s, tp cumulata
dall'inizio della corsa in m). Lo step 6(k+1) h e' la scadenza k della rete (T0 + 6(k+1) h);
la pioggia e' quella delle 6 ore che finiscono allo step, (t - 6 h, t] come `tp` e come `tp6`
di INCA, in mm e mai negativa. I campi passano sui pixel INCA per interpolazione bilineare in
latitudine e longitudine, nell'ordine (y, x) dell'ingresso INCA (righe da sud a nord, come lo
store), e si normalizzano con `normalizza_inca`: t2m, u10 e v10 come i canali INCA omonimi, la
pioggia come `tp` (statistiche ERA5 della corsa, da mm a m).

Gli 81 canali, dopo i 212 di INCA: t2m, u10, v10 e tp6 alle 20 scadenze, poi la disponibilita'
(1 se la corsa c'e'). Senza corsa (T0 non alle 00 UTC, giorno assente) sono tutti zero, ed e'
cosi' che `DatasetCorseIfs` li spegne nel 10% dei campioni di addestramento.

Uso:
    inca = LettoreInca(config.inca_path)
    corse = LettoreCorseIfs(config.data_root / CARTELLA_CORSE, inca.lat, inca.lon, stats)
    canali = corse.canali(datetime(2026, 2, 7))  # (81, y, x)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from dwf.data.dataset import DatasetError, WeatherWindowDataset
from dwf.data.features import NormStats
from dwf.data.inca import KEY_INCA, NORMALIZZAZIONE_INCA, normalizza_inca

CARTELLA_CORSE = "ifs_corse_dolomiti"
# Nomi delle variabili INCA: si normalizzano come i canali INCA omonimi (`NORMALIZZAZIONE_INCA`).
VARIABILI_CORSE = ("t2m", "u10", "v10", "tp6")
SCADENZE_ORE = tuple(range(6, 121, 6))
CANALI_CORSE_IFS = len(VARIABILI_CORSE) * len(SCADENZE_ORE) + 1
ORA_DELLA_CORSA = 0
QUOTA_CORSE_SPENTE = 0.1
# Generatore proprio dello spegnimento: INCA usa 13, le stazioni 11, ritaglio, IMERG e neve 3, 5
# e 19 (`dwf.data.dataset`).
SEME_CORSE_SPENTE = 17
CAMPI_LETTI = ("t2m", "u10", "v10", "tp")


class CorseIfsError(RuntimeError):
    """Archivio delle corse IFS assente, su un'altra griglia o che non copre i pixel INCA."""


def nome_corsa(giorno: date) -> str:
    """Nome del file della corsa delle 00 UTC di `giorno` (`scripts/scarica_storico_ifs.py`)."""
    return f"{giorno:%Y%m%d}00_ifs_dolomiti.npz"


def nomi_canali() -> list[str]:
    """Nomi dei canali IFS nell'ordine del tensore."""
    return [
        *(f"ifs_{nome}_+{ore:03d}h" for nome in VARIABILI_CORSE for ore in SCADENZE_ORE),
        "ifs_disponibile",
    ]


def descrizione_canali(stats: NormStats) -> dict[str, Any]:
    """Canali, interpolazione e normalizzazione usati, per i metadati del modello."""
    normalizzazione = {}
    for nome in VARIABILI_CORSE:
        variabile, fattore = NORMALIZZAZIONE_INCA[nome]
        normalizzazione[nome] = {
            "come": variabile,
            "fattore_unita": fattore,
            "transform": stats.transform[variabile],
            "scale": float(stats.scale[variabile]),
            "mean": float(stats.mean[variabile]),
            "std": float(stats.std[variabile]),
        }
    return {
        "archivio": CARTELLA_CORSE,
        "ora_della_corsa": ORA_DELLA_CORSA,
        "variabili": list(VARIABILI_CORSE),
        "scadenze_ore": list(SCADENZE_ORE),
        "canali": nomi_canali(),
        "interpolazione": "bilineare in latitudine e longitudine sui pixel INCA",
        "pioggia": "mm nelle 6 ore che finiscono allo step, dalla tp cumulata",
        "normalizzazione": normalizzazione,
        "quota_spenta_addestramento": QUOTA_CORSE_SPENTE,
    }


def cumulata_monotona(cumulata: np.ndarray) -> np.ndarray:
    """Cumulata dall'inizio della corsa (step sul primo asse) resa non decrescente col minimo a
    ritroso, che conserva il totale della corsa; i valori mancanti restano mancanti."""
    # Dal 21/10/2026 l'open data IFS quantizza le cumulate a 0,06-0,12 mm: i passi +q, -q
    # tagliati a zero aggiungevano pioggia che la corsa non ha.
    valori = np.asarray(cumulata, dtype=np.float64)
    monotona = np.fmin.accumulate(valori[::-1], axis=0)[::-1]
    return np.where(np.isnan(valori), np.nan, monotona)


def pioggia_6h_mm(tp_cumulata_m: np.ndarray) -> np.ndarray:
    """Pioggia in mm delle 6 ore che finiscono a ogni step, da `tp` cumulata dall'inizio della
    corsa in m con gli step a passi di 6 ore sul primo asse, resa prima non decrescente
    (`cumulata_monotona`)."""
    cumulata = cumulata_monotona(tp_cumulata_m)
    passi = np.diff(cumulata, axis=0, prepend=0.0)
    return (1000.0 * np.maximum(passi, 0.0)).astype(np.float32)


def indice_frazionario(asse: np.ndarray, valori: np.ndarray) -> np.ndarray:
    """Posizione frazionaria di `valori` lungo un asse crescente o decrescente."""
    asse = np.asarray(asse, dtype=np.float64)
    if asse.ndim != 1 or asse.size < 2:
        raise CorseIfsError("l'asse della griglia IFS deve avere almeno due valori")
    passi = np.diff(asse)
    if not (np.all(passi > 0) or np.all(passi < 0)):
        raise CorseIfsError("asse della griglia IFS non monotono")
    posizioni = np.arange(asse.size, dtype=np.float64)
    if passi[0] < 0:
        asse, posizioni = asse[::-1], posizioni[::-1]
    valori = np.asarray(valori, dtype=np.float64)
    if valori.min() < asse[0] or valori.max() > asse[-1]:
        raise CorseIfsError(
            f"punti fra {valori.min():.3f} e {valori.max():.3f} fuori dalla griglia IFS "
            f"({asse[0]:.3f}-{asse[-1]:.3f})"
        )
    return np.interp(valori, asse, posizioni)


@dataclass(frozen=True)
class PesiBilineari:
    """Per ogni punto `(y, x)`: prima riga e prima colonna della cella IFS e pesi frazionari."""

    righe: np.ndarray
    colonne: np.ndarray
    peso_righe: np.ndarray
    peso_colonne: np.ndarray


def pesi_bilineari(
    lat_griglia: np.ndarray, lon_griglia: np.ndarray, lat: np.ndarray, lon: np.ndarray
) -> PesiBilineari:
    """Pesi per portare campi `(..., lat, lon)` della griglia sui punti `lat`, `lon`."""
    righe = indice_frazionario(lat_griglia, lat)
    colonne = indice_frazionario(lon_griglia, lon)
    prima_riga = np.clip(np.floor(righe), 0, len(lat_griglia) - 2).astype(np.int64)
    prima_colonna = np.clip(np.floor(colonne), 0, len(lon_griglia) - 2).astype(np.int64)
    return PesiBilineari(prima_riga, prima_colonna, righe - prima_riga, colonne - prima_colonna)


def interpola_bilineare(campo: np.ndarray, pesi: PesiBilineari) -> np.ndarray:
    """`(..., lat, lon)` sulla griglia IFS -> `(..., *forma dei punti)` in float32."""
    valori = np.asarray(campo, dtype=np.float64)
    riga, colonna = pesi.righe, pesi.colonne
    peso_riga, peso_colonna = pesi.peso_righe, pesi.peso_colonne
    lungo_prima = (
        valori[..., riga, colonna] * (1.0 - peso_colonna)
        + valori[..., riga, colonna + 1] * peso_colonna
    )
    lungo_seconda = (
        valori[..., riga + 1, colonna] * (1.0 - peso_colonna)
        + valori[..., riga + 1, colonna + 1] * peso_colonna
    )
    return (lungo_prima * (1.0 - peso_riga) + lungo_seconda * peso_riga).astype(np.float32)


class LettoreCorseIfs:
    """Corse IFS delle 00 UTC sui pixel INCA: campi fisici (`campi`) e canali (`canali`).

    `lat` e `lon` sono quelli dello store INCA `(y, x)`; la griglia IFS viene dal primo file
    dell'archivio e ogni corsa letta deve averla uguale.
    """

    def __init__(self, cartella: Path, lat: np.ndarray, lon: np.ndarray, stats: NormStats) -> None:
        self.cartella = Path(cartella)
        file = sorted(self.cartella.glob("*_ifs_dolomiti.npz"))
        if not file:
            raise CorseIfsError(f"Nessuna corsa IFS in {self.cartella}")
        with np.load(file[0]) as corsa:
            self.lat_griglia = np.asarray(corsa["latitudini"])
            self.lon_griglia = np.asarray(corsa["longitudini"])
        self.forma = tuple(int(lato) for lato in np.shape(lat))
        self.pesi = pesi_bilineari(self.lat_griglia, self.lon_griglia, lat, lon)
        self.stats = stats

    def percorso(self, riferimento: datetime) -> Path | None:
        """File della corsa per l'istante di riferimento; None se T0 non e' alle 00 UTC o manca."""
        if (riferimento.hour, riferimento.minute, riferimento.second) != (ORA_DELLA_CORSA, 0, 0):
            return None
        percorso = self.cartella / nome_corsa(riferimento.date())
        return percorso if percorso.is_file() else None

    def campi(self, riferimento: datetime) -> dict[str, np.ndarray] | None:
        """t2m (gradi), u10, v10 (m/s) e tp6 (mm) `(scadenza, y, x)` sui pixel INCA; None senza
        corsa o con valori non finiti."""
        percorso = self.percorso(riferimento)
        if percorso is None:
            return None
        with np.load(percorso) as corsa:
            if not (
                np.array_equal(corsa["latitudini"], self.lat_griglia)
                and np.array_equal(corsa["longitudini"], self.lon_griglia)
            ):
                raise CorseIfsError(f"{percorso.name}: griglia diversa da quella dell'archivio")
            grezzi = {nome: np.asarray(corsa[nome], dtype=np.float32) for nome in CAMPI_LETTI}
        attesa = (len(SCADENZE_ORE), self.lat_griglia.size, self.lon_griglia.size)
        for nome, valori in grezzi.items():
            if valori.shape != attesa:
                raise CorseIfsError(
                    f"{percorso.name}: {nome} ha forma {valori.shape}, attesa {attesa}"
                )
        if not all(np.isfinite(valori).all() for valori in grezzi.values()):
            return None
        grezzi["tp6"] = pioggia_6h_mm(grezzi.pop("tp"))
        return {nome: interpola_bilineare(grezzi[nome], self.pesi) for nome in VARIABILI_CORSE}

    def canali(self, riferimento: datetime) -> np.ndarray:
        """`(CANALI_CORSE_IFS, y, x)` normalizzati, l'ultimo e' la disponibilita'; zeri senza
        corsa."""
        uscita = np.zeros((CANALI_CORSE_IFS, *self.forma), dtype=np.float32)
        campi = self.campi(riferimento)
        if campi is None:
            return uscita
        scadenze = len(SCADENZE_ORE)
        for posizione, nome in enumerate(VARIABILI_CORSE):
            uscita[posizione * scadenze : (posizione + 1) * scadenze] = normalizza_inca(
                nome, campi[nome], self.stats
            )
        uscita[-1] = 1.0
        return uscita


class DatasetCorseIfs(WeatherWindowDataset):
    """`WeatherWindowDataset` con i canali IFS di `LettoreCorseIfs` in coda all'ingresso INCA.

    In addestramento (ritagli non deterministici) i canali IFS si spengono come per una corsa
    assente con probabilita' `quota_spenta` per campione, col generatore del campione quando il
    campionatore da' la chiave (`dwf.data.dataset.ChiaveCampione`: seme, epoca, finestra), se no
    con uno proprio per operaio seminato dal seme del dataset; in validazione restano sempre.
    """

    def __init__(
        self,
        *args: Any,
        corse: LettoreCorseIfs,
        quota_spenta: float = QUOTA_CORSE_SPENTE,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        if not self.layout.include_inca:
            raise DatasetError("Le corse IFS entrano nell'ingresso INCA: serve include_inca")
        if not 0.0 <= quota_spenta < 1.0:
            raise DatasetError(f"quota_spenta fuori da [0, 1): {quota_spenta}")
        self.corse = corse
        self.quota_spenta = quota_spenta
        self._generatori_corse: dict[int, np.random.Generator] = {}

    def _campione_inca(self, inizio: int) -> dict[str, torch.Tensor]:
        campione = super()._campione_inca(inizio)
        canali = self.corse.canali(self.reader.valid_time(inizio + self.input_slots - 1))
        if not self.deterministic_crops and self.quota_spenta > 0.0:
            generatore = self._generatore_dell_operaio(self._generatori_corse, SEME_CORSE_SPENTE)
            if generatore.random() < self.quota_spenta:
                canali = np.zeros_like(canali)
        campione[KEY_INCA] = torch.cat([campione[KEY_INCA], torch.from_numpy(canali)])
        return campione


__all__ = [
    "CANALI_CORSE_IFS",
    "CARTELLA_CORSE",
    "QUOTA_CORSE_SPENTE",
    "SCADENZE_ORE",
    "SEME_CORSE_SPENTE",
    "VARIABILI_CORSE",
    "CorseIfsError",
    "DatasetCorseIfs",
    "LettoreCorseIfs",
    "PesiBilineari",
    "cumulata_monotona",
    "descrizione_canali",
    "indice_frazionario",
    "interpola_bilineare",
    "nome_corsa",
    "nomi_canali",
    "pesi_bilineari",
    "pioggia_6h_mm",
]
