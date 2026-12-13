"""Dataset del prototipo satellite: unisce store ERA5, maschere nuvole e tabella dei fold.

NOTA DA RIVEDERE. Questo modulo e' stato scritto prima che il trasferimento dei dati fosse
completo, quindi e' stato provato solo sulle tabelle e su una parte dello store. Va
ricontrollato quando il dataset locale e' integro, in particolare: i tempi di lettura per
campione, il comportamento ai bordi dei fold e la coerenza degli indici satellitari.

Tre insidie che questo modulo esiste per evitare.

La prima e' la fuga di informazione: nessuno slot di uscita puo' comparire fra gli
ingressi, e l'intera finestra deve restare dentro lo stesso blocco del fold. Qui e'
verificato a costruzione, non lasciato alla buona fede.

La seconda e' la normalizzazione: media e deviazione vanno calcolate solo sulle finestre di
addestramento del fold scelto. Usare l'intero record farebbe entrare il periodo di test
dalla porta di servizio.

La terza e' l'assenza del satellite: prima del 2009 non esiste, e passare zero
insegnerebbe al modello che per sette anni il cielo era sereno. L'assenza viaggia nel
canale di disponibilita', distinta dalla classe "nessun dato" che invece e' una
osservazione.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
import xarray as xr
from torch.utils.data import Dataset

CLASSI_CLM = 4
SCALA_FRAZIONI = 255.0


@dataclass(frozen=True)
class Normalizzazione:
    """Media e deviazione standard per variabile, in unita' fisiche."""

    variabili: tuple[str, ...]
    media: np.ndarray
    deviazione: np.ndarray

    def salva(self, percorso: Path) -> None:
        np.savez(
            percorso,
            variabili=np.array(self.variabili),
            media=self.media,
            deviazione=self.deviazione,
        )

    @classmethod
    def carica(cls, percorso: Path) -> Normalizzazione:
        dati = np.load(percorso, allow_pickle=False)
        return cls(
            variabili=tuple(str(v) for v in dati["variabili"]),
            media=dati["media"].astype(np.float32),
            deviazione=dati["deviazione"].astype(np.float32),
        )

    def per(self, variabili: tuple[str, ...]) -> Normalizzazione:
        posizione = {nome: i for i, nome in enumerate(self.variabili)}
        mancanti = [nome for nome in variabili if nome not in posizione]
        if mancanti:
            raise KeyError(f"statistiche assenti per {mancanti}")
        indici = [posizione[nome] for nome in variabili]
        return Normalizzazione(variabili, self.media[indici], self.deviazione[indici])


def inizi_campione(tabella_fold: Path, fold: int, split: str) -> np.ndarray:
    """Slot iniziali delle finestre ammesse per un fold e uno split."""
    tabella = pl.read_parquet(tabella_fold)
    selezione = tabella.filter(
        (pl.col("fold") == fold) & (pl.col("split") == split) & pl.col("is_sample_start")
    )
    if selezione.height == 0:
        raise ValueError(f"nessun campione per fold {fold}, split {split}")
    return selezione["slot_index"].to_numpy().astype(np.int64)


def _slot_dello_split(tabella_fold: Path, fold: int, split: str) -> set[int]:
    tabella = pl.read_parquet(tabella_fold)
    selezione = tabella.filter((pl.col("fold") == fold) & (pl.col("split") == split))
    return set(selezione["slot_index"].to_list())


def verifica_finestre(
    tabella_fold: Path,
    fold: int,
    split: str,
    inizi: np.ndarray,
    slot_ingresso: int,
    slot_uscita: int,
    slot_utilizzabili: set[int],
) -> None:
    """Ogni finestra deve stare dentro il proprio blocco e su slot utilizzabili.

    E' il controllo contro la fuga di informazione: se una finestra sconfinasse nel blocco
    successivo, il modello vedrebbe slot che in valutazione non dovrebbe conoscere.
    """
    ammessi = _slot_dello_split(tabella_fold, fold, split)
    lunghezza = slot_ingresso + slot_uscita
    for inizio in inizi:
        finestra = range(int(inizio), int(inizio) + lunghezza)
        fuori = [s for s in finestra if s not in ammessi]
        if fuori:
            raise ValueError(f"finestra da {inizio} esce dallo split {split}: slot {fuori[:5]}")
        inutilizzabili = [s for s in finestra if s not in slot_utilizzabili]
        if inutilizzabili:
            raise ValueError(
                f"finestra da {inizio} tocca slot non utilizzabili: {inutilizzabili[:5]}"
            )


def slot_utilizzabili(tabella_slot: Path) -> set[int]:
    tabella = pl.read_parquet(tabella_slot).filter(pl.col("usable"))
    return set(tabella["slot_index"].to_list())


def calcola_normalizzazione(
    era5: Path,
    tabella_fold: Path,
    fold: int,
    variabili: tuple[str, ...],
    campioni: int = 512,
    seme: int = 1234,
) -> Normalizzazione:
    """Statistiche sui soli slot di addestramento del fold, su un sottoinsieme casuale.

    Un sottoinsieme basta: con centinaia di campi da centomila celle l'errore sulla media
    e' trascurabile, e leggere tutto lo store costerebbe un'ora per niente.
    """
    tabella = pl.read_parquet(tabella_fold).filter(
        (pl.col("fold") == fold) & (pl.col("split") == "train")
    )
    disponibili = tabella["slot_index"].to_numpy()
    generatore = np.random.default_rng(seme)
    scelti = np.sort(
        generatore.choice(disponibili, size=min(campioni, disponibili.size), replace=False)
    )

    dataset = xr.open_zarr(era5, consolidated=True)
    medie = np.zeros(len(variabili), dtype=np.float64)
    quadrati = np.zeros(len(variabili), dtype=np.float64)
    for indice, nome in enumerate(variabili):
        valori = dataset[nome].isel(slot=scelti).values.astype(np.float64)
        medie[indice] = valori.mean()
        quadrati[indice] = (valori**2).mean()

    varianza = np.maximum(quadrati - medie**2, 1e-12)
    return Normalizzazione(
        variabili, medie.astype(np.float32), np.sqrt(varianza).astype(np.float32)
    )


class SatelliteFusionDataset(Dataset):
    """Finestre scorrevoli su ERA5, con maschere nuvole allineate e campi statici.

    Ogni elemento restituisce:

    ``state``               ``(slot_ingresso, n_variabili, lat, lon)`` normalizzato
    ``target``              ``(slot_uscita, n_variabili, lat, lon)`` normalizzato
    ``static``              ``(n_statiche, lat, lon)`` normalizzato
    ``satellite``           ``(slot_satellite, 4, lat, lon)`` frazioni di classe
    ``satellite_available`` ``(slot_satellite, lat, lon)``
    ``satellite_age``       ``(slot_satellite,)`` in minuti
    """

    def __init__(
        self,
        era5: Path,
        tabelle: Path,
        fold: int,
        split: str,
        variabili: tuple[str, ...],
        slot_ingresso: int = 21,
        slot_uscita: int = 9,
        maschere: Path | None = None,
        statiche: Path | None = None,
        variabili_statiche: tuple[str, ...] = (),
        slot_satellite: int = 8,
        normalizzazione: Normalizzazione | None = None,
        verifica: bool = True,
    ) -> None:
        self.era5 = Path(era5)
        self.maschere = Path(maschere) if maschere is not None else None
        self.statiche = Path(statiche) if statiche is not None else None
        self.variabili = tuple(variabili)
        self.variabili_statiche = tuple(variabili_statiche)
        self.slot_ingresso = slot_ingresso
        self.slot_uscita = slot_uscita
        self.slot_satellite = min(slot_satellite, slot_ingresso)

        tabelle = Path(tabelle)
        self.inizi = inizi_campione(tabelle / "folds.parquet", fold, split)
        if verifica:
            verifica_finestre(
                tabelle / "folds.parquet",
                fold,
                split,
                self.inizi,
                slot_ingresso,
                slot_uscita,
                slot_utilizzabili(tabelle / "slots.parquet"),
            )

        if normalizzazione is None:
            normalizzazione = calcola_normalizzazione(
                self.era5, tabelle / "folds.parquet", fold, self.variabili
            )
        self.normalizzazione = normalizzazione.per(self.variabili)

        self._era5_aperto: xr.Dataset | None = None
        self._maschere_aperte: xr.Dataset | None = None
        self._statiche_cache: torch.Tensor | None = None

    def __len__(self) -> int:
        return int(self.inizi.size)

    def _dataset_era5(self) -> xr.Dataset:
        # Apertura pigra: con piu' processi di caricamento ognuno deve avere il suo handle.
        if self._era5_aperto is None:
            self._era5_aperto = xr.open_zarr(self.era5, consolidated=True)
        return self._era5_aperto

    def _dataset_maschere(self) -> xr.Dataset | None:
        if self.maschere is None:
            return None
        if self._maschere_aperte is None:
            self._maschere_aperte = xr.open_zarr(self.maschere, consolidated=True)
        return self._maschere_aperte

    def _campi_statici(self) -> torch.Tensor | None:
        if self.statiche is None or not self.variabili_statiche:
            return None
        if self._statiche_cache is None:
            dataset = xr.open_zarr(self.statiche, consolidated=True)
            strati = []
            for nome in self.variabili_statiche:
                valori = dataset[nome].values
                while valori.ndim > 2:
                    valori = valori[0]
                valori = np.asarray(valori, dtype=np.float32)
                scarto = float(valori.std())
                strati.append((valori - float(valori.mean())) / (scarto if scarto > 0 else 1.0))
            self._statiche_cache = torch.from_numpy(np.stack(strati))
        return self._statiche_cache

    def _leggi_finestra(self, inizio: int) -> np.ndarray:
        lunghezza = self.slot_ingresso + self.slot_uscita
        dataset = self._dataset_era5()
        fetta = slice(inizio, inizio + lunghezza)
        campi = [dataset[nome].isel(slot=fetta).values for nome in self.variabili]
        return np.stack(campi, axis=1).astype(np.float32)

    def _leggi_satellite(self, inizio: int) -> dict[str, torch.Tensor] | None:
        maschere = self._dataset_maschere()
        if maschere is None or self.slot_satellite == 0:
            return None
        primo = inizio + self.slot_ingresso - self.slot_satellite
        fetta = slice(primo, primo + self.slot_satellite)

        frazioni = maschere["frazioni"].isel(slot=fetta).values.astype(np.float32) / SCALA_FRAZIONI
        osservato = maschere["osservato"].isel(slot=fetta).values.astype(np.float32)
        eta = maschere["eta_minuti"].isel(slot=fetta).values.astype(np.float32)
        copertura = (maschere["pixel_per_cella"].values > 0).astype(np.float32)

        # Disponibilita' per pixel: serve sia lo slot scaricato sia la cella dentro il disco.
        disponibile = osservato[:, None, None] * copertura[None, :, :]
        return {
            "satellite": torch.from_numpy(frazioni),
            "satellite_available": torch.from_numpy(disponibile),
            "satellite_age": torch.from_numpy(eta),
        }

    def __getitem__(self, indice: int) -> dict[str, torch.Tensor]:
        inizio = int(self.inizi[indice])
        finestra = self._leggi_finestra(inizio)

        media = self.normalizzazione.media[None, :, None, None]
        deviazione = self.normalizzazione.deviazione[None, :, None, None]
        finestra = (finestra - media) / deviazione

        elemento = {
            "state": torch.from_numpy(finestra[: self.slot_ingresso]),
            "target": torch.from_numpy(finestra[self.slot_ingresso :]),
            "slot_iniziale": torch.tensor(inizio, dtype=torch.int64),
        }

        statiche = self._campi_statici()
        if statiche is not None:
            elemento["static"] = statiche

        satellite = self._leggi_satellite(inizio)
        if satellite is not None:
            elemento.update(satellite)
        return elemento
