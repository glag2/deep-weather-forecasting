"""Correzione in uscita della neve fresca a 24 h: da ERA5, il bersaglio di H, ai campi neve.

Sui campi neve di Meteotrentino ERA5 sottostima di ~1,8 volte i giorni nevosi (todo A10), e H,
che impara ERA5, eredita la sottostima. La correzione si stima per fascia di quota del CAMPO (il
punto osservato) sulle coppie campo-giorno di `scripts/confronta_neve_meteotrentino.py` (cella
ERA5 piu' vicina, 24 h che finiscono alle 06 UTC del giorno del rilievo), solo nei periodi di
adattamento, fuori da R e dalla validazione del fold 94. Per fascia: (a) rapporto delle medie nei
giorni bagnati (osservato o ERA5 >= 1 mm); (b) mappatura empirica dei quantili ERA5 -> osservato
sugli stessi giorni; (c) per ogni soglia osservata X la soglia ERA5 superata con la stessa
frequenza di "osservato >= X". `swe_corretta` applica (a) o (b) alla SWE, `probabilita_corrette`
usa (c) per le teste per soglia.

Uso:
    correzione = stima_correzione(pd.read_csv(coppie_csv, dtype={"campo": str}))
    salva_correzione(correzione, Path("correzione_neve.json"))
    correzione = carica_correzione(Path("correzione_neve.json"))
    swe = swe_corretta(swe_mm, quota_m, correzione)
    p = probabilita_corrette({1.0: p1, 10.0: p10, 20.0: p20}, quota_m, correzione)
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dwf.neve24 import SOGLIE_MM

VERSIONE = 1
SOGLIA_BAGNATO_MM = SOGLIE_MM[0]
CONFINI_FASCE_M: tuple[float, ...] = (700.0, 1200.0, 1700.0)
GIORNI_NEVOSI_MINIMI = 15
# Per data del rilievo (24 h fino alle 06 UTC). Il primo finisce 30 slot prima di R
# (01/10/2023); il secondo 30 slot prima della validazione del fold 94, slot [35190, 35430) =
# 01/02/2026 12 UTC - 02/04/2026 06 UTC, cioe' prima del 25/01/2026 00 UTC.
PERIODI_ADATTAMENTO: tuple[tuple[str, str], ...] = (
    ("2003-01-01", "2023-09-22"),
    ("2025-10-01", "2026-01-24"),
)
LIVELLI_QUANTILI: tuple[float, ...] = (*(passo / 100 for passo in range(1, 100)), 0.995, 0.999)
# Un livello entra solo se lascia sopra di se' almeno tanti giorni bagnati.
OLTRE_LIVELLO_MINIMO = 10
COLONNE_COPPIE = ("campo", "data", "swe_mm", "era5_mm", "quota_campo")
METODI_SWE = ("quantili", "rapporto")
# Le somme mobili in virgola mobile lasciano residui come -1e-16 al posto di 0.
TOLLERANZA_NEGATIVI_MM = 1e-6
DESCRIZIONE = (
    "SWE fresca su 24 h fino alle 06 UTC, mm. Fasce per quota del campo osservato: la fascia i "
    "va da confini_m[i-1] (incluso) a confini_m[i]. Rapporto e quantili sui giorni bagnati "
    "(osservato o ERA5 >= 1 mm). soglia_era5_mm: valore ERA5 superato (>=) con la stessa "
    "frequenza dell'osservato >= soglia_mm. null: senza limite o non stimabile."
)


@dataclass(frozen=True, slots=True)
class SogliaEquivalente:
    """Soglia ERA5 superata con la stessa frequenza di una soglia osservata, in una fascia."""

    soglia_mm: float
    # NaN senza eventi osservati.
    soglia_era5_mm: float
    eventi_osservati: int
    # Coppie con ERA5 >= soglia_mm: diviso per gli eventi osservati e' il bias di frequenza.
    eventi_era5: int
    # Date distinte con almeno un campo della fascia oltre la soglia osservata.
    giorni_evento: int


@dataclass(frozen=True, slots=True)
class FasciaNeve:
    """Stime di una fascia di quota del campo; None = fascia senza limite da quella parte."""

    quota_min_m: float | None
    quota_max_m: float | None
    campi: tuple[str, ...]
    coppie: int
    giorni_nevosi: int
    coppie_bagnate: int
    media_osservata_mm: float
    media_era5_mm: float
    rapporto: float
    livelli: tuple[float, ...]
    quantili_era5_mm: tuple[float, ...]
    quantili_osservati_mm: tuple[float, ...]
    soglie: tuple[SogliaEquivalente, ...]

    @property
    def nome(self) -> str:
        return nome_fascia(self.quota_min_m, self.quota_max_m)


@dataclass(frozen=True, slots=True)
class CorrezioneNeve:
    """Correzione per fascia; `confini_m` sono quelli usati, dopo aver unito le fasce scarse."""

    confini_m: tuple[float, ...]
    confini_richiesti_m: tuple[float, ...]
    periodi: tuple[tuple[str, str], ...]
    soglie_mm: tuple[float, ...]
    giorni_nevosi_minimi: int
    sha256_coppie: str
    fasce: tuple[FasciaNeve, ...]


def nome_fascia(quota_min_m: float | None, quota_max_m: float | None) -> str:
    if quota_min_m is None and quota_max_m is None:
        return "tutte"
    if quota_min_m is None:
        return f"<{quota_max_m:g}"
    if quota_max_m is None:
        return f">{quota_min_m:g}"
    return f"{quota_min_m:g}-{quota_max_m:g}"


def _controlla_confini(confini_m: Sequence[float]) -> tuple[float, ...]:
    confini = tuple(float(confine) for confine in confini_m)
    if not all(math.isfinite(confine) for confine in confini) or any(
        alto <= basso for basso, alto in itertools.pairwise(confini)
    ):
        raise ValueError(f"Confini delle fasce non finiti o non crescenti: {confini}")
    return confini


def _estremi(confini_m: Sequence[float]) -> list[tuple[float | None, float | None]]:
    bordi: list[float | None] = [None, *confini_m, None]
    return list(itertools.pairwise(bordi))


def indici_fascia(quota_m: np.ndarray | float, confini_m: Sequence[float]) -> np.ndarray:
    """Fascia di ogni quota: la fascia i va da `confini_m[i - 1]` (incluso) a `confini_m[i]`."""
    quote = np.asarray(quota_m, dtype=np.float64)
    if not np.isfinite(quote).all():
        raise ValueError("Quote non finite: la fascia non e' definita")
    return np.searchsorted(np.asarray(confini_m, dtype=np.float64), quote, side="right")


def nel_periodo(date: Any, periodi: Sequence[tuple[str, str]] = PERIODI_ADATTAMENTO) -> np.ndarray:
    """Quali date cadono in uno dei periodi `(inizio, fine)`, estremi inclusi."""
    giorni = pd.DatetimeIndex(pd.to_datetime(date)).normalize()
    dentro = np.zeros(len(giorni), dtype=bool)
    for inizio, fine in periodi:
        primo, ultimo = pd.Timestamp(inizio), pd.Timestamp(fine)
        if ultimo < primo:
            raise ValueError(f"Periodo rovesciato: {inizio} - {fine}")
        dentro |= np.asarray((giorni >= primo) & (giorni <= ultimo))
    return dentro


def coppie_di_adattamento(
    coppie: pd.DataFrame, periodi: Sequence[tuple[str, str]] = PERIODI_ADATTAMENTO
) -> pd.DataFrame:
    """Coppie campo-giorno ristrette ai periodi di adattamento e controllate.

    Si controlla solo cio' che resta dentro i periodi: fuori (per esempio gli slot ERA5 non
    ingeriti dell'agosto 2026) i valori possono mancare senza toccare la stima.
    """
    mancanti = [colonna for colonna in COLONNE_COPPIE if colonna not in coppie.columns]
    if mancanti:
        raise ValueError(f"Colonne mancanti nelle coppie: {mancanti}")
    tabella = coppie.loc[:, list(COLONNE_COPPIE)].copy()
    tabella["data"] = pd.to_datetime(tabella["data"]).dt.normalize()
    tabella = tabella[nel_periodo(tabella["data"], periodi)].reset_index(drop=True)
    tabella["campo"] = tabella["campo"].astype(str)
    for colonna in ("swe_mm", "era5_mm", "quota_campo"):
        valori = pd.to_numeric(tabella[colonna]).to_numpy(dtype=np.float64)
        if not np.isfinite(valori).all():
            raise ValueError(f"Valori non finiti in {colonna!r}")
        if colonna != "quota_campo":
            if (valori < -TOLLERANZA_NEGATIVI_MM).any():
                raise ValueError(f"SWE negativa in {colonna!r}")
            valori = np.clip(valori, 0.0, None)
        tabella[colonna] = valori
    if tabella.duplicated(["campo", "data"]).any():
        raise ValueError("Piu' coppie per lo stesso campo e giorno")
    return tabella


def riepilogo_fasce(
    coppie: pd.DataFrame,
    confini_m: Sequence[float] = CONFINI_FASCE_M,
    soglie_mm: Sequence[float] = SOGLIE_MM,
) -> pd.DataFrame:
    """Campi, coppie e giorni indipendenti con evento per fascia.

    Un giorno conta una volta sola anche se piu' campi della fascia superano la soglia: i campi
    vicini nello stesso giorno non sono repliche.
    """
    confini = _controlla_confini(confini_m)
    fasce = indici_fascia(coppie["quota_campo"].to_numpy(), confini)
    righe = []
    for indice, (minimo, massimo) in enumerate(_estremi(confini)):
        parte = coppie[fasce == indice]
        riga: dict[str, object] = {
            "fascia": nome_fascia(minimo, massimo),
            "campi": int(parte["campo"].nunique()),
            "coppie": len(parte),
        }
        for soglia in soglie_mm:
            eventi = parte["swe_mm"] >= soglia
            riga[f"giorni_{soglia:g}mm"] = int(parte.loc[eventi, "data"].nunique())
        righe.append(riga)
    return pd.DataFrame(righe)


def confini_uniti(
    coppie: pd.DataFrame,
    confini_m: Sequence[float] = CONFINI_FASCE_M,
    giorni_minimi: int = GIORNI_NEVOSI_MINIMI,
) -> tuple[float, ...]:
    """Confini dopo aver unito le fasce con meno di `giorni_minimi` giorni nevosi indipendenti.

    La fascia scarsa piu' bassa si unisce a quella sopra (l'ultima a quella sotto), finche' tutte
    bastano; se non basta nemmeno la fascia unica e' un errore.
    """
    confini = list(_controlla_confini(confini_m))
    colonna = f"giorni_{SOGLIA_BAGNATO_MM:g}mm"
    while True:
        giorni = riepilogo_fasce(coppie, confini, (SOGLIA_BAGNATO_MM,))[colonna].to_numpy()
        scarse = np.flatnonzero(giorni < giorni_minimi)
        if scarse.size == 0:
            return tuple(confini)
        if not confini:
            raise ValueError(
                f"{int(giorni[0])} giorni nevosi in tutto, ne servono almeno {giorni_minimi}"
            )
        del confini[min(int(scarse[0]), len(confini) - 1)]


def _soglia_equivalente(
    era5_mm: np.ndarray, osservati_mm: np.ndarray, date: np.ndarray, soglia: float
) -> SogliaEquivalente:
    eventi = osservati_mm >= soglia
    quanti = int(eventi.sum())
    decrescenti = np.sort(era5_mm)[::-1]
    if quanti == 0:
        equivalente = math.nan
    elif quanti >= decrescenti.size:
        equivalente = float(decrescenti[-1])
    else:
        # A meta' fra il quanti-esimo valore piu' grande e il successivo.
        equivalente = 0.5 * float(decrescenti[quanti - 1] + decrescenti[quanti])
    if not equivalente > 0.0:
        equivalente = math.nan
    return SogliaEquivalente(
        soglia_mm=float(soglia),
        soglia_era5_mm=equivalente,
        eventi_osservati=quanti,
        eventi_era5=int((era5_mm >= soglia).sum()),
        giorni_evento=int(np.unique(date[eventi]).size),
    )


def _stima_fascia(
    parte: pd.DataFrame,
    quota_min_m: float | None,
    quota_max_m: float | None,
    soglie_mm: Sequence[float],
) -> FasciaNeve:
    osservati = parte["swe_mm"].to_numpy(dtype=np.float64)
    era5 = parte["era5_mm"].to_numpy(dtype=np.float64)
    date = parte["data"].to_numpy()
    bagnati = (osservati >= SOGLIA_BAGNATO_MM) | (era5 >= SOGLIA_BAGNATO_MM)
    quanti = int(bagnati.sum())
    livelli = tuple(
        livello for livello in LIVELLI_QUANTILI
        if quanti * (1.0 - livello) >= OLTRE_LIVELLO_MINIMO
    )
    if not livelli or not (era5[bagnati] > 0.0).any():
        raise ValueError(
            f"Fascia {nome_fascia(quota_min_m, quota_max_m)}: {quanti} giorni bagnati, troppo "
            "pochi per stimare i quantili"
        )
    media_osservata = float(osservati[bagnati].mean())
    media_era5 = float(era5[bagnati].mean())
    return FasciaNeve(
        quota_min_m=quota_min_m,
        quota_max_m=quota_max_m,
        campi=tuple(sorted(parte["campo"].unique())),
        coppie=len(parte),
        giorni_nevosi=int(np.unique(date[osservati >= SOGLIA_BAGNATO_MM]).size),
        coppie_bagnate=quanti,
        media_osservata_mm=media_osservata,
        media_era5_mm=media_era5,
        rapporto=media_osservata / media_era5,
        livelli=livelli,
        quantili_era5_mm=tuple(np.quantile(era5[bagnati], livelli).tolist()),
        quantili_osservati_mm=tuple(np.quantile(osservati[bagnati], livelli).tolist()),
        soglie=tuple(_soglia_equivalente(era5, osservati, date, soglia) for soglia in soglie_mm),
    )


def stima_correzione(
    coppie: pd.DataFrame,
    *,
    confini_m: Sequence[float] = CONFINI_FASCE_M,
    periodi: Sequence[tuple[str, str]] = PERIODI_ADATTAMENTO,
    giorni_minimi: int = GIORNI_NEVOSI_MINIMI,
    soglie_mm: Sequence[float] = SOGLIE_MM,
    sha256_coppie: str = "",
) -> CorrezioneNeve:
    """Correzione per fascia di quota del campo dalle coppie (colonne `COLONNE_COPPIE`)."""
    tabella = coppie_di_adattamento(coppie, periodi)
    richiesti = _controlla_confini(confini_m)
    confini = confini_uniti(tabella, richiesti, giorni_minimi)
    fasce = indici_fascia(tabella["quota_campo"].to_numpy(), confini)
    correzione = CorrezioneNeve(
        confini_m=confini,
        confini_richiesti_m=richiesti,
        periodi=tuple((str(inizio), str(fine)) for inizio, fine in periodi),
        soglie_mm=tuple(float(soglia) for soglia in soglie_mm),
        giorni_nevosi_minimi=int(giorni_minimi),
        sha256_coppie=sha256_coppie,
        fasce=tuple(
            _stima_fascia(tabella[fasce == indice], minimo, massimo, soglie_mm)
            for indice, (minimo, massimo) in enumerate(_estremi(confini))
        ),
    )
    _controlla(correzione)
    return correzione


def _controlla(correzione: CorrezioneNeve) -> None:
    """Coerenza interna: fasce e confini, nodi dei quantili, soglie equivalenti crescenti."""
    confini = _controlla_confini(correzione.confini_m)
    soglie = correzione.soglie_mm
    if not soglie or soglie[0] <= 0.0 or any(b <= a for a, b in itertools.pairwise(soglie)):
        raise ValueError(f"Soglie non positive o non crescenti: {soglie}")
    estremi = _estremi(confini)
    if len(correzione.fasce) != len(estremi):
        raise ValueError(f"{len(correzione.fasce)} fasce per {len(confini)} confini")
    for fascia, estremo in zip(correzione.fasce, estremi, strict=True):
        if (fascia.quota_min_m, fascia.quota_max_m) != estremo:
            raise ValueError(f"Fascia {fascia.nome}: estremi diversi da quelli dei confini")
        if not (math.isfinite(fascia.rapporto) and fascia.rapporto > 0.0):
            raise ValueError(f"Fascia {fascia.nome}: rapporto non positivo")
        livelli = np.asarray(fascia.livelli, dtype=np.float64)
        era5 = np.asarray(fascia.quantili_era5_mm, dtype=np.float64)
        osservati = np.asarray(fascia.quantili_osservati_mm, dtype=np.float64)
        if not livelli.size or not era5.shape == osservati.shape == livelli.shape:
            raise ValueError(f"Fascia {fascia.nome}: livelli e quantili di lunghezze diverse")
        if not (((livelli > 0.0) & (livelli < 1.0)).all() and (np.diff(livelli) > 0.0).all()):
            raise ValueError(f"Fascia {fascia.nome}: livelli fuori da (0, 1) o non crescenti")
        for valori in (era5, osservati):
            if not (np.isfinite(valori).all() and (valori >= 0.0).all()
                    and (np.diff(valori) >= 0.0).all()):
                raise ValueError(f"Fascia {fascia.nome}: quantili negativi o decrescenti")
        if not (era5 > 0.0).any():
            raise ValueError(f"Fascia {fascia.nome}: nessun quantile ERA5 positivo")
        if tuple(voce.soglia_mm for voce in fascia.soglie) != soglie:
            raise ValueError(f"Fascia {fascia.nome}: soglie diverse da {soglie}")
        equivalenti = np.array([voce.soglia_era5_mm for voce in fascia.soglie])
        finite = equivalenti[np.isfinite(equivalenti)]
        if (finite <= 0.0).any() or (np.diff(finite) < 0.0).any():
            raise ValueError(f"Fascia {fascia.nome}: soglie ERA5 non positive o decrescenti")


def _per_json(valore: Any) -> Any:
    if isinstance(valore, float) and not math.isfinite(valore):
        return None
    if isinstance(valore, dict):
        return {chiave: _per_json(voce) for chiave, voce in valore.items()}
    if isinstance(valore, list | tuple):
        return [_per_json(voce) for voce in valore]
    return valore


def salva_correzione(correzione: CorrezioneNeve, percorso: Path) -> None:
    _controlla(correzione)
    dati: dict[str, Any] = {"versione": VERSIONE, "descrizione": DESCRIZIONE, **asdict(correzione)}
    for fascia, voce in zip(correzione.fasce, dati["fasce"], strict=True):
        voce["nome"] = fascia.nome
    testo = json.dumps(_per_json(dati), indent=2, ensure_ascii=False, allow_nan=False)
    percorso.parent.mkdir(parents=True, exist_ok=True)
    percorso.write_text(testo + "\n", encoding="utf-8")


def _float_o_nan(valore: Any) -> float:
    return math.nan if valore is None else float(valore)


def _float_o_none(valore: Any) -> float | None:
    return None if valore is None else float(valore)


def _fascia_da_dizionario(dati: Mapping[str, Any]) -> FasciaNeve:
    return FasciaNeve(
        quota_min_m=_float_o_none(dati["quota_min_m"]),
        quota_max_m=_float_o_none(dati["quota_max_m"]),
        campi=tuple(str(codice) for codice in dati["campi"]),
        coppie=int(dati["coppie"]),
        giorni_nevosi=int(dati["giorni_nevosi"]),
        coppie_bagnate=int(dati["coppie_bagnate"]),
        media_osservata_mm=float(dati["media_osservata_mm"]),
        media_era5_mm=float(dati["media_era5_mm"]),
        rapporto=_float_o_nan(dati["rapporto"]),
        livelli=tuple(float(valore) for valore in dati["livelli"]),
        quantili_era5_mm=tuple(float(valore) for valore in dati["quantili_era5_mm"]),
        quantili_osservati_mm=tuple(float(valore) for valore in dati["quantili_osservati_mm"]),
        soglie=tuple(
            SogliaEquivalente(
                soglia_mm=float(voce["soglia_mm"]),
                soglia_era5_mm=_float_o_nan(voce["soglia_era5_mm"]),
                eventi_osservati=int(voce["eventi_osservati"]),
                eventi_era5=int(voce["eventi_era5"]),
                giorni_evento=int(voce["giorni_evento"]),
            )
            for voce in dati["soglie"]
        ),
    )


def correzione_da_dizionario(dati: Mapping[str, Any]) -> CorrezioneNeve:
    """Correzione dal dizionario scritto da `salva_correzione`, controllata."""
    if dati.get("versione") != VERSIONE:
        raise ValueError(f"Versione della correzione {dati.get('versione')!r}, attesa {VERSIONE}")
    try:
        correzione = CorrezioneNeve(
            confini_m=tuple(float(confine) for confine in dati["confini_m"]),
            confini_richiesti_m=tuple(float(confine) for confine in dati["confini_richiesti_m"]),
            periodi=tuple((str(inizio), str(fine)) for inizio, fine in dati["periodi"]),
            soglie_mm=tuple(float(soglia) for soglia in dati["soglie_mm"]),
            giorni_nevosi_minimi=int(dati["giorni_nevosi_minimi"]),
            sha256_coppie=str(dati["sha256_coppie"]),
            fasce=tuple(_fascia_da_dizionario(voce) for voce in dati["fasce"]),
        )
    except (KeyError, TypeError, ValueError) as errore:
        raise ValueError(f"Correzione della neve malformata: {errore!r}") from errore
    _controlla(correzione)
    return correzione


def carica_correzione(percorso: Path) -> CorrezioneNeve:
    return correzione_da_dizionario(json.loads(Path(percorso).read_text(encoding="utf-8")))


def nodi_quantili(fascia: FasciaNeve) -> tuple[np.ndarray, np.ndarray]:
    """Nodi (ERA5, osservato) della mappatura: (0, 0) e un nodo per valore ERA5 positivo distinto.

    Livelli con lo stesso quantile ERA5 (valori ripetuti) danno un nodo solo, con la media dei
    quantili osservati: i nodi restano strettamente crescenti in ERA5 e non decrescenti in uscita.
    """
    era5 = np.asarray(fascia.quantili_era5_mm, dtype=np.float64)
    osservati = np.asarray(fascia.quantili_osservati_mm, dtype=np.float64)
    positivi = era5 > 0.0
    distinti, gruppo = np.unique(era5[positivi], return_inverse=True)
    medie = np.bincount(gruppo, weights=osservati[positivi]) / np.bincount(gruppo)
    return np.concatenate(([0.0], distinti)), np.concatenate(([0.0], medie))


def mappa_quantili(swe_mm: np.ndarray, fascia: FasciaNeve) -> np.ndarray:
    """Mappatura dei quantili della fascia: lineare fra i nodi; oltre l'ultimo, il rapporto
    osservato/ERA5 dell'ultimo nodo. NaN resta NaN."""
    valori = np.asarray(swe_mm, dtype=np.float64)
    era5, osservati = nodi_quantili(fascia)
    oltre = valori > era5[-1]
    return np.where(oltre, valori * (osservati[-1] / era5[-1]), np.interp(valori, era5, osservati))


def swe_corretta(
    swe: np.ndarray | float,
    quota_m: np.ndarray | float,
    correzione: CorrezioneNeve,
    *,
    metodo: str = "quantili",
) -> np.ndarray:
    """SWE fresca a 24 h (mm) riportata all'osservato con la fascia di `quota_m`.

    `metodo` "quantili" usa `mappa_quantili` (0 resta 0), "rapporto" moltiplica per il rapporto
    delle medie nei giorni bagnati. `swe` e `quota_m` si allargano l'una sull'altra; NaN resta NaN.
    """
    if metodo not in METODI_SWE:
        raise ValueError(f"Metodo {metodo!r} sconosciuto, ammessi {METODI_SWE}")
    valori, quote = np.broadcast_arrays(
        np.asarray(swe, dtype=np.float64), np.asarray(quota_m, dtype=np.float64)
    )
    if (valori < -TOLLERANZA_NEGATIVI_MM).any():
        raise ValueError("SWE negativa")
    valori = np.clip(valori, 0.0, None)
    fasce = indici_fascia(quote, correzione.confini_m)
    risultato = np.full(valori.shape, np.nan)
    for indice, fascia in enumerate(correzione.fasce):
        dentro = fasce == indice
        if metodo == "rapporto":
            risultato[dentro] = valori[dentro] * fascia.rapporto
        else:
            risultato[dentro] = mappa_quantili(valori[dentro], fascia)
    return risultato


def soglie_equivalenti(
    quota_m: np.ndarray | float, correzione: CorrezioneNeve
) -> dict[float, np.ndarray]:
    """Soglia ERA5 equivalente a ogni soglia osservata nella fascia di ogni quota (NaN se manca)."""
    fasce = indici_fascia(quota_m, correzione.confini_m)
    tabella = np.array(
        [[voce.soglia_era5_mm for voce in fascia.soglie] for fascia in correzione.fasce]
    )
    return {
        soglia: tabella[fasce, posizione]
        for posizione, soglia in enumerate(correzione.soglie_mm)
    }


def probabilita_corrette(
    probabilita_per_soglia: Mapping[float, np.ndarray],
    quota_m: np.ndarray | float,
    correzione: CorrezioneNeve,
) -> dict[float, np.ndarray]:
    """P(SWE osservata >= X) per le soglie X della correzione, dalle teste P(ERA5 >= t).

    Le teste danno la curva di superamento di ERA5 in pochi punti t; la si legge alla soglia ERA5
    equivalente a X nella fascia della quota, con P lineare in log t fra le due teste vicine.
    Fuori dall'intervallo delle teste (oggi [1, 20] mm) la curva prosegue con la pendenza in
    log t del segmento piu' vicino, e il risultato si limita a [0, 1]. Teste incrociate (p che
    cresce con t) si riordinano prima in modo decrescente, cosi' il risultato non cresce con X.
    NaN in una testa da' NaN, come una soglia equivalente non stimata.
    """
    per_soglia = sorted(
        ((float(soglia), valori) for soglia, valori in probabilita_per_soglia.items()),
        key=lambda voce: voce[0],
    )
    soglie = np.array([soglia for soglia, _ in per_soglia])
    if soglie.size < 2 or soglie[0] <= 0.0 or (np.diff(soglie) <= 0.0).any():
        raise ValueError(f"Servono almeno due soglie positive e distinte, ricevute {soglie}")
    teste = np.stack(np.broadcast_arrays(*(
        np.asarray(valori, dtype=np.float64) for _, valori in per_soglia
    )))
    finite = teste[np.isfinite(teste)]
    if ((finite < 0.0) | (finite > 1.0)).any():
        raise ValueError("Probabilita' delle teste fuori da [0, 1]")
    forma = np.broadcast_shapes(teste.shape[1:], np.shape(quota_m))
    teste = np.broadcast_to(teste, (soglie.size, *forma))
    quote = np.broadcast_to(np.asarray(quota_m, dtype=np.float64), forma)
    decrescenti = -np.sort(-teste, axis=0)
    mancanti = np.isnan(teste).any(axis=0)
    log_soglie = np.log(soglie)
    uscita = {}
    for soglia, equivalenti in soglie_equivalenti(quote, correzione).items():
        assente = ~np.isfinite(equivalenti)
        log_t = np.log(np.where(assente, 1.0, equivalenti))
        segmento = np.clip(
            np.searchsorted(log_soglie, log_t, side="right") - 1, 0, soglie.size - 2
        )
        sinistra = np.take_along_axis(decrescenti, segmento[None], axis=0)[0]
        destra = np.take_along_axis(decrescenti, segmento[None] + 1, axis=0)[0]
        peso = (log_t - log_soglie[segmento]) / (log_soglie[segmento + 1] - log_soglie[segmento])
        valori = np.clip(sinistra + peso * (destra - sinistra), 0.0, 1.0)
        uscita[soglia] = np.where(mancanti | assente, np.nan, valori)
    return uscita


__all__ = [
    "CONFINI_FASCE_M",
    "GIORNI_NEVOSI_MINIMI",
    "METODI_SWE",
    "PERIODI_ADATTAMENTO",
    "SOGLIA_BAGNATO_MM",
    "CorrezioneNeve",
    "FasciaNeve",
    "SogliaEquivalente",
    "carica_correzione",
    "confini_uniti",
    "coppie_di_adattamento",
    "correzione_da_dizionario",
    "indici_fascia",
    "mappa_quantili",
    "nel_periodo",
    "nodi_quantili",
    "nome_fascia",
    "probabilita_corrette",
    "riepilogo_fasce",
    "salva_correzione",
    "soglie_equivalenti",
    "stima_correzione",
    "swe_corretta",
]
