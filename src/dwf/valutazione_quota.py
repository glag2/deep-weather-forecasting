"""Metriche per fascia di quota e dominio di focus, con bootstrap a blocchi temporali.

Implementa l'aggregazione del contratto di prodotto (sezione 4): fasce della griglia
ERA5 < 700, 700-1200, 1200-1700, > 1700 m sulle sole celle di terra, dominio intero e
cerchio di focus delle Dolomiti, per scadenza. Variazioni e differenze appaiate hanno intervalli
al 95% nominale jackknife-t a blocchi di giorni (`intervallo_variazione_relativa`,
`intervallo_jackknife_t`). Le somme si accumulano per finestra, cosi' intervalli e bootstrap
lavorano su blocchi di finestre senza rieseguire la rete.

Uso:
    gruppi = gruppi_di_valutazione(quota_m, terra, latitudini, longitudini)
    somme = somme_per_gruppo(errori, validi, gruppi.maschere)   # una finestra
    tabella = metriche_aggregate(somme_tutte_le_finestre)
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from dwf.weighting import VIGO_LATITUDE, VIGO_LONGITUDE

FASCE_QUOTA_M: tuple[tuple[str, float, float], ...] = (
    ("<700", -np.inf, 700.0),
    ("700-1200", 700.0, 1200.0),
    ("1200-1700", 1200.0, 1700.0),
    (">1700", 1700.0, np.inf),
)
FASCIA_TUTTE = "tutte"
SOGLIA_TERRA = 0.5
# Con meno blocchi distinti non c'e' variabilita' fra blocchi: intervallo non stimabile.
BLOCCHI_MINIMI = 2

# Ogni metrica e' (somma, conteggio); il bias usa la somma con segno.
QUANTITA: tuple[str, ...] = (
    "t2m_abs", "t2m_err", "t2m_n",
    "sf_abs", "sf_err", "sf_n",
    "tp_brier", "tp_n",
    "tp_wet_abs_mm", "tp_wet_n",
    "tcc_abs_pp", "wind_abs", "campo_n",
)
INDICE = {nome: posizione for posizione, nome in enumerate(QUANTITA)}

METRICHE: dict[str, tuple[str, str]] = {
    "t2m_mae_c": ("t2m_abs", "t2m_n"),
    "t2m_bias_c": ("t2m_err", "t2m_n"),
    "sf_fraction_mae": ("sf_abs", "sf_n"),
    "sf_fraction_bias": ("sf_err", "sf_n"),
    "tp_brier": ("tp_brier", "tp_n"),
    "tp_amount_mae_mm": ("tp_wet_abs_mm", "tp_wet_n"),
    "tcc_mae_pp": ("tcc_abs_pp", "campo_n"),
    "wind_mae_m_s": ("wind_abs", "campo_n"),
}


@dataclass(frozen=True, slots=True)
class Gruppi:
    """Maschere booleane (gruppo, lat, lon) e i loro nomi `regione/fascia`."""

    nomi: tuple[str, ...]
    maschere: np.ndarray

    def numerosita(self) -> dict[str, int]:
        return {nome: int(m.sum()) for nome, m in zip(self.nomi, self.maschere, strict=True)}


def cerchio_di_focus(
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    *,
    center_lat: float = VIGO_LATITUDE,
    center_lon: float = VIGO_LONGITUDE,
    radius_deg: float = 1.5,
) -> np.ndarray:
    """Celle entro il raggio, con la stessa metrica di `weighting.focus_weight`."""
    scarto_lat = np.asarray(latitudes, dtype=np.float64)[:, None] - center_lat
    scarto_lon = (np.asarray(longitudes, dtype=np.float64)[None, :] - center_lon) * np.cos(
        np.deg2rad(center_lat)
    )
    return scarto_lat**2 + scarto_lon**2 <= radius_deg**2


def gruppi_di_valutazione(
    quota_m: np.ndarray,
    frazione_terra: np.ndarray,
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    *,
    center_lat: float = VIGO_LATITUDE,
    center_lon: float = VIGO_LONGITUDE,
    radius_deg: float = 1.5,
) -> Gruppi:
    """Dominio intero e focus, ciascuno su tutte le celle e per fascia sulla sola terra."""
    quota = np.asarray(quota_m, dtype=np.float64)
    terra = np.asarray(frazione_terra) >= SOGLIA_TERRA
    if quota.shape != terra.shape or quota.shape != (latitudes.size, longitudes.size):
        raise ValueError("Quota, terra e assi devono descrivere la stessa griglia")
    regioni = {
        "dominio": np.ones_like(terra),
        "dolomiti": cerchio_di_focus(
            latitudes, longitudes,
            center_lat=center_lat, center_lon=center_lon, radius_deg=radius_deg,
        ),
    }
    nomi: list[str] = []
    maschere: list[np.ndarray] = []
    for regione, area in regioni.items():
        nomi.append(f"{regione}/{FASCIA_TUTTE}")
        maschere.append(area)
        for fascia, minimo, massimo in FASCE_QUOTA_M:
            nomi.append(f"{regione}/{fascia}")
            maschere.append(area & terra & (quota >= minimo) & (quota < massimo))
    return Gruppi(nomi=tuple(nomi), maschere=np.stack(maschere))


def somme_per_gruppo(
    campi: dict[str, np.ndarray], maschere: np.ndarray
) -> np.ndarray:
    """Somma ogni campo (scadenza, lat, lon) su ogni gruppo: (scadenza, gruppo, quantita').

    `campi` deve contenere tutte le chiavi di `QUANTITA`; i conteggi sono campi di 0/1.
    """
    mancanti = [nome for nome in QUANTITA if nome not in campi]
    if mancanti:
        raise ValueError(f"Campi mancanti: {mancanti}")
    piatte = maschere.reshape(maschere.shape[0], -1).astype(np.float64).T
    righe = [
        np.asarray(campi[nome], dtype=np.float64).reshape(campi[nome].shape[0], -1) @ piatte
        for nome in QUANTITA
    ]
    return np.stack(righe, axis=-1)


def metriche_da_somme(somme: np.ndarray) -> dict[str, np.ndarray]:
    """Rapporti somma/conteggio sull'ultimo asse; NaN dove il conteggio e' nullo."""
    risultato: dict[str, np.ndarray] = {}
    for nome, (numeratore, denominatore) in METRICHE.items():
        n = somme[..., INDICE[denominatore]]
        risultato[nome] = np.divide(
            somme[..., INDICE[numeratore]], n, out=np.full(n.shape, np.nan), where=n > 0
        )
    return risultato


def blocchi_di_giorni(istanti: list[datetime], giorni_per_blocco: int = 5) -> np.ndarray:
    """Indice di blocco per finestra, contando i giorni dalla prima finestra."""
    if giorni_per_blocco <= 0:
        raise ValueError("I giorni per blocco devono essere positivi")
    primo = min(istanti)
    giorni = np.array([(istante - primo).days for istante in istanti])
    return giorni // giorni_per_blocco


def bootstrap_a_blocchi(
    somme_per_finestra: list[np.ndarray],
    blocchi: np.ndarray,
    *,
    ripetizioni: int = 1000,
    seme: int = 0,
) -> list[dict[str, np.ndarray]]:
    """Metriche ricampionate per modello, con gli stessi blocchi per tutti (confronto appaiato).

    Ogni elemento di `somme_per_finestra` ha forma (finestra, scadenza, gruppo, quantita').
    Restituisce, per modello, metrica -> array (ripetizione, scadenza, gruppo).
    """
    etichette, inverso = np.unique(blocchi, return_inverse=True)
    generatore = np.random.default_rng(seme)
    estratti = generatore.integers(0, etichette.size, size=(ripetizioni, etichette.size))
    pesi = np.stack([np.bincount(riga, minlength=etichette.size) for riga in estratti])
    risultati = []
    for somme in somme_per_finestra:
        per_blocco = np.zeros((etichette.size, *somme.shape[1:]))
        np.add.at(per_blocco, inverso, somme)
        ricampionate = np.einsum("rb,b...->r...", pesi.astype(np.float64), per_blocco)
        risultati.append(metriche_da_somme(ricampionate))
    return risultati


def intervallo_jackknife_t(
    statistica: Callable[..., np.ndarray],
    somme: Sequence[np.ndarray],
    blocchi: np.ndarray,
    *,
    livello: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    """IC jackknife-t a blocchi di una statistica di somme per finestra: stima +- t(B - 1) errori.

    `somme`: array (finestra, ...) che si sommano sulle finestre, appaiati sugli stessi `blocchi`.
    `statistica(*totali)` calcola la statistica elemento per elemento dai totali, anche con un asse
    di blocchi in testa: la stima usa tutte le finestre, le B repliche ne tolgono un blocco alla
    volta; errore standard del jackknife sqrt((B - 1) / B * somma dei quadrati degli scarti delle
    repliche dalla loro media), cioe' la deviazione standard dei pseudo-valori / sqrt(B); quantile
    t a B - 1 gradi. Rende (basso, alto) con la forma della statistica; NaN con meno di
    `BLOCCHI_MINIMI` blocchi distinti o dove la statistica, con tutti i blocchi o senza uno, non
    e' finita. Il 95% nominale vale solo con blocchi indipendenti e statistica quasi normale: la
    copertura per caso e' in `intervallo_variazione_relativa`.
    """
    etichette, inverso = np.unique(np.asarray(blocchi), return_inverse=True)
    per_blocco = []
    for valori in somme:
        totali = np.zeros((etichette.size, *np.shape(valori)[1:]))
        np.add.at(totali, inverso, np.asarray(valori, dtype=np.float64))
        per_blocco.append(totali)
    interi = [totali.sum(axis=0) for totali in per_blocco]
    numero = etichette.size
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        stima = np.asarray(statistica(*interi), dtype=np.float64)
    if numero < BLOCCHI_MINIMI:
        return np.full(stima.shape, np.nan), np.full(stima.shape, np.nan)
    # scipy solo qui: P (previsione_operativa.py) importa il modulo per cerchio_di_focus.
    from scipy.special import stdtrit

    quantile = float(stdtrit(numero - 1, 0.5 + livello / 2.0))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ridotti = [intero - totali for intero, totali in zip(interi, per_blocco, strict=True)]
        repliche = np.asarray(statistica(*ridotti), dtype=np.float64)
        scarti = repliche - repliche.mean(axis=0)
        errore = np.sqrt((numero - 1) / numero * (scarti**2).sum(axis=0))
        definita = np.isfinite(stima) & np.isfinite(repliche).all(axis=0)
        basso = np.where(definita, stima - quantile * errore, np.nan)
        alto = np.where(definita, stima + quantile * errore, np.nan)
    return basso, alto


def _log_rapporto(candidata: np.ndarray, riferimento: np.ndarray) -> np.ndarray:
    """log(metrica_c / metrica_r) da totali (..., [numeratore, denominatore]); NaN se non e' > 0."""
    rapporto = (candidata[..., 0] / candidata[..., 1]) / (riferimento[..., 0] / riferimento[..., 1])
    return np.log(np.where(rapporto > 0.0, rapporto, np.nan))


def intervallo_variazione_relativa(
    candidata: np.ndarray,
    riferimento: np.ndarray,
    blocchi: np.ndarray,
    *,
    livello: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    """IC jackknife-t a blocchi della variazione relativa appaiata metrica_c / metrica_r - 1.

    `candidata` e `riferimento` (finestra, ..., 2): numeratore e denominatore della metrica per
    finestra (per esempio somma degli |errori| e coppie), metrica = somma dei numeratori / somma
    dei denominatori. `intervallo_jackknife_t` sul logaritmo del rapporto delle metriche, riportato
    in variazione. Rende (basso, alto) di forma (...), NaN con meno di `BLOCCHI_MINIMI` blocchi
    distinti o dove il rapporto, con tutti i blocchi o senza uno, non e' finito e positivo.
    Copertura simulata del 95% nominale (rapporti avversari del 05/12/2026 in
    %TEMP%/dwf_bench/avversaria: fix_eval1/simula_intervalli.txt, round_2/valutazioni/rapporto.md
    r2-val-01/02): 93.2-96.2% solo con blocchi indipendenti e statistica quasi normale, a 10, 16
    e 30 blocchi (il percentile del bootstrap 89-93%); 90.0-92.3% per il Brier di eventi rari;
    92.2-93.2% per confronti piccoli con effetto grande come Vigo (+25%); con blocchi vicini
    correlati molto meno: 86.5% e 69.5% a 16 blocchi con correlazione +0.3 e +0.4 fra blocchi
    adiacenti (verita' di D41).
    """
    basso, alto = intervallo_jackknife_t(
        _log_rapporto, (candidata, riferimento), blocchi, livello=livello
    )
    # out=: i risultati 0-d restano ndarray (senza, expm1 rende scalari).
    return np.expm1(basso, out=basso), np.expm1(alto, out=alto)


def intervallo_percentile_storico(
    candidata: np.ndarray, riferimento: np.ndarray, livello: float = 0.95
) -> tuple[np.ndarray, np.ndarray]:
    """Percentili della variazione relativa candidata/riferimento - 1 lungo le ripetizioni del
    bootstrap a blocchi: l'intervallo dei giudizi fino al 05/12/2026, solo per rifarne i numeri.
    Con pochi blocchi e' troppo stretto (a 10 blocchi esclude lo zero nell'11% dei confronti senza
    differenza): per i giudizi `intervallo_variazione_relativa`."""
    relativa = candidata / riferimento - 1.0
    coda = (1.0 - livello) / 2.0
    return (
        np.nanquantile(relativa, coda, axis=0),
        np.nanquantile(relativa, 1.0 - coda, axis=0),
    )


# Nome di prima del 05/12/2026, ancora importato da valuta_periodo_r.py (R chiuso): stesso calcolo.
intervallo_differenza_relativa = intervallo_percentile_storico


__all__ = [
    "BLOCCHI_MINIMI",
    "FASCE_QUOTA_M",
    "FASCIA_TUTTE",
    "METRICHE",
    "QUANTITA",
    "Gruppi",
    "blocchi_di_giorni",
    "bootstrap_a_blocchi",
    "cerchio_di_focus",
    "gruppi_di_valutazione",
    "intervallo_differenza_relativa",
    "intervallo_jackknife_t",
    "intervallo_percentile_storico",
    "intervallo_variazione_relativa",
    "metriche_da_somme",
    "somme_per_gruppo",
]
