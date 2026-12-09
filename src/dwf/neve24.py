"""Metriche della neve fresca su 24 ore (contratto, sezione 4).

La SWE fresca su 24 ore e' la somma di quattro accumuli consecutivi a 6 ore. Per ogni soglia
(1, 10, 20 mm) si accumula una tabella di contingenza; da questa derivano tasso di successi,
falsi allarmi, bias di frequenza e SEDI (Ferro e Stephenson 2011), adatto agli eventi rari.

Uso:
    previsti_24h = somme_24h(previsti_6h_mm)
    tabella = Contingenza()
    tabella.aggiorna(previsti_24h, osservati_24h, soglia_mm=10.0, maschera=celle)
    print(tabella.metriche())
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SOGLIE_MM: tuple[float, ...] = (1.0, 10.0, 20.0)
SLOT_PER_GIORNO = 4


def somme_24h(serie_6h: np.ndarray) -> np.ndarray:
    """Somme non sovrapposte di 4 slot sul primo asse: (n_slot, ...) -> (n_slot // 4, ...).

    Gli slot in coda che non completano un giorno vengono scartati, mai sommati a meta'.
    """
    valori = np.asarray(serie_6h, dtype=np.float64)
    giorni = valori.shape[0] // SLOT_PER_GIORNO
    if giorni == 0:
        raise ValueError(f"Servono almeno {SLOT_PER_GIORNO} slot, ricevuti {valori.shape[0]}")
    tagliati = valori[: giorni * SLOT_PER_GIORNO]
    return tagliati.reshape(giorni, SLOT_PER_GIORNO, *valori.shape[1:]).sum(axis=1)


def sedi(tasso_successi: float, tasso_falsi_allarmi: float) -> float:
    """Symmetric Extremal Dependence Index; NaN se un tasso vale 0 o 1 (indefinito)."""
    h, f = tasso_successi, tasso_falsi_allarmi
    if not (0.0 < h < 1.0 and 0.0 < f < 1.0):
        return float("nan")
    numeratore = np.log(f) - np.log(h) - np.log1p(-f) + np.log1p(-h)
    denominatore = np.log(f) + np.log(h) + np.log1p(-f) + np.log1p(-h)
    return float(numeratore / denominatore)


@dataclass(slots=True)
class Contingenza:
    """Tabella 2x2 cumulabile per finestre, con i giorni distinti con evento osservato."""

    successi: int = 0
    falsi_allarmi: int = 0
    mancati: int = 0
    negativi_corretti: int = 0
    giorni_con_evento: set[object] = field(default_factory=set)

    def aggiorna(
        self,
        previsti_mm: np.ndarray,
        osservati_mm: np.ndarray,
        soglia_mm: float,
        maschera: np.ndarray | None = None,
        giorno: object | None = None,
    ) -> None:
        previsti = np.asarray(previsti_mm, dtype=np.float64)
        osservati = np.asarray(osservati_mm, dtype=np.float64)
        validi = np.isfinite(previsti) & np.isfinite(osservati)
        if maschera is not None:
            validi &= np.broadcast_to(np.asarray(maschera, dtype=bool), validi.shape)
        evento_previsto = (previsti >= soglia_mm) & validi
        evento_osservato = (osservati >= soglia_mm) & validi
        self.successi += int(np.count_nonzero(evento_previsto & evento_osservato))
        self.falsi_allarmi += int(np.count_nonzero(evento_previsto & ~evento_osservato))
        self.mancati += int(np.count_nonzero(~evento_previsto & evento_osservato))
        self.negativi_corretti += int(
            np.count_nonzero(validi & ~evento_previsto & ~evento_osservato)
        )
        if giorno is not None and evento_osservato.any():
            self.giorni_con_evento.add(giorno)

    def metriche(self) -> dict[str, float | int]:
        osservati = self.successi + self.mancati
        non_osservati = self.falsi_allarmi + self.negativi_corretti
        tasso_successi = self.successi / osservati if osservati else float("nan")
        tasso_falsi = self.falsi_allarmi / non_osservati if non_osservati else float("nan")
        bias = (self.successi + self.falsi_allarmi) / osservati if osservati else float("nan")
        return {
            "successi": self.successi,
            "falsi_allarmi": self.falsi_allarmi,
            "mancati": self.mancati,
            "negativi_corretti": self.negativi_corretti,
            "tasso_successi": tasso_successi,
            "tasso_falsi_allarmi": tasso_falsi,
            "bias_frequenza": bias,
            "sedi": sedi(tasso_successi, tasso_falsi),
            "giorni_con_evento": len(self.giorni_con_evento),
        }


def errore_giorni_nevosi(
    previsti_mm: np.ndarray,
    osservati_mm: np.ndarray,
    soglia_mm: float = SOGLIE_MM[0],
    maschera: np.ndarray | None = None,
) -> tuple[float, float, int]:
    """Somma |errore|, somma errore e conteggio dove neve osservata o prevista >= soglia."""
    previsti = np.asarray(previsti_mm, dtype=np.float64)
    osservati = np.asarray(osservati_mm, dtype=np.float64)
    selezione = np.isfinite(previsti) & np.isfinite(osservati)
    selezione &= (previsti >= soglia_mm) | (osservati >= soglia_mm)
    if maschera is not None:
        selezione &= np.broadcast_to(np.asarray(maschera, dtype=bool), selezione.shape)
    errore = previsti[selezione] - osservati[selezione]
    return float(np.abs(errore).sum()), float(errore.sum()), int(errore.size)


def conteggi_per_gruppo(
    previsti_mm: np.ndarray, osservati_mm: np.ndarray, maschere: np.ndarray
) -> np.ndarray:
    """Tabelle di contingenza (soglia, gruppo, [successi, falsi allarmi, mancati, negativi]).

    `previsti_mm` e `osservati_mm` hanno forma (giorni, lat, lon); `maschere` (gruppo, lat, lon).
    """
    eventi = np.stack([previsti_mm >= soglia for soglia in SOGLIE_MM])
    validi = np.isfinite(previsti_mm)
    return conteggi_da_eventi(eventi & validi, osservati_mm, maschere)


def conteggi_da_eventi(
    eventi_previsti: np.ndarray, osservati_mm: np.ndarray, maschere: np.ndarray
) -> np.ndarray:
    """Come `conteggi_per_gruppo`, con l'evento previsto gia' deciso per soglia.

    `eventi_previsti` ha forma (soglia, giorni, lat, lon): serve alle teste per soglia, che
    danno una probabilita' per soglia invece di una quantita' in mm.
    """
    piatte = maschere.reshape(maschere.shape[0], -1).astype(np.float64).T
    validi = np.isfinite(osservati_mm)
    tabelle = np.zeros((len(SOGLIE_MM), maschere.shape[0], 4))
    for posizione, soglia in enumerate(SOGLIE_MM):
        previsto = np.asarray(eventi_previsti[posizione], dtype=bool) & validi
        osservato = (osservati_mm >= soglia) & validi
        casi = (
            previsto & osservato,
            previsto & ~osservato,
            ~previsto & osservato,
            validi & ~previsto & ~osservato,
        )
        for colonna, caso in enumerate(casi):
            tabelle[posizione, :, colonna] = caso.reshape(caso.shape[0], -1).sum(axis=0) @ piatte
    return tabelle


def metriche_da_conteggi(tabella: np.ndarray) -> dict[str, float]:
    """Metriche di una tabella [successi, falsi allarmi, mancati, negativi corretti]."""
    contingenza = Contingenza(*(int(valore) for valore in tabella))
    metriche = contingenza.metriche()
    metriche.pop("giorni_con_evento")
    return metriche


__all__ = [
    "SOGLIE_MM",
    "Contingenza",
    "conteggi_da_eventi",
    "conteggi_per_gruppo",
    "errore_giorni_nevosi",
    "metriche_da_conteggi",
    "sedi",
    "somme_24h",
]
