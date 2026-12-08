"""Verifica H contro i campi neve di Meteotrentino sulla validazione, con e senza la correzione A10.

Esegue H sulle finestre di validazione del fold il cui ultimo ingresso e' alle 06 UTC: il giorno g
di scadenza sono allora le 24 h che finiscono alle 06 UTC del giorno T0 + g, quelle coperte dal
rilievo del mattino. Alla cella piu' vicina a ogni campo estrae le teste per soglia e la SWE
fresca attesa (probabilita' x quantita' x frazione, come `dwf.predict`) dei giorni 1-7 e le
confronta con la SWE osservata (`dwf.data.meteotrentino`): Brier e skill rispetto alla
climatologia del periodo di adattamento, affidabilita', POD/FAR/bias/SEDI dalla SWE attesa, MAE e
bias della SWE nei giorni nevosi; grezze e corrette con `scripts/stima_correzione_neve.py`, per
fascia di quota del campo e su tutti i campi. ERA5 sulle stesse coppie, il bersaglio che H impara,
entra come previsione si'/no (0/1), non come riferimento alto: il Brier di un si'/no e' la sua
frazione di errori e la stessa informazione resa probabilita' non lo alza mai (val-02, 05/12).
Intervalli al 95% nominale a blocchi di 5 giorni di inizio finestra: bootstrap per le metriche di
una variante, jackknife-t (`dwf.valutazione_quota.intervallo_jackknife_t`) per le differenze
appaiate (corretta meno grezza, fra modelli). Sui giorni di scadenza insieme coprono meno del
95%: ogni giorno verificato entra in tante finestre consecutive quanti sono i giorni di scadenza
e i blocchi vicini ne condividono (r3-val-02, 06/12/2026, simulazioni alle dimensioni della
validazione del fold 94, giorni insieme: corretta meno grezza circa 84-92% con blocchi di 5 giorni
e 91-94% con 10, fra modelli 88-93% con 5 se gli errori dipendono dal giorno verificato; per
giorno circa 92-95%);
con meno di 15 giorni indipendenti con evento una soglia e' descrittiva. Modelli, finestre e
ingressi IFS come `scripts/valuta_per_quota.py`; le estrazioni si salvano accanto al checkpoint e
si riusano finche' non cambiano pesi, config, campi e finestre.

Uso:
    python -u scripts/verifica_neve_campi.py --config configs/h_6h_finale.yaml \
        --config configs/h_6h_prova_base40.yaml --fold 94 [--ingressi-ifs]
"""

from __future__ import annotations

import argparse
import itertools
import sys
import time
import warnings
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import torch

from dwf.config import Config
from dwf.data.dataset import (
    KEY_SLOT,
    WeatherWindowDataset,
    build_reader,
    chiama_rete,
    sample_starts,
    split_baselines,
)
from dwf.data.features import NormStats
from dwf.data.ingressi_ifs import ingressi_ifs_del_modello
from dwf.data.meteotrentino import CampoNeve, leggi_campi, leggi_rilievi
from dwf.models.heads import OutputLayout
from dwf.models.window_gist.innesto import uscita_grossa
from dwf.neve24 import SOGLIE_MM, conteggi_per_gruppo, sedi, somme_24h
from dwf.neve_osservata import (
    METODI_SWE,
    CorrezioneNeve,
    carica_correzione,
    indici_fascia,
    nel_periodo,
    probabilita_corrette,
    soglie_equivalenti,
    swe_corretta,
)
from dwf.registro import registra_esecuzione
from dwf.train import fold_dir, load_checkpoint
from dwf.valutazione_quota import blocchi_di_giorni, intervallo_jackknife_t

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE))

from scripts.valuta_per_quota import (  # noqa: E402
    BLOCCHI_MINIMI,
    LIMITI_AFFIDABILITA,
    _probabilita_teste,
    _rapporto,
    chiave_cache,
    metriche_brier,
    ricampiona_a_blocchi,
    somme_brier_soglie,
)

CARTELLA = RADICE / "datasets" / "stazioni" / "meteotrentino"
ORA_RILIEVO_UTC = 6
GIORNI_EVENTO_MINIMI = 15
# Con meno rilievi nel mese la climatologia di un campo e' quella della sua fascia.
LETTURE_MINIME_CLIMA = 100
# Oltre questa distanza dal centro della cella piu' vicina il campo e' fuori dalla griglia.
SCARTO_MASSIMO_GRADI = 0.25
CLIMA = "clima"
TUTTI = "tutti"
# Nelle intestazioni delle tabelle con gli intervalli dei giorni insieme (r3-val-02, docstring).
NOTA_GIORNI_INSIEME = (
    "IC dei giorni insieme sotto il 95% reale: ogni giorno verificato sta in piu' finestre"
)


class Estratti(NamedTuple):
    """Uscite di un modello alle celle dei campi, nell'ordine di `starts`."""

    nome: str
    starts: list[int]
    # Istante dell'ultimo ingresso di ogni finestra, alle 06 UTC.
    t0: list[datetime]
    # (finestra, soglia, giorno, campo); None senza teste per soglia.
    teste: np.ndarray | None
    # SWE fresca a 24 h in mm (finestra, giorno, campo): attesa di H e bersaglio ERA5.
    swe_h: np.ndarray
    swe_era5: np.ndarray


class Valutazione(NamedTuple):
    """Metriche di un modello; l'indice 0 dell'asse dei giorni e' 1-7 insieme."""

    nome: str
    varianti_p: tuple[str, ...]
    varianti_s: tuple[str, ...]
    # Da `metriche_neve`: puntuali e con l'asse delle ripetizioni del bootstrap in testa.
    puntuali: dict[str, np.ndarray]
    ricampionate: dict[str, np.ndarray]
    # `metriche_brier` delle somme puntuali: eventi, frequenza, classi di affidabilita'.
    brier: dict[str, np.ndarray]
    # (1 + giorno, gruppo) coppie con rilievo; (soglia, 1 + giorno, gruppo) date con evento.
    coppie: np.ndarray
    giorni_evento: np.ndarray
    # Somme per finestra di `somme_della_finestra` (Brier, contingenze, errori) e blocchi delle
    # finestre: da qui il jackknife-t delle differenze appaiate.
    somme_per_finestra: tuple[np.ndarray, np.ndarray, np.ndarray]
    blocchi: np.ndarray


def inizi_alle_06(
    inizi: Sequence[int], valid_time: Callable[[int], datetime], ingressi: int
) -> list[int]:
    """Inizi con l'ultimo ingresso alle 06 UTC, l'ora a cui finiscono le 24 h del rilievo."""
    return [
        inizio for inizio in inizi if valid_time(inizio + ingressi - 1).hour == ORA_RILIEVO_UTC
    ]


def date_dei_giorni(t0: Sequence[datetime], giorni: int) -> np.ndarray:
    """Data del rilievo di ogni giorno di scadenza, (finestra, giorno) in datetime64[D].

    Il giorno g (da 1) sono le 24 h fino a T0 + 24g h: con T0 alle 06 UTC finiscono alle 06 UTC
    del giorno T0 + g, quello del rilievo che le copre.
    """
    fuori_ora = [
        istante for istante in t0 if (istante.hour, istante.minute) != (ORA_RILIEVO_UTC, 0)
    ]
    if fuori_ora:
        raise ValueError(f"Ultimo ingresso non alle {ORA_RILIEVO_UTC:02d} UTC: {fuori_ora[0]}")
    base = np.array([np.datetime64(istante.date(), "D") for istante in t0], dtype="datetime64[D]")
    return base[:, None] + np.arange(1, giorni + 1)


def celle_piu_vicine(
    campi: Sequence[CampoNeve], latitudini: np.ndarray, longitudini: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Riga e colonna della cella piu' vicina a ogni campo, come `confronta_neve_meteotrentino`."""
    latitudini = np.asarray(latitudini, dtype=np.float64)
    longitudini = np.asarray(longitudini, dtype=np.float64)
    lat = np.array([campo.lat for campo in campi], dtype=np.float64)
    lon = np.array([campo.lon for campo in campi], dtype=np.float64)
    righe = np.abs(latitudini[None, :] - lat[:, None]).argmin(axis=1)
    colonne = np.abs(longitudini[None, :] - lon[:, None]).argmin(axis=1)
    scarti = np.maximum(np.abs(latitudini[righe] - lat), np.abs(longitudini[colonne] - lon))
    fuori = [campo.codice for campo, scarto in zip(campi, scarti, strict=True)
             if scarto > SCARTO_MASSIMO_GRADI]
    if fuori:
        raise ValueError(f"Campi fuori dalla griglia: {fuori}")
    return righe, colonne


def osservati_allineati(
    rilievi: pd.DataFrame, date: np.ndarray, codici: Sequence[str]
) -> np.ndarray:
    """SWE osservata (finestra, giorno, campo) alle date dei giorni di scadenza; NaN se manca."""
    tabella = rilievi.pivot(index="data", columns="campo", values="swe_mm")
    tabella = tabella.reindex(columns=list(codici))
    giorni_tabella = tabella.index.to_numpy().astype("datetime64[D]").astype(np.int64)
    richiesti = np.asarray(date).astype("datetime64[D]").astype(np.int64).ravel()
    posizioni = pd.Index(giorni_tabella).get_indexer(richiesti)
    # La riga in fondo e' di NaN: get_indexer da' -1 alle date senza rilievi.
    valori = np.vstack([tabella.to_numpy(dtype=np.float64), np.full((1, len(codici)), np.nan)])
    return valori[posizioni].reshape(*np.shape(date), len(codici))


def climatologia(
    rilievi: pd.DataFrame,
    codici: Sequence[str],
    fasce_campi: np.ndarray,
    periodi: Sequence[tuple[str, str]],
) -> np.ndarray:
    """Frequenza di ogni soglia nel periodo di adattamento per mese e campo: (12, soglia, campo).

    Un campo con meno di `LETTURE_MINIME_CLIMA` rilievi nel mese prende la frequenza della sua
    fascia nello stesso mese; NaN se nemmeno la fascia ha rilievi.
    """
    posizione = {codice: indice for indice, codice in enumerate(codici)}
    fasce_campi = np.asarray(fasce_campi)
    dentro = rilievi[rilievi["campo"].isin(list(posizione)) & nel_periodo(rilievi["data"], periodi)]
    mesi = pd.DatetimeIndex(dentro["data"]).month.to_numpy() - 1
    colonne = dentro["campo"].map(posizione).to_numpy(dtype=np.int64)
    fasce = fasce_campi[colonne]
    swe = dentro["swe_mm"].to_numpy(dtype=np.float64)
    quante_fasce = int(fasce_campi.max()) + 1 if fasce_campi.size else 0
    letture_campo = np.zeros((12, len(codici)))
    letture_fascia = np.zeros((12, quante_fasce))
    np.add.at(letture_campo, (mesi, colonne), 1.0)
    np.add.at(letture_fascia, (mesi, fasce), 1.0)
    eventi_campo = np.zeros((12, len(SOGLIE_MM), len(codici)))
    eventi_fascia = np.zeros((12, len(SOGLIE_MM), quante_fasce))
    for indice, soglia in enumerate(SOGLIE_MM):
        oltre = (swe >= soglia).astype(np.float64)
        np.add.at(eventi_campo[:, indice], (mesi, colonne), oltre)
        np.add.at(eventi_fascia[:, indice], (mesi, fasce), oltre)
    del_campo = _rapporto(
        eventi_campo, np.broadcast_to(letture_campo[:, None], eventi_campo.shape)
    )
    della_fascia = _rapporto(
        eventi_fascia, np.broadcast_to(letture_fascia[:, None], eventi_fascia.shape)
    )[:, :, fasce_campi]
    return np.where(letture_campo[:, None] >= LETTURE_MINIME_CLIMA, del_campo, della_fascia)


def clima_alle_date(tabella: np.ndarray, date: np.ndarray) -> np.ndarray:
    """Climatologia (finestra, soglia, giorno, campo) del mese di ogni data di rilievo."""
    mesi = np.asarray(date).astype("datetime64[M]").astype(np.int64) % 12
    return np.moveaxis(tabella[mesi], 2, 1)


def uscite_ai_campi(
    previsione: torch.Tensor,
    campione: dict[str, torch.Tensor],
    layout: OutputLayout,
    stats: NormStats,
    righe: np.ndarray,
    colonne: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray]:
    """Teste (soglia, giorno, campo), SWE attesa di H e SWE ERA5 (giorno, campo) alle celle.

    Decodifiche di `valuta_per_quota.neve_della_finestra`: attesa = probabilita' x quantita'
    condizionata x frazione; ERA5 = `tp` x frazione di neve del bersaglio. Le teste valgono
    alla scadenza che chiude ogni giorno.
    """

    def alle_celle(campo: np.ndarray) -> np.ndarray:
        return campo[:, righe, colonne]

    probabilita = alle_celle(
        torch.sigmoid(layout.select(previsione, "tp", "occurrence_logit"))[0].numpy()
    )
    quantita = np.maximum(
        stats.denormalize("tp", alle_celle(layout.select(previsione, "tp", "amount")[0].numpy())),
        0.0,
    )
    frazione = alle_celle(
        torch.sigmoid(layout.select(previsione, "sf", "fraction_logit"))[0].numpy()
    )
    swe_h = somme_24h(1000.0 * quantita * frazione * probabilita)
    quantita_vera = np.maximum(
        stats.denormalize("tp", alle_celle(campione["target_tp_amount"].numpy())), 0.0
    )
    swe_era5 = somme_24h(
        1000.0 * quantita_vera * alle_celle(campione["target_sf_fraction"].numpy())
    )
    teste = _probabilita_teste(previsione, layout, swe_h.shape[0])
    return (None if teste is None else teste[:, :, righe, colonne]), swe_h, swe_era5


@torch.no_grad()
def estrai_ai_campi(
    percorso: Path,
    fold: int,
    campi: Sequence[CampoNeve],
    ingressi_ifs: bool,
    max_windows: int | None,
    ricalcola: bool,
) -> Estratti:
    """Esegue H sulle finestre di validazione con ultimo ingresso alle 06 UTC.

    Caricamento, lettore, finestre e ingressi IFS come `valuta_per_quota.valuta_config`.
    """
    config = Config.load(percorso, project_root=RADICE)
    nome = config.paths.models_subdir
    soglie_teste = next(
        (tuple(float(soglia) for soglia in bersaglio.soglie_24h_mm)
         for bersaglio in config.targets if bersaglio.name == "sf" and bersaglio.soglie_24h_mm),
        SOGLIE_MM,
    )
    # Le teste si leggono nell'ordine di SOGLIE_MM (`_probabilita_teste`).
    if soglie_teste != SOGLIE_MM:
        raise SystemExit(f"{nome}: teste per soglia a {soglie_teste} mm, attese {SOGLIE_MM}")
    network, stats, input_layout, output_layout = load_checkpoint(config, fold)
    reader = build_reader(config, input_layout)
    starts = sample_starts(config, fold, "val")
    correzione_mensile = None
    if ingressi_ifs:
        escluse = set(config.features.exclude_input_variables)
        reader, correzione_mensile = ingressi_ifs_del_modello(
            config,
            reader,
            [nome_var for nome_var in input_layout.dynamic_variables if nome_var not in escluse],
            correzione=config.ifs_correction_path,
        )
        starts = reader.inizi_coperti(starts)
        nome = f"{nome}[ifs]"
    ingressi = config.windows.input_slots
    starts = inizi_alle_06(starts, reader.valid_time, ingressi)[:max_windows]
    if not starts:
        raise SystemExit(f"{nome}: nessuna finestra di validazione con ultimo ingresso alle 06 UTC")
    t0 = [reader.valid_time(inizio + ingressi - 1) for inizio in starts]
    righe, colonne = celle_piu_vicine(campi, reader.latitudes, reader.longitudes)
    codici = [campo.codice for campo in campi]

    archivio = fold_dir(config, fold) / (
        f"verifica_neve_campi_val{'_ifs' if ingressi_ifs else ''}.npz"
    )
    impronta = chiave_cache(config, fold, ingressi_ifs)
    if archivio.exists() and not ricalcola:
        with np.load(archivio, allow_pickle=False) as salvato:
            if (
                str(salvato["impronta"]) == impronta
                and salvato["starts"].tolist() == starts
                and salvato["codici"].tolist() == codici
                and np.array_equal(salvato["celle"], np.stack([righe, colonne]))
            ):
                print(f"{nome}: estrazioni riusate da {archivio}")
                teste = salvato["teste"] if "teste" in salvato.files else None
                return Estratti(nome, starts, t0, teste, salvato["swe_h"], salvato["swe_era5"])

    dataset = WeatherWindowDataset(
        config,
        input_layout,
        stats,
        starts,
        reader,
        crop_size=None,
        crops_per_window=1,
        seed=config.training.seed,
        deterministic_crops=True,
        correzione_ifs=correzione_mensile,
        ingressi_ifs=ingressi_ifs,
    )
    network.eval()
    uscite = []
    inizio_tempo = time.perf_counter()
    for posizione in range(len(starts)):
        campione = dataset[posizione]
        assert int(campione[KEY_SLOT]) == starts[posizione]
        _, riferimenti = split_baselines(campione)
        previsione = output_layout.apply_anchor(
            uscita_grossa(chiama_rete(network, campione, aggiungi_lotto=True)),
            {chiave: valore.unsqueeze(0) for chiave, valore in riferimenti.items()},
        )
        uscite.append(uscite_ai_campi(previsione, campione, output_layout, stats, righe, colonne))
        if posizione == 0 or (posizione + 1) % 10 == 0:
            trascorso = time.perf_counter() - inizio_tempo
            print(
                f"  {nome}: {posizione + 1}/{len(starts)} finestre, {trascorso:.0f} s", flush=True
            )
    teste, swe_h, swe_era5 = zip(*uscite, strict=True)
    estratti = Estratti(
        nome, starts, t0, None if teste[0] is None else np.stack(teste), np.stack(swe_h),
        np.stack(swe_era5),
    )
    np.savez_compressed(
        archivio,
        impronta=np.array(impronta),
        starts=np.array(starts),
        codici=np.array(codici),
        celle=np.stack([righe, colonne]),
        swe_h=estratti.swe_h,
        swe_era5=estratti.swe_era5,
        **({} if estratti.teste is None else {"teste": estratti.teste}),
    )
    print(f"{nome}: estrazioni salvate in {archivio}")
    return estratti


def varianti(
    estratti: Estratti, quote: np.ndarray, correzione: CorrezioneNeve, clima: np.ndarray
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Previsioni da verificare: P(oss >= soglia) (finestra, soglia, giorno, campo) e SWE in mm
    (finestra, giorno, campo), grezze e corrette.

    ERA5 come previsione e' deterministica (0/1); corretta, confronta ERA5 con la soglia
    equivalente della fascia. La climatologia entra come variante: e' il riferimento del BSS.
    """
    era5 = estratti.swe_era5
    probabilita: dict[str, np.ndarray] = {}
    if estratti.teste is not None:
        probabilita["H"] = estratti.teste
        corrette = probabilita_corrette(
            dict(zip(SOGLIE_MM, np.moveaxis(estratti.teste, 1, 0), strict=True)), quote, correzione
        )
        probabilita["H corretta"] = np.stack([corrette[soglia] for soglia in SOGLIE_MM], axis=1)
    equivalenti = soglie_equivalenti(quote, correzione)
    probabilita["ERA5"] = np.stack([era5 >= soglia for soglia in SOGLIE_MM], axis=1).astype(float)
    probabilita["ERA5 corretta"] = np.stack(
        [
            np.where(np.isnan(equivalenti[soglia]), np.nan, era5 >= equivalenti[soglia])
            for soglia in SOGLIE_MM
        ],
        axis=1,
    )
    probabilita[CLIMA] = clima
    swe: dict[str, np.ndarray] = {}
    for nome, valori in (("H", estratti.swe_h), ("ERA5", era5)):
        swe[nome] = valori
        for metodo in METODI_SWE:
            swe[f"{nome} {metodo}"] = swe_corretta(valori, quote, correzione, metodo=metodo)
    return probabilita, swe


def giorni_nevosi_comuni(
    previsioni: Sequence[np.ndarray], osservati: np.ndarray, soglia_mm: float = SOGLIE_MM[0]
) -> np.ndarray:
    """Coppie dei giorni nevosi, le stesse per tutte le `previsioni` confrontate: osservata e ogni
    previsione finite, osservata o almeno una previsione >= `soglia_mm`. Con una selezione per
    previsione (osservata o quella previsione) ogni MAE sarebbe su casi diversi."""
    previste = np.stack([np.asarray(valori, dtype=np.float64) for valori in previsioni])
    osservati = np.asarray(osservati, dtype=np.float64)
    finite = np.isfinite(osservati) & np.isfinite(previste).all(axis=0)
    return finite & ((osservati >= soglia_mm) | (previste >= soglia_mm).any(axis=0))


def errori_nei_giorni_nevosi(
    previsti: np.ndarray, osservati: np.ndarray, nevosi: np.ndarray, maschere: np.ndarray
) -> np.ndarray:
    """[somma |e|, somma e, n] (..., gruppo, 3) sulle coppie `nevosi`; il campo e' l'ultimo
    asse, `maschere` (gruppo, campo)."""
    errore = np.where(nevosi, np.asarray(previsti, dtype=np.float64) - osservati, 0.0)
    piatte = maschere.astype(np.float64).T
    return np.stack(
        [np.abs(errore) @ piatte, errore @ piatte, nevosi.astype(np.float64) @ piatte], axis=-1
    )


def somme_della_finestra(
    probabilita: dict[str, np.ndarray],
    swe: dict[str, np.ndarray],
    osservati: np.ndarray,
    maschere: np.ndarray,
    nevosi: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Somme di una finestra per variante, cumulabili e ricampionabili.

    Brier e affidabilita' (variante, soglia, giorno, gruppo, quantita' di `somme_brier_soglie`),
    contingenze della SWE (variante, soglia, giorno, gruppo, 4) ed errori sulle coppie `nevosi`
    (giorno, campo) di `giorni_nevosi_comuni`, le stesse per ogni variante (variante, giorno,
    gruppo, [somma |e|, somma e, n]); None = quelle delle varianti di `swe`. `probabilita`
    (soglia, giorno, campo) e `swe` (giorno, campo) per variante, `osservati` (giorno, campo),
    `maschere` (gruppo, campo); le coppie senza rilievo restano fuori.
    """
    giorni = range(osservati.shape[0])
    if nevosi is None:
        nevosi = giorni_nevosi_comuni(list(swe.values()), osservati)
    brier = np.stack([
        somme_brier_soglie(valori, osservati, maschere) for valori in probabilita.values()
    ])
    contingenze = np.stack([
        np.stack(
            [conteggi_per_gruppo(valori[[g]], osservati[[g]], maschere) for g in giorni], axis=1
        )
        for valori in swe.values()
    ])
    errori = np.stack(
        [errori_nei_giorni_nevosi(valori, osservati, nevosi, maschere) for valori in swe.values()]
    )
    return brier, contingenze, errori


def giorni_con_evento(date: np.ndarray, osservati: np.ndarray, maschere: np.ndarray) -> np.ndarray:
    """Date distinte con almeno un campo del gruppo oltre soglia: (soglia, 1 + giorno, gruppo).

    L'indice 0 conta i giorni 1-7 insieme; la stessa data in finestre diverse conta una volta.
    """
    risultato = np.zeros((len(SOGLIE_MM), 1 + date.shape[1], maschere.shape[0]), dtype=np.int64)
    for posizione, soglia in enumerate(SOGLIE_MM):
        eventi = ((osservati >= soglia)[:, :, None, :] & maschere[None, None]).any(axis=-1)
        for gruppo in range(maschere.shape[0]):
            risultato[posizione, 0, gruppo] = np.unique(date[eventi[..., gruppo]]).size
            for giorno in range(date.shape[1]):
                scelte = date[eventi[:, giorno, gruppo], giorno]
                risultato[posizione, 1 + giorno, gruppo] = np.unique(scelte).size
    return risultato


def con_totale(somme: np.ndarray, asse: int = -3) -> np.ndarray:
    """Antepone lungo l'asse dei giorni la somma su tutti i giorni (indice 0 = giorni 1-7)."""
    return np.concatenate([somme.sum(axis=asse, keepdims=True), somme], axis=asse)


def _brier_e_bss(brier: np.ndarray, indice_clima: int) -> tuple[np.ndarray, np.ndarray]:
    """Brier e BSS rispetto alla variante `indice_clima` (asse -4) da somme di `somme_brier_soglie`
    col totale dei giorni, anche con assi di ripetizioni o di blocchi in testa."""
    punteggio = _rapporto(brier[..., 0], brier[..., 1])
    clima = np.broadcast_to(np.take(punteggio, [indice_clima], axis=-4), punteggio.shape)
    return punteggio, 1.0 - _rapporto(punteggio, clima)


def metriche_neve(
    brier: np.ndarray, contingenze: np.ndarray, errori: np.ndarray, indice_clima: int
) -> dict[str, np.ndarray]:
    """Metriche da somme gia' cumulate sulle finestre, anche con un asse di ripetizioni in testa.

    Brier e BSS (..., variante, soglia, 1 + giorno, gruppo), BSS rispetto alla variante
    `indice_clima`; POD, FAR (quota di falsi allarmi fra gli eventi previsti), bias e SEDI con la
    stessa forma; MAE, bias e numero di coppie della SWE (..., variante, 1 + giorno, gruppo).
    """
    brier, contingenze, errori = (con_totale(somme) for somme in (brier, contingenze, errori))
    punteggio, bss = _brier_e_bss(brier, indice_clima)
    successi, falsi, mancati, negativi = np.moveaxis(contingenze, -1, 0)
    pod = _rapporto(successi, successi + mancati)
    return {
        "brier": punteggio,
        "bss": bss,
        "pod": pod,
        "far": _rapporto(falsi, successi + falsi),
        "bias": _rapporto(successi + falsi, successi + mancati),
        "sedi": np.vectorize(sedi, otypes=[np.float64])(pod, _rapporto(falsi, falsi + negativi)),
        "mae": _rapporto(errori[..., 0], errori[..., 2]),
        "bias_swe": _rapporto(errori[..., 1], errori[..., 2]),
        "n_swe": errori[..., 2],
    }


def intervallo(ricampionate: np.ndarray, livello: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    """Percentili del bootstrap lungo il primo asse; NaN dove ogni ripetizione e' NaN."""
    coda = (1.0 - livello) / 2.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return (
            np.nanquantile(ricampionate, coda, axis=0),
            np.nanquantile(ricampionate, 1.0 - coda, axis=0),
        )


def valuta(
    estratti: Estratti,
    osservati: np.ndarray,
    date: np.ndarray,
    quote: np.ndarray,
    maschere: np.ndarray,
    correzione: CorrezioneNeve,
    clima: np.ndarray,
    *,
    giorni_per_blocco: int,
    ripetizioni: int,
    seme: int,
    nevosi: np.ndarray | None = None,
) -> Valutazione:
    """Metriche puntuali, bootstrap a blocchi di giorni di inizio finestra (stesse estrazioni per
    ogni modello con lo stesso seme) e somme per finestra con i blocchi, per il jackknife-t delle
    differenze appaiate. `nevosi` (finestra, giorno, campo) sono i giorni nevosi comuni ai modelli
    confrontati (`giorni_nevosi_comuni`); None = quelli delle varianti di questo modello."""
    probabilita, swe = varianti(estratti, quote, correzione, clima)
    per_finestra = [
        somme_della_finestra(
            {nome: valori[finestra] for nome, valori in probabilita.items()},
            {nome: valori[finestra] for nome, valori in swe.items()},
            osservati[finestra],
            maschere,
            None if nevosi is None else nevosi[finestra],
        )
        for finestra in range(len(estratti.starts))
    ]
    brier, contingenze, errori = (np.stack(parte) for parte in zip(*per_finestra, strict=True))
    indice_clima = list(probabilita).index(CLIMA)
    blocchi = blocchi_di_giorni(estratti.t0, giorni_per_blocco)
    ricampionate = ricampiona_a_blocchi(
        [brier, contingenze, errori], blocchi, ripetizioni=ripetizioni, seme=seme
    )
    somme_brier = con_totale(brier.sum(axis=0))
    return Valutazione(
        nome=estratti.nome,
        varianti_p=tuple(probabilita),
        varianti_s=tuple(swe),
        puntuali=metriche_neve(
            brier.sum(axis=0), contingenze.sum(axis=0), errori.sum(axis=0), indice_clima
        ),
        ricampionate=metriche_neve(*ricampionate, indice_clima),
        brier=metriche_brier(somme_brier),
        coppie=somme_brier[0, 0, ..., 1],
        giorni_evento=giorni_con_evento(date, osservati, maschere),
        somme_per_finestra=(brier, contingenze, errori),
        blocchi=blocchi,
    )


def _numero(valore: float, cifre: int = 3) -> str:
    return f"{valore:.{cifre}f}" if np.isfinite(valore) else "-"


def _con_estremi(puntuale: float, basso: float, alto: float, cifre: int = 3) -> str:
    return f"{_numero(puntuale, cifre)} [{_numero(basso, cifre)}, {_numero(alto, cifre)}]"


def _con_intervallo(puntuale: float, ricampionate: np.ndarray, cifre: int = 3) -> str:
    return _con_estremi(puntuale, *intervallo(ricampionate), cifre)


def _giorno(indice: int) -> str:
    return "1-7" if indice == 0 else str(indice)


def _nota(giorni_evento: int) -> str:
    return "  descrittiva" if giorni_evento < GIORNI_EVENTO_MINIMI else ""


def _metrica(
    valutazione: Valutazione, chiave: str, nome: str, cella: tuple[int, ...], cifre: int = 3
) -> str:
    """Valore [IC 95%] di una metrica per variante; "-" se la variante manca."""
    varianti = valutazione.varianti_p if chiave in ("brier", "bss") else valutazione.varianti_s
    if nome not in varianti:
        return "-"
    indice = (varianti.index(nome), *cella)
    return _con_intervallo(
        valutazione.puntuali[chiave][indice],
        valutazione.ricampionate[chiave][(slice(None), *indice)],
        cifre,
    )


def _da_somme(valutazione: Valutazione, chiave: str, somme: np.ndarray) -> np.ndarray:
    """BSS (`chiave` "bss", da somme del Brier) o MAE della SWE ("mae", da errori) per variante,
    da somme cumulate sulle finestre anche con un asse di blocchi in testa, come `metriche_neve`:
    la statistica del jackknife-t."""
    totali = con_totale(somme)
    if chiave == "bss":
        return _brier_e_bss(totali, valutazione.varianti_p.index(CLIMA))[1]
    return _rapporto(totali[..., 0], totali[..., 2])


def _differenza_bss(valutazione: Valutazione, cella: tuple[int, ...]) -> str:
    """BSS corretta meno grezza [IC 95% jackknife-t sui blocchi della valutazione]."""
    if "H" not in valutazione.varianti_p:
        return "-"
    grezza = (valutazione.varianti_p.index("H"), *cella)
    corretta = (valutazione.varianti_p.index("H corretta"), *cella)

    def differenza(brier: np.ndarray) -> np.ndarray:
        bss = _da_somme(valutazione, "bss", brier)
        return bss[(..., *corretta)] - bss[(..., *grezza)]

    basso, alto = intervallo_jackknife_t(
        differenza, valutazione.somme_per_finestra[:1], valutazione.blocchi
    )
    puntuali = valutazione.puntuali["bss"]
    return _con_estremi(puntuali[corretta] - puntuali[grezza], float(basso), float(alto))


def stampa_teste(valutazione: Valutazione, gruppi: Sequence[str]) -> None:
    """Brier e BSS delle teste contro i campi, grezze e corrette, con accanto ERA5 si'/no (0/1)."""
    varianti = valutazione.varianti_p
    if "H" not in varianti:
        print(f"\n== {valutazione.nome}: nessuna testa per soglia, solo la SWE attesa")
    indice_clima = varianti.index(CLIMA)
    metriche = valutazione.brier
    print(
        f"\n== {valutazione.nome}: P(SWE osservata 24 h >= soglia) contro i campi neve. BSS "
        "rispetto alla climatologia per campo e mese del periodo di adattamento; H = teste "
        "grezze P(ERA5 >= soglia), corretta = alle soglie ERA5 equivalenti; ERA5 si/no = 0/1 "
        "sulle stesse coppie, non un limite superiore (resa probabilita' avrebbe Brier minore); "
        "[IC 95%] bootstrap a blocchi (corretta - H: jackknife-t a blocchi); g_ev = date "
        f"indipendenti con evento; {NOTA_GIORNI_INSIEME}"
    )
    print(
        f"{'gruppo':<10} {'soglia':>6} {'giorno':>6} {'g_ev':>4} {'coppie':>6} {'eventi':>6} "
        f"{'freq':>6} {'p_clima':>7} {'BS_clima':>8}  BSS: H | H corretta | corretta - H | "
        "ERA5 si/no | ERA5 corretta si/no"
    )
    for colonna, gruppo in enumerate(gruppi):
        for posizione, soglia in enumerate(SOGLIE_MM):
            for giorno in range(valutazione.puntuali["bss"].shape[-2]):
                cella = (posizione, giorno, colonna)
                clima = (indice_clima, *cella)
                celle_classi = metriche["classi_celle"][clima]
                p_clima = (
                    np.nansum(metriche["classi_p"][clima] * celle_classi) / celle_classi.sum()
                    if celle_classi.sum() else np.nan
                )
                parti = [
                    _metrica(valutazione, "bss", "H", cella),
                    _metrica(valutazione, "bss", "H corretta", cella),
                    _differenza_bss(valutazione, cella),
                    *(
                        _numero(valutazione.puntuali["bss"][(varianti.index(nome), *cella)])
                        for nome in ("ERA5", "ERA5 corretta")
                    ),
                ]
                giorni_evento = int(valutazione.giorni_evento[cella])
                print(
                    f"{gruppo:<10} {soglia:>6.0f} {_giorno(giorno):>6} {giorni_evento:>4} "
                    f"{int(valutazione.coppie[giorno, colonna]):>6} "
                    f"{int(metriche['eventi'][clima]):>6} "
                    f"{_numero(metriche['frequenza'][clima], 4):>6} {_numero(p_clima, 4):>7} "
                    f"{_numero(valutazione.puntuali['brier'][clima], 5):>8}  "
                    + " | ".join(parti) + _nota(giorni_evento)
                )


def stampa_affidabilita(valutazione: Valutazione, gruppi: Sequence[str]) -> None:
    """Affidabilita' delle teste grezze e corrette sui giorni 1-7 insieme."""
    nomi = [nome for nome in ("H", "H corretta") if nome in valutazione.varianti_p]
    if not nomi:
        return
    classi = " ".join(
        f"[{basso:g},{alto:g}{']' if alto == 1.0 else ')'}"
        for basso, alto in itertools.pairwise((0.0, *LIMITI_AFFIDABILITA, 1.0))
    )
    print(
        f"\n== {valutazione.nome}: affidabilita', giorni 1-7; per classe di p {classi}: "
        "p media/frequenza osservata (coppie)"
    )
    metriche = valutazione.brier
    for colonna, gruppo in enumerate(gruppi):
        for posizione, soglia in enumerate(SOGLIE_MM):
            for nome in nomi:
                cella = (valutazione.varianti_p.index(nome), posizione, 0, colonna)
                voci = " ".join(
                    f"{_numero(media, 4)}/{_numero(frequenza, 4)} ({int(celle)})"
                    for media, frequenza, celle in zip(
                        metriche["classi_p"][cella],
                        metriche["classi_frequenza"][cella],
                        metriche["classi_celle"][cella],
                        strict=True,
                    )
                )
                print(f"{gruppo:<10} {soglia:>4.0f} mm {nome:<11} {voci}")


def stampa_swe(valutazione: Valutazione, gruppi: Sequence[str]) -> None:
    """Soglie decise dalla SWE attesa (POD/FAR/bias/SEDI) e MAE/bias nei giorni nevosi."""
    puntuali = valutazione.puntuali
    giorni = range(1, puntuali["sedi"].shape[-2])
    print(
        f"\n== {valutazione.nome}: SWE attesa >= soglia contro i campi, giorni 1-7 insieme; "
        "FAR = falsi allarmi / eventi previsti; SEDI [IC 95%], poi SEDI per giorno 1..7; "
        f"quantili e rapporto = SWE corretta; {NOTA_GIORNI_INSIEME}"
    )
    print(f"{'gruppo':<10} {'soglia':>6} {'variante':<14} {'POD':>6} {'FAR':>6} {'bias':>6}  "
          "SEDI [IC 95%] | per giorno")
    for colonna, gruppo in enumerate(gruppi):
        for posizione, soglia in enumerate(SOGLIE_MM):
            nota = _nota(int(valutazione.giorni_evento[posizione, 0, colonna]))
            for indice, nome in enumerate(valutazione.varianti_s):
                cella = (indice, posizione, 0, colonna)
                per_giorno = " ".join(
                    _numero(puntuali["sedi"][indice, posizione, giorno, colonna], 2)
                    for giorno in giorni
                )
                print(
                    f"{gruppo:<10} {soglia:>6.0f} {nome:<14} {_numero(puntuali['pod'][cella]):>6} "
                    f"{_numero(puntuali['far'][cella]):>6} "
                    f"{_numero(puntuali['bias'][cella], 2):>6}  "
                    f"{_metrica(valutazione, 'sedi', nome, cella[1:])} | {per_giorno}{nota}"
                )
    print(
        f"\n== {valutazione.nome}: SWE nei giorni con neve osservata o prevista da almeno una "
        "variante o modello (>= 1 mm), gli stessi per tutti, giorni 1-7 insieme; MAE e bias in "
        f"mm [IC 95%], poi MAE per giorno 1..7; {NOTA_GIORNI_INSIEME}"
    )
    for colonna, gruppo in enumerate(gruppi):
        nota = _nota(int(valutazione.giorni_evento[0, 0, colonna]))
        for indice, nome in enumerate(valutazione.varianti_s):
            per_giorno = " ".join(
                _numero(puntuali["mae"][indice, giorno, colonna], 2) for giorno in giorni
            )
            print(
                f"{gruppo:<10} {nome:<14} n {int(puntuali['n_swe'][indice, 0, colonna]):>5} "
                f"MAE {_metrica(valutazione, 'mae', nome, (0, colonna), 2)} "
                f"bias {_metrica(valutazione, 'bias_swe', nome, (0, colonna), 2)} | "
                f"{per_giorno}{nota}"
            )


def _differenza(
    altra: Valutazione, riferimento: Valutazione, chiave: str, nome: str, cella: tuple[int, ...]
) -> str:
    """Metrica ("bss" o "mae") di `altra` meno quella di `riferimento` per la stessa variante
    [IC 95% jackknife-t sui blocchi delle stesse finestre]."""
    varianti = "varianti_p" if chiave == "bss" else "varianti_s"
    if nome not in getattr(altra, varianti) or nome not in getattr(riferimento, varianti):
        return "-"
    nuova = (getattr(altra, varianti).index(nome), *cella)
    vecchia = (getattr(riferimento, varianti).index(nome), *cella)
    # Somme del Brier per il BSS, degli errori per il MAE (ordine di `somme_della_finestra`).
    parte = 0 if chiave == "bss" else 2

    def differenza(somme_altra: np.ndarray, somme_riferimento: np.ndarray) -> np.ndarray:
        return (
            _da_somme(altra, chiave, somme_altra)[(..., *nuova)]
            - _da_somme(riferimento, chiave, somme_riferimento)[(..., *vecchia)]
        )

    basso, alto = intervallo_jackknife_t(
        differenza,
        (altra.somme_per_finestra[parte], riferimento.somme_per_finestra[parte]),
        altra.blocchi,
    )
    return _con_estremi(
        altra.puntuali[chiave][nuova] - riferimento.puntuali[chiave][vecchia],
        float(basso),
        float(alto),
    )


def stampa_confronto(valutazioni: Sequence[Valutazione], gruppi: Sequence[str]) -> None:
    """Differenze appaiate contro il primo modello, giorni 1-7 insieme, sulle stesse finestre."""
    riferimento = valutazioni[0]
    for altra in valutazioni[1:]:
        print(
            f"\n-- {altra.nome} contro {riferimento.nome}: differenza [IC 95% jackknife-t], "
            "giorni 1-7; BSS delle teste corrette (positiva = meglio), MAE della SWE corretta coi "
            f"quantili (negativa = meglio); {NOTA_GIORNI_INSIEME}"
        )
        for colonna, gruppo in enumerate(gruppi):
            parti = [
                f"BSS {soglia:g} mm "
                + _differenza(altra, riferimento, "bss", "H corretta", (posizione, 0, colonna))
                for posizione, soglia in enumerate(SOGLIE_MM)
            ]
            parti.append(
                "MAE " + _differenza(altra, riferimento, "mae", "H quantili", (0, colonna))
            )
            print(f"{gruppo:<10} " + " | ".join(parti))


def stampa_intestazione(
    estratti: Estratti,
    date: np.ndarray,
    osservati: np.ndarray,
    gruppi: Sequence[str],
    maschere: np.ndarray,
    correzione: CorrezioneNeve,
) -> None:
    validi = np.isfinite(osservati)
    print(
        f"\n{len(estratti.starts)} finestre di validazione con ultimo ingresso alle 06 UTC, T0 "
        f"{estratti.t0[0]:%Y-%m-%d} - {estratti.t0[-1]:%Y-%m-%d}; rilievi dal {date.min()} al "
        f"{date.max()} ({np.unique(date).size} date)"
    )
    print(
        f"correzione: fasce {', '.join(gruppi[1:])}, periodi "
        f"{', '.join(f'{inizio}..{fine}' for inizio, fine in correzione.periodi)}, coppie sha256 "
        f"{correzione.sha256_coppie}"
    )
    for gruppo, maschera in zip(gruppi, maschere, strict=True):
        campi = int((validi.any(axis=(0, 1)) & maschera).sum())
        print(
            f"  {gruppo:<10} campi con rilievi {campi:>3} su {int(maschera.sum()):>3}, coppie "
            f"finestra-giorno-campo {int(validi[..., maschera].sum())}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, action="append", required=True)
    parser.add_argument("--fold", type=int, default=94)
    parser.add_argument(
        "--ingressi-ifs", action="store_true",
        help="ingressi dalle analisi IFS corrette, come in esercizio, invece che da ERA5",
    )
    parser.add_argument("--correzione", type=Path, default=CARTELLA / "correzione_neve.json")
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--ripetizioni", type=int, default=1000)
    parser.add_argument("--giorni-per-blocco", type=int, default=5)
    parser.add_argument("--seme", type=int, default=0)
    parser.add_argument("--ricalcola", action="store_true")
    args = parser.parse_args()
    if min(args.threads, args.ripetizioni, args.giorni_per_blocco) < 1:
        parser.error("--threads, --ripetizioni e --giorni-per-blocco devono essere positivi")
    torch.set_num_threads(args.threads)

    correzione = carica_correzione(args.correzione)
    if correzione.soglie_mm != SOGLIE_MM:
        raise SystemExit(f"Soglie della correzione {correzione.soglie_mm}, attese {SOGLIE_MM}")
    campi = list(leggi_campi(CARTELLA).values())
    codici = [campo.codice for campo in campi]
    rilievi = leggi_rilievi(CARTELLA)
    rilievi = rilievi[rilievi["campo"].isin(codici) & rilievi["swe_mm"].notna()]
    quote = np.array([campo.quota_m for campo in campi], dtype=np.float64)
    fasce_campi = indici_fascia(quote, correzione.confini_m)
    gruppi = (TUTTI, *(fascia.nome for fascia in correzione.fasce))
    maschere = np.stack([
        np.ones(len(campi), dtype=bool),
        *(fasce_campi == indice for indice in range(len(correzione.fasce))),
    ])

    estratti = [
        estrai_ai_campi(
            percorso, args.fold, campi, args.ingressi_ifs, args.max_windows, args.ricalcola
        )
        for percorso in args.config
    ]
    for altro in estratti[1:]:
        if altro.starts != estratti[0].starts:
            raise SystemExit(
                f"{altro.nome}: finestre diverse da {estratti[0].nome}, confronto non appaiato"
            )
    date = date_dei_giorni(estratti[0].t0, estratti[0].swe_h.shape[1])
    if nel_periodo(date.ravel(), correzione.periodi).any():
        raise SystemExit("Date verificate dentro il periodo di adattamento della correzione")
    osservati = osservati_allineati(rilievi, date, codici)
    clima = clima_alle_date(climatologia(rilievi, codici, fasce_campi, correzione.periodi), date)
    stampa_intestazione(estratti[0], date, osservati, gruppi, maschere, correzione)
    numero_blocchi = np.unique(blocchi_di_giorni(estratti[0].t0, args.giorni_per_blocco)).size
    print(
        f"bootstrap: {numero_blocchi} blocchi da {args.giorni_per_blocco} giorni"
        + ("" if numero_blocchi >= BLOCCHI_MINIMI else ", intervalli non stimabili")
    )
    # Giorni nevosi comuni a tutte le varianti di tutti i modelli: MAE confrontabili fra loro.
    nevosi = giorni_nevosi_comuni(
        [
            valori
            for modello in estratti
            for valori in varianti(modello, quote, correzione, clima)[1].values()
        ],
        osservati,
    )

    valutazioni = []
    for modello in estratti:
        valutazione = valuta(
            modello, osservati, date, quote, maschere, correzione, clima,
            giorni_per_blocco=args.giorni_per_blocco, ripetizioni=args.ripetizioni,
            seme=args.seme, nevosi=nevosi,
        )
        stampa_teste(valutazione, gruppi)
        stampa_affidabilita(valutazione, gruppi)
        stampa_swe(valutazione, gruppi)
        valutazioni.append(valutazione)
    if len(valutazioni) > 1:
        stampa_confronto(valutazioni, gruppi)


if __name__ == "__main__":
    with registra_esecuzione("verifica_neve_campi"):
        main()
