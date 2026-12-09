"""Prova unica D41 v1: WindowGist con INCA e le corse IFS contro IFS e la versione con INCA.

Regola fissata prima di ogni risultato (agent/DECISIONS.md, D41, "Plan v1" e "Clarifications").
Finestre del fold 94 con T0 alle 00 UTC e la corsa IFS del giorno: il blocco `test`
(10/04-08/07/2026, circa 80) si legge una volta sola, con `--test-unico` e a rifinitura finita; il
blocco `val` (circa 50) serve alle prove a secco. Ingressi come in esercizio: analisi IFS corrette
verso ERA5 (come `valuta_innesto.py --ingressi-ifs`), INCA-v1 e stazioni fino a T0 e, per il nuovo
modello, i canali della corsa IFS delle 00 UTC. Sul val la correzione e' quella di P; il test usa
quella stimata allo stesso modo ma senza il blocco di test (`CORREZIONE_DEL_TEST`, decisione
dell'autore del 05/12/2026) e non parte se i giorni che dichiara esclusi non coprono tutti i suoi
ingressi. Tre previsioni alle 20 scadenze (+6...+120 h):

- `nuovo`: la rifinitura D41 (`best`, pesi medi), uscite a 1 km;
- `versione_inca`: la versione con INCA all'epoca 52 (`models/h_6h_5g_innesto`, in sola lettura)
  con gli stessi ingressi tranne i canali IFS, uscite a 1 km;
- `ifs`: la corsa IFS grezza come prodotto al punto: bilineare dal riquadro a 0,25 gradi e
  -0,56 K/100 m dalla quota della griglia a quella del punto. La quota della griglia e'
  l'orografia di IFS, quella a cui si riferisce la sua t2m: il geopotenziale al suolo / g di ECMWF
  Open Data sui nodi del riquadro (`datasets/orografia_ifs_0p25_dolomiti.npz`, scritto da
  `scripts/scarica_orografia_ifs.py`; decisione dell'autore del 06/12/2026 prima del test unico,
  prima era la `z` statica di ERA5 come in `correzione_locale.py`). Senza quel file, o se i suoi
  nodi non sono quelli delle corse, la prova non parte.

Verita': le stazioni ARPAV del riquadro INCA, indipendenti da INCA (la t2m a 1 km del pixel piu'
vicino portata alla quota della stazione come in `valuta_innesto.py`), con la t2m vera
all'istante dello slot stimata dalle medie orarie dell'archivio, (m(t) + m(t + 1 h)) / 2
(`dwf.osservazioni.verita_agli_slot`, decisione dell'autore del 06/12/2026 prima del test: la
media dell'ora che finisce allo slot e' in ritardo di mezz'ora), e i pixel dell'analisi
INCA-v1 a ogni scadenza (IFS portata alla quota del pixel). Il nuovo VINCE se la variazione
relativa del MAE di t2m sui giorni 1-5 (nuovo/rivale - 1) ha il limite superiore dell'intervallo
al 95% (blocchi di 10 giorni di T0, D44) sotto lo zero contro IFS e contro la versione con INCA, su
entrambe le verita': 4 condizioni. Secondarie ai pixel: rugiada (solo contro la versione con
INCA, l'archivio IFS non ce l'ha) e velocita' del vento a 10 m, con la guardia "non oltre il 2%
peggio della versione con INCA" (stima puntuale), vincolante: se manca, il nuovo non vince.
Con meno di due blocchi l'intervallo non e' stimabile e la condizione non passa (aggiunta del
05/12/2026, prima di ogni risultato). Gli intervalli sono jackknife-t sui blocchi
(`dwf.valutazione_quota.intervallo_variazione_relativa`), non il bootstrap a blocchi scritto
nella regola: a 10 blocchi il suo percentile copriva circa l'89% (decisione dell'autore del
05/12/2026, prima di ogni risultato). Per giorno, per fascia di quota delle stazioni e con
ingressi ERA5 i risultati sono descrittivi e non cambiano l'esito; il controllo con ingressi
ERA5 fa parte del test unico (sempre con `--test-unico`), nelle prove a secco va chiesto con
`--ingressi-era5`.

Per finestra si salvano somme ai pixel e t2m alle stazioni (pochi kB) in
`datasets/valutazioni_corse_ifs/cache`, in una cartella che cambia con pesi, config, versione
delle metriche e cio' che entra nei numeri: statistiche, raccordo INCA v2 -> v1 e store letti
(INCA compresa) come in `valuta_per_quota.py`, metadati e manifest dello store delle analisi IFS,
corse IFS lette, orografia IFS del rivale ed elenco esatto delle stazioni. Le stazioni ARPAV
scelte, con le t2m, hanno una
cache a parte (versione 3: prima la t2m era la media dell'ora) che segue anagrafica e dati
dell'archivio negli istanti valutati e nell'ora dopo ciascuno. Un'esecuzione interrotta riparte
da dove era arrivata; le cache delle versioni precedenti non si riusano. Un checkpoint che non si
legge mentre un addestramento lo salva si rilegge qualche volta prima di fermarsi. L'esito va in
`datasets/valutazioni_corse_ifs/esito_<blocco>.json`, quello del test una volta sola; i numeri si
stampano solo dopo averlo scritto.

Uso:
    python -u scripts/valuta_corse_ifs.py --blocco val [--ingressi-era5] [--max-finestre 3]
    python -u scripts/valuta_corse_ifs.py --blocco test --test-unico

Correzione degli ingressi del test, una volta prima del test (stessa config e variante `_quota`
della correzione di P, giorni esclusi = blocco di test 10/04-08/07/2026, che contiene tutti gli
ingressi delle sue finestre):
    python -u scripts/stima_correzione_ifs.py --config configs/h_6h_5g_innesto_corse_ifs.yaml
        --quota --escludi-da 2026-04-10 --escludi-a 2026-07-08
        --uscita datasets/correzione_ifs_era5_senza_test_d41_quota.npz
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import sys
import time
import zipfile
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch

from dwf.checkpoint import STATE_METADATA_NAME
from dwf.config import Config
from dwf.data.corse_ifs import (
    CANALI_CORSE_IFS,
    CARTELLA_CORSE,
    SCADENZE_ORE,
    DatasetCorseIfs,
    LettoreCorseIfs,
    interpola_bilineare,
)
from dwf.data.dataset import build_reader, chiama_rete, split_bounds
from dwf.data.features import NormStats, ritenta_se_bloccato
from dwf.data.inca import (
    KEY_INCA,
    QUOTA_RIFERIMENTO_M,
    LettoreInca,
    chiave_inca,
    denormalizza_inca,
)
from dwf.data.ingressi_ifs import LettoreIngressiIfs, correzione_ifs_per_variabili
from dwf.data.stazioni import salva_atomico
from dwf.models.window_gist.corse_ifs import (
    CHIAVE_CORSE_IFS,
    carica_rete_corse_ifs,
    carica_sorgente,
)
from dwf.models.window_gist.innesto import UsciteInnesto, blocco_innesto
from dwf.neve24 import SLOT_PER_GIORNO
from dwf.osservazioni import (
    CARTELLA_TEMPO_REALE_ARPAV,
    ORE_PER_SLOT,
    Stazione,
    leggi_arpav,
    tabella_tempo_reale_arpav,
    verita_agli_slot,
)
from dwf.persistence import WEIGHTS_NAME, PersistenceError, load_metadata
from dwf.provenienza import impronta_configurazione, provenienza
from dwf.punto import GRADIENTE_TERMICO_K_PER_M, correggi_t2m_per_quota
from dwf.registro import registra_esecuzione
from dwf.train import HISTORY_NAME, LATEST_NAME, deve_fermarsi
from dwf.valutazione_quota import blocchi_di_giorni, intervallo_variazione_relativa

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE))

from scripts.rifinisci_corse_ifs import (  # noqa: E402
    BEST_NAME,
    CONFIG,
    CONFIG_SORGENTE,
    FOLD,
    MONITOR,
    controlla_copia,
    finestre_con_corsa,
    impronta_finestre,
    limiti_della_config,
)
from scripts.scarica_orografia_ifs import NOME_OROGRAFIA, PROVENIENZA  # noqa: E402
from scripts.train_model import NOME_BLOCCO, pid_del_blocco  # noqa: E402
from scripts.valuta_innesto import (  # noqa: E402
    DISTANZA_MASSIMA_KM,
    QUANTITA,
    per_giorno,
    pixel_vicino,
    somme_errori,
)
from scripts.valuta_per_quota import (  # noqa: E402
    _rapporto,
    dipendenze_numeriche,
    ritenta_se_in_scrittura,
)

CARTELLA_USCITA = RADICE / "datasets" / "valutazioni_corse_ifs"
CARTELLA_STAZIONI = RADICE / "datasets" / "stazioni"
BLOCCHI = ("val", "test")
SORGENTI = ("nuovo", "versione_inca", "ifs")
NOMI = {"nuovo": "nuovo", "versione_inca": "versione con INCA", "ifs": "IFS"}
RIVALI = ("ifs", "versione_inca")
NOMI_RIVALI = {"ifs": "IFS", "versione_inca": "la versione con INCA"}
VERITA = ("stazioni", "pixel")
NOMI_VERITA = {"stazioni": "alle stazioni ARPAV", "pixel": "ai pixel INCA"}
# Uscite a 1 km e campi INCA veri; il vento si confronta come velocita' da u10 e v10.
VARIABILI_FINI = ("t2m", "td2m", "u10", "v10")
VARIABILI = ("t2m", "td2m", "vento")
# Secondarie e loro rivali: l'archivio delle corse IFS non ha la rugiada.
SECONDARIE = (("td2m", ("versione_inca",)), ("vento", ("versione_inca", "ifs")))
FASCE_STAZIONI_M = (
    ("<1000", -np.inf, 1000.0),
    ("1000-1700", 1000.0, 1700.0),
    (">1700", 1700.0, np.inf),
)
GRUPPI_STAZIONI = ("tutte", *(nome for nome, _, _ in FASCE_STAZIONI_M))
# Blocchi di T0 degli intervalli, nel test e nelle prove a secco: 10 giorni, 8 sulle 80
# finestre del test (D44, decisione dell'autore prima di ogni risultato: a 5 erano correlati).
GIORNI_PER_BLOCCO = 10
LIVELLO = 0.95
GUARDIA = 0.02
# Correzione IFS -> ERA5 degli ingressi del test unico (d41-03), sotto la radice dei dati: come
# quella di P, `_quota` accanto con i campi in quota, ma stimata senza il blocco di test.
CORREZIONE_DEL_TEST = "correzione_ifs_era5_senza_test_d41.npz"
# Versione delle chiavi della cache. Dalla 2 seguono anche store letti, raccordo INCA, archivio
# ARPAV ed elenco esatto delle stazioni: cartelle e file della 1 non si riusano.
VERSIONE_CACHE = 2
# Versione della sola cache delle stazioni ARPAV (`chiave_delle_stazioni`): dalla 3 la t2m vera e'
# quella all'istante dello slot (decisione dell'autore del 06/12/2026). La chiave delle previsioni
# resta della versione 2: cambia solo se cambia l'elenco delle stazioni.
VERSIONE_CACHE_STAZIONI = 3
# La verita' alle stazioni, nelle intestazioni stampate e nell'esito.
VERITA_STAZIONI = (
    "t2m all'istante dello slot, stimata dalle medie orarie ARPAV: (m(t) + m(t + 1 h)) / 2"
)
# Versione del calcolo delle somme per finestra: da aumentare quando cambia, cosi' le previsioni
# in cache si ricalcolano.
VERSIONE_METRICHE = 1
ASSOLUTO, ERRORE, CONTEGGIO = (QUANTITA.index(nome) for nome in ("abs", "err", "n"))


class ValutazioneError(RuntimeError):
    """La prova non si puo' fare come fissata: blocco, rifinitura, dati o esito gia' scritto."""


# --------------------------------------------------------------------------- #
# Rifinitura e finestre
# --------------------------------------------------------------------------- #


def rifinitura_in_corso(cartella: Path) -> int | None:
    """PID vivo dell'addestramento che tiene il blocco di `cartella` (`scripts/train_model.py`)."""
    blocco = cartella / NOME_BLOCCO
    return pid_del_blocco(blocco) if blocco.is_file() else None


def problemi_della_rifinitura(
    cartella: Path, limiti: Mapping[str, Any], impronta: str | None = None
) -> list[str]:
    """Perche' la rifinitura in `cartella` non e' finita come da piano; vuota se lo e'.

    Finita: stato `latest` completato coi limiti del piano registrati nei metadati di `latest`
    (`limiti` di `limiti_della_config`, in vigore dal cambio dell'autore del 04/12: epoche,
    pazienza dell'arresto e plateau come train.py, sulla perdita a 1 km), cronologia chiusa
    dall'arresto anticipato o dall'ultima epoca di quei limiti, `history.json` (scritto solo a
    fine corsa), `best` con i pesi medi dell'epoca migliore e, con `impronta`, addestrato su
    tutte le finestre del piano.
    """
    percorso = cartella / LATEST_NAME / STATE_METADATA_NAME
    if not percorso.is_file():
        return [f"nessuna rifinitura in {cartella}"]
    stato = json.loads(percorso.read_text(encoding="utf-8"))
    problemi = []
    if stato.get("completed") is not True:
        problemi.append(f"non completata (ultima epoca salvata {stato.get('epoch')})")
    try:
        registrati = (
            ritenta_se_in_scrittura(load_metadata)(cartella / LATEST_NAME).get("ottimizzatore")
            or {}
        )
    except PersistenceError as errore:
        return [*problemi, str(errore)]
    attesi = {
        "epoche_massime": limiti["epoche"],
        "pazienza": limiti["pazienza"],
        "lr_schedule": "plateau",
        "plateau": limiti["plateau"],
        "monitor": MONITOR,
    }
    diversi = [chiave for chiave, valore in attesi.items() if registrati.get(chiave) != valore]
    if diversi:
        dettaglio = ", ".join(
            f"{chiave} {registrati.get(chiave)!r} e non {attesi[chiave]!r}" for chiave in diversi
        )
        problemi.append(f"limiti registrati in {LATEST_NAME} diversi dal piano: {dettaglio}")
    storia = stato.get("history") or []
    migliore = stato.get("best_epoch")
    ultima = storia[-1].get("epoch") if storia else None
    if ultima is None or ultima != stato.get("epoch"):
        problemi.append(f"cronologia fino all'epoca {ultima}, stato all'epoca {stato.get('epoch')}")
    elif not diversi:
        pazienza, massime = registrati["pazienza"], registrati["epoche_massime"]
        if not isinstance(migliore, int) or not (
            deve_fermarsi(ultima, migliore, pazienza) or ultima == massime
        ):
            problemi.append(
                f"finita all'epoca {ultima} con la migliore {migliore}: ne' arresto anticipato "
                f"(pazienza {pazienza}) ne' ultima epoca del piano ({massime})"
            )
    if not (cartella / HISTORY_NAME).is_file():
        problemi.append(f"{HISTORY_NAME} assente: la corsa non e' arrivata in fondo")
    try:
        metadati = ritenta_se_in_scrittura(load_metadata)(cartella / BEST_NAME)
    except PersistenceError as errore:
        return [*problemi, str(errore)]
    if not (cartella / BEST_NAME / WEIGHTS_NAME).is_file():
        problemi.append(f"pesi di {BEST_NAME} assenti")
    if (metadati.get("checkpoint_kind"), metadati.get("weights")) != ("best", "media_esponenziale"):
        problemi.append(f"{BEST_NAME} non ha i pesi medi scelti dalla rifinitura")
    if metadati.get("epoch") != migliore:
        problemi.append(
            f"{BEST_NAME} e' l'epoca {metadati.get('epoch')}, la migliore la {migliore}"
        )
    finestre = (metadati.get(CHIAVE_CORSE_IFS) or {}).get("finestre") or {}
    if impronta is not None and finestre.get("impronta") != impronta:
        problemi.append(f"{BEST_NAME} non viene da tutte le finestre del piano (--max-finestre?)")
    return problemi


def controlla_test_unico(
    cartella: Path, esito: Path, limiti: Mapping[str, Any], impronta: str | None = None
) -> None:
    """Errore se il test non si puo' leggere: esito gia' scritto, rifinitura in corso o non finita
    come da piano."""
    if esito.exists():
        raise ValutazioneError(f"il test e' gia' stato letto: {esito} non si riscrive")
    pid = rifinitura_in_corso(cartella)
    if pid is not None:
        raise ValutazioneError(f"rifinitura in corso in {cartella} (pid {pid})")
    problemi = problemi_della_rifinitura(cartella, limiti, impronta)
    if problemi:
        raise ValutazioneError("il test si legge solo a rifinitura finita: " + "; ".join(problemi))


def finestre_del_blocco(
    config: Config, blocco: str, lettore: Any, corse: Any, *, test_unico: bool = False
) -> list[int]:
    """Inizi del blocco del fold 94 con T0 alle 00 UTC e la corsa IFS del giorno
    (`finestre_con_corsa` della rifinitura). Il test solo con `test_unico`; le finestre di un
    altro blocco non devono toccare gli slot del test, nemmeno con le scadenze."""
    if blocco not in BLOCCHI:
        raise ValutazioneError(f"blocco {blocco!r} fuori da {BLOCCHI}")
    if blocco == "test" and not test_unico:
        raise ValutazioneError("il blocco test si legge una volta sola, con --test-unico")
    inizi = finestre_con_corsa(config, blocco, lettore, corse)
    confini = None if blocco == "test" else split_bounds(config, FOLD, "test")
    if confini is not None:
        lunghezza = config.windows.input_slots + config.windows.output_slots
        dentro = [
            inizio for inizio in inizi if inizio < confini[1] and inizio + lunghezza > confini[0]
        ]
        if dentro:
            raise ValutazioneError(f"{len(dentro)} finestre di {blocco} toccano gli slot del test")
    return inizi


def controlla_correzione_del_test(percorso: Path, istanti: Sequence[datetime]) -> tuple[date, date]:
    """Giorni esclusi dalla stima della correzione IFS -> ERA5 `percorso` (voce `escluso` di
    `scripts/stima_correzione_ifs.py`); errore se il file manca o non li dichiara, o se non
    coprono i giorni di tutti gli `istanti` d'ingresso del test."""
    if not istanti:
        raise ValutazioneError("nessun ingresso del test da controllare")
    try:
        with np.load(percorso, allow_pickle=False) as dati:
            da, a = (date.fromisoformat(str(giorno)) for giorno in dati["escluso"])
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as errore:
        raise ValutazioneError(
            f"correzione degli ingressi del test assente o senza periodo escluso: {percorso} "
            f"({errore}); il comando che la stima e' nella docstring di valuta_corse_ifs.py"
        ) from errore
    primo, ultimo = min(istanti).date(), max(istanti).date()
    if not da <= primo <= ultimo <= a:
        raise ValutazioneError(
            f"la correzione {percorso.name} e' stimata escludendo {da} - {a}, ma gli ingressi "
            f"del test vanno dal {primo} al {ultimo}: sarebbe stimata anche su di loro"
        )
    return da, a


def correzione_degli_ingressi(
    config: Config, variabili: Sequence[str], istanti: Sequence[datetime], *, test_unico: bool
) -> tuple[Path | None, tuple[date, date] | None]:
    """Correzione da dare a `LettoreIngressiIfs` con `variabili` e giorni che esclude: quella di
    P (config) nelle prove a secco; `CORREZIONE_DEL_TEST` nel test unico, solo se esclude i giorni
    di tutti gli `istanti` d'ingresso (`controlla_correzione_del_test` sul file che il lettore
    apre: `_quota` accanto con i campi in quota)."""
    if not test_unico:
        return config.ifs_correction_path, None
    correzione = config.data_root / CORREZIONE_DEL_TEST
    file = correzione_ifs_per_variabili(correzione, variabili)
    return correzione, controlla_correzione_del_test(file, istanti)


# --------------------------------------------------------------------------- #
# IFS al punto, stazioni e cache
# --------------------------------------------------------------------------- #


def orografia_ifs(
    percorso: Path, lat_nodi: np.ndarray, lon_nodi: np.ndarray
) -> tuple[np.ndarray, dict[str, str]]:
    """Quota (m) dei nodi `(lat_nodi, lon_nodi)` delle corse IFS dall'orografia di IFS in
    `percorso` (`scripts/scarica_orografia_ifs.py`) e provenienza, con lo SHA-256 del file;
    errore se il file manca, non si legge, non ha la provenienza o non ha esattamente quei nodi."""
    try:
        with np.load(percorso, allow_pickle=False) as dati:
            nodi = (np.asarray(dati["latitudini"]), np.asarray(dati["longitudini"]))
            quota = np.asarray(dati["quota_m"], dtype=np.float64)
            provenienza = {chiave: str(dati[chiave]) for chiave in PROVENIENZA}
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as errore:
        raise ValutazioneError(
            f"orografia IFS del rivale assente o illeggibile: {percorso} ({errore}); la scrive "
            "scripts/scarica_orografia_ifs.py"
        ) from errore
    attesi = (np.asarray(lat_nodi), np.asarray(lon_nodi))
    if not all(np.array_equal(letti, voluti) for letti, voluti in zip(nodi, attesi, strict=True)):
        raise ValutazioneError(
            f"{percorso.name}: nodi diversi da quelli del riquadro delle corse IFS"
        )
    if quota.shape != (attesi[0].size, attesi[1].size) or not np.isfinite(quota).all():
        raise ValutazioneError(f"{percorso.name}: quota {quota.shape} non finita o fuori dai nodi")
    return quota, {"file": percorso.name, "sha256": sha256_del_file(percorso), **provenienza}


class IfsAlPunto:
    """La corsa IFS delle 00 UTC come prodotto al punto, ai punti di `corse`.

    t2m e vento sono bilineari dal riquadro a 0,25 gradi (`LettoreCorseIfs`); la t2m passa col
    gradiente di `dwf.punto` dalla quota della griglia, interpolata allo stesso modo, a
    `quota_punti`.
    """

    def __init__(
        self, corse: LettoreCorseIfs, quota_griglia: np.ndarray, quota_punti: np.ndarray
    ) -> None:
        attesa = (corse.lat_griglia.size, corse.lon_griglia.size)
        if np.shape(quota_griglia) != attesa:
            raise ValutazioneError(
                f"quota della griglia {np.shape(quota_griglia)}, il riquadro IFS e' {attesa}"
            )
        self.corse = corse
        self.quota_griglia = interpola_bilineare(quota_griglia, corse.pesi)
        self.quota_punti = np.asarray(quota_punti, dtype=np.float32)
        if self.quota_punti.shape != self.quota_griglia.shape:
            raise ValutazioneError("serve una quota per punto")

    def campi(self, riferimento: datetime) -> dict[str, np.ndarray] | None:
        """t2m alla quota dei punti e velocita' del vento `(scadenza, *punti)`; None senza corsa."""
        campi = self.corse.campi(riferimento)
        if campi is None:
            return None
        return {
            "t2m": correggi_t2m_per_quota(campi["t2m"], self.quota_griglia, self.quota_punti),
            "vento": np.hypot(campi["u10"], campi["v10"]),
        }


class StazioniArpav(NamedTuple):
    """Stazioni ARPAV nel riquadro: anagrafica, pixel INCA piu' vicino, t2m agli `istanti`."""

    ids: np.ndarray
    nomi: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    quota_m: np.ndarray
    righe: np.ndarray
    colonne: np.ndarray
    km: np.ndarray
    osservate: np.ndarray
    istanti: np.ndarray


def scegli_stazioni_arpav(
    serie: Mapping[Stazione, Any],
    lat_pixel: np.ndarray,
    lon_pixel: np.ndarray,
    istanti: Sequence[datetime],
) -> StazioniArpav:
    """Come `valuta_innesto.py`: le stazioni ARPAV a non piu' di `DISTANZA_MASSIMA_KM` dal pixel
    piu' vicino con almeno una t2m vera agli `istanti`, quella all'istante stimata dalle medie
    orarie (`verita_agli_slot`)."""
    scelte = []
    for stazione, tabella in sorted(serie.items(), key=lambda voce: voce[0].id):
        if stazione.fonte != "arpav":
            continue
        (riga, colonna), km = pixel_vicino(lat_pixel, lon_pixel, stazione.lat, stazione.lon)
        if km > DISTANZA_MASSIMA_KM:
            continue
        osservate, _ = verita_agli_slot(tabella, list(istanti), stazione.fonte)
        if np.isfinite(osservate).any():
            scelte.append((stazione, riga, colonna, km, osservate))
    return StazioniArpav(
        ids=np.array([voce[0].id for voce in scelte], dtype=str),
        nomi=np.array([voce[0].nome for voce in scelte], dtype=str),
        lat=np.array([voce[0].lat for voce in scelte], dtype=np.float64),
        lon=np.array([voce[0].lon for voce in scelte], dtype=np.float64),
        quota_m=np.array([voce[0].quota_m for voce in scelte], dtype=np.float64),
        righe=np.array([voce[1] for voce in scelte], dtype=np.int64),
        colonne=np.array([voce[2] for voce in scelte], dtype=np.int64),
        km=np.array([voce[3] for voce in scelte], dtype=np.float64),
        osservate=np.array([voce[4] for voce in scelte], dtype=np.float64).reshape(
            len(scelte), len(istanti)
        ),
        istanti=np.array(istanti, dtype="datetime64[ns]"),
    )


def maschere_delle_fasce(quote: np.ndarray) -> np.ndarray:
    """`(gruppo, stazione)` per `GRUPPI_STAZIONI`: tutte, poi le fasce di quota della stazione."""
    quote = np.asarray(quote, dtype=np.float64)
    return np.stack(
        [
            np.ones(quote.size, dtype=bool),
            *((quote >= basso) & (quote < alto) for _, basso, alto in FASCE_STAZIONI_M),
        ]
    )


def chiave_della_cache(dati: Any) -> str:
    return hashlib.sha256(json.dumps(dati, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def sha256_del_file(percorso: Path) -> str:
    with percorso.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def identita_store_ifs(store: Path) -> dict[str, Any]:
    """Lo store delle analisi IFS come in `valuta_per_quota.chiave_cache`: nome, SHA-256 e mtime
    dei metadati consolidati e del manifest accanto, che cambiano quando lo store si ricostruisce,
    si allunga o riceve nuovi istanti."""
    return {
        "nome": store.name,
        "metadati": [
            [percorso.name, sha256_del_file(percorso), percorso.stat().st_mtime_ns]
            for percorso in (store / ".zmetadata", store.with_name(f"{store.stem}_manifest.json"))
            if percorso.exists()
        ],
    }


def chiave_delle_finestre(
    config: Config,
    dipendenze: Mapping[str, Any],
    impronte: Mapping[str, str | None],
    store_ifs: Path,
    corse: Sequence[Path | None],
    stazioni: StazioniArpav,
) -> str:
    """Chiave della cartella delle previsioni per finestra: versioni della cache e delle metriche,
    pesi delle reti, correzione IFS e orografia IFS del rivale (`impronte`), impronta della
    config, `dipendenze` della versione con INCA (`valuta_per_quota.dipendenze_numeriche`:
    statistiche, raccordo INCA v2 -> v1 e identita' degli store letti, INCA compresa),
    `identita_store_ifs` delle analisi, contenuto delle corse IFS lette dalle finestre del
    blocco (None dove manca: corse aggiunte fuori dal blocco non la cambiano) ed elenco esatto
    delle stazioni, da cui dipendono le previsioni alle stazioni: codice, posizione, quota e
    pixel INCA."""
    return chiave_della_cache(
        {
            "versione": VERSIONE_CACHE,
            "versione_metriche": VERSIONE_METRICHE,
            "impronte": dict(impronte),
            "config": impronta_configurazione(config),
            "dipendenze": dict(dipendenze),
            "store_ifs": identita_store_ifs(store_ifs),
            "corse_ifs": [
                None if corsa is None else [corsa.name, sha256_del_file(corsa)] for corsa in corse
            ],
            "stazioni": [
                stazioni.ids.tolist(),
                stazioni.lat.tolist(),
                stazioni.lon.tolist(),
                stazioni.quota_m.tolist(),
                stazioni.righe.tolist(),
                stazioni.colonne.tolist(),
            ],
        }
    )


def salva_npz(percorso: Path, **array: np.ndarray) -> None:
    contenuto = io.BytesIO()
    np.savez_compressed(contenuto, **array)
    salva_atomico(percorso, contenuto.getvalue())


def leggi_npz(percorso: Path) -> dict[str, np.ndarray] | None:
    """Gli array di un file della cache; None se manca o non si legge (allora si ricalcola)."""
    if not percorso.is_file():
        return None
    try:
        with np.load(percorso, allow_pickle=False) as dati:
            return {nome: dati[nome] for nome in dati.files}
    except (OSError, ValueError, KeyError, zipfile.BadZipFile):
        return None


def ore_della_verita(istanti: Sequence[datetime]) -> tuple[datetime, datetime]:
    """Prima e ultima ora dell'archivio ARPAV che entrano nella verita' agli `istanti`
    (`verita_agli_slot`): da `ORE_PER_SLOT` ore prima del primo (la pioggia) all'ora dopo l'ultimo
    (la t2m all'istante), anche a cavallo d'anno."""
    return min(istanti) - timedelta(hours=ORE_PER_SLOT), max(istanti) + timedelta(hours=1)


def anni_della_verita(istanti: Sequence[datetime]) -> range:
    """Anni dei file orari pubblicati ARPAV che servono alla verita' agli `istanti`."""
    inizio, fine = ore_della_verita(istanti)
    return range(inizio.year, fine.year + 1)


def identita_arpav(cartella: Path, istanti: Sequence[datetime]) -> dict[str, Any]:
    """Cio' dell'archivio ARPAV in `cartella` (`leggi_arpav`) che decide stazioni e t2m agli
    `istanti`, nei byte: l'anagrafica, i file orari pubblicati degli anni che servono
    (`anni_della_verita`, uno per stazione e anno) e, del tempo reale (uno per stazione,
    allungato ogni 6 ore), solo le righe delle ore che servono (`ore_della_verita`)."""
    inizio, fine = ore_della_verita(istanti)
    anni = anni_della_verita(istanti)
    pubblicati = []
    for file in sorted((cartella / "orari").glob("*.csv")):
        anno = file.stem.rsplit("_", 1)[-1]
        # `<codice>_<anno>.csv`; un nome diverso conta comunque.
        if not anno.isdigit() or int(anno) in anni:
            pubblicati.append([file.name, sha256_del_file(file)])
    tempo_reale = []
    for file in sorted((cartella / CARTELLA_TEMPO_REALE_ARPAV).glob("*.csv")):
        tabella = tabella_tempo_reale_arpav(file)
        righe = tabella[(tabella.index >= inizio) & (tabella.index <= fine)]
        if len(righe):
            contenuto = righe.to_csv().encode("utf-8")
            tempo_reale.append([file.name, hashlib.sha256(contenuto).hexdigest()])
    anagrafica = cartella / "anagrafica.json"
    return {
        "anagrafica": sha256_del_file(anagrafica) if anagrafica.is_file() else None,
        "orari": pubblicati,
        "tempo_reale": tempo_reale,
    }


def chiave_delle_stazioni(
    cartella: Path, istanti: Sequence[datetime], lat_pixel: np.ndarray, lon_pixel: np.ndarray
) -> str:
    """Chiave della cache delle stazioni ARPAV della prova: versione della cache delle stazioni,
    distanza massima dal pixel, istanti, posizione dei pixel INCA e `identita_arpav` dell'archivio
    in `cartella`."""
    pixel = np.stack([lat_pixel, lon_pixel]).astype(np.float64)
    return chiave_della_cache(
        {
            "versione": VERSIONE_CACHE_STAZIONI,
            "km": DISTANZA_MASSIMA_KM,
            "istanti": [f"{istante:%Y%m%d%H}" for istante in istanti],
            "pixel": hashlib.sha256(pixel.tobytes()).hexdigest(),
            "archivio": identita_arpav(cartella, istanti),
        }
    )


def stazioni_della_prova(
    percorso: Path, lat_pixel: np.ndarray, lon_pixel: np.ndarray, istanti: Sequence[datetime]
) -> StazioniArpav:
    """Le stazioni ARPAV della prova dalla cache `percorso`, o dall'archivio (solo gli anni che
    servono, `anni_della_verita`) poi salvate li'."""
    salvate = leggi_npz(percorso)
    if salvate is not None and set(salvate) == set(StazioniArpav._fields):
        stazioni = StazioniArpav(**salvate)
        if np.array_equal(stazioni.istanti, np.array(istanti, dtype="datetime64[ns]")):
            return stazioni
    print(f"lettura delle stazioni da {CARTELLA_STAZIONI / 'arpav'} ...", flush=True)
    avvio = time.perf_counter()
    stazioni = scegli_stazioni_arpav(
        leggi_arpav(CARTELLA_STAZIONI / "arpav", anni_della_verita(istanti)),
        lat_pixel,
        lon_pixel,
        istanti,
    )
    salva_npz(percorso, **stazioni._asdict())
    print(f"  {stazioni.ids.size} stazioni ARPAV nel riquadro, {time.perf_counter() - avvio:.0f} s")
    return stazioni


# --------------------------------------------------------------------------- #
# Previsioni per finestra
# --------------------------------------------------------------------------- #


def uscite_a_1km(
    uscita: Any,
    campione: Mapping[str, torch.Tensor],
    bersagli: Sequence[str],
    n_uscita: int,
    stats: NormStats,
) -> dict[str, np.ndarray]:
    """Medie a 1 km `(scadenza, y, x)` nelle unita' INCA, sull'ancora diurna come in
    `valuta_innesto.py`, piu' la velocita' del vento."""
    if not isinstance(uscita, UsciteInnesto):
        raise ValutazioneError("la rete non ha le uscite a 1 km")
    campi = {
        nome: denormalizza_inca(
            nome,
            blocco_innesto(uscita.fine, bersagli, n_uscita, nome, "mean")[0].numpy()
            + campione[chiave_inca("ancora", nome)].numpy(),
            stats,
        )
        for nome in bersagli
    }
    campi["vento"] = np.hypot(campi["u10"], campi["v10"])
    return campi


def somme_ai_pixel(
    sorgenti: Mapping[str, Mapping[str, np.ndarray]], vero: Mapping[str, np.ndarray]
) -> np.ndarray:
    """`(scadenza, sorgente, variabile, quantita')` per `SORGENTI` e `VARIABILI`: per ogni
    variabile solo dove il vero e tutte le sorgenti che la prevedono sono finiti."""
    somme = np.zeros((vero["t2m"].shape[0], len(SORGENTI), len(VARIABILI), len(QUANTITA)))
    for indice, variabile in enumerate(VARIABILI):
        presenti = [nome for nome in SORGENTI if variabile in sorgenti.get(nome, {})]
        valido = np.isfinite(vero[variabile])
        for nome in presenti:
            valido &= np.isfinite(sorgenti[nome][variabile])
        for nome in presenti:
            somme[:, SORGENTI.index(nome), indice] = somme_errori(
                sorgenti[nome][variabile], vero[variabile], valido
            )
    return somme


def somme_alle_stazioni(
    previste: np.ndarray, osservate: np.ndarray, maschere: np.ndarray
) -> np.ndarray:
    """`(scadenza, gruppo, sorgente, quantita')` da previste `(sorgente, scadenza, stazione)`,
    osservate `(scadenza, stazione)` e maschere `(gruppo, stazione)`: solo le coppie con
    l'osservazione e tutte le sorgenti finite."""
    valido = np.isfinite(osservate) & np.isfinite(previste).all(axis=0)
    somme = np.zeros((previste.shape[1], maschere.shape[0], previste.shape[0], len(QUANTITA)))
    for gruppo, maschera in enumerate(maschere):
        for sorgente, valori in enumerate(previste):
            somme[:, gruppo, sorgente] = somme_errori(
                valori[:, maschera], osservate[:, maschera], valido[:, maschera]
            )
    return somme


class Contesto(NamedTuple):
    """Reti, dataset, verita' e prodotti IFS che servono a prevedere e verificare una finestra."""

    reti: dict[str, torch.nn.Module]
    dataset: dict[str, DatasetCorseIfs]
    stats: NormStats
    bersagli: tuple[str, ...]
    n_ingresso: int
    n_uscita: int
    inca: LettoreInca
    ifs_pixel: IfsAlPunto
    ifs_stazioni: IfsAlPunto
    stazioni: StazioniArpav
    quota_inca: np.ndarray


def previsioni_della_finestra(
    contesto: Contesto, posizione: int, ingressi: str
) -> dict[str, np.ndarray]:
    """Somme ai pixel `(scadenza, sorgente, variabile, quantita')` e t2m alle stazioni
    `(sorgente, scadenza, stazione)` di una finestra con gli ingressi `ingressi` ("ifs" o "era5");
    una corsa IFS con valori non finiti lascia la finestra fuori da tutti i confronti."""
    dataset = contesto.dataset[ingressi]
    inizio = dataset.starts[posizione]
    riferimento = dataset.reader.valid_time(inizio + contesto.n_ingresso - 1)
    stazioni = contesto.stazioni
    previste = np.full(
        (len(SORGENTI), contesto.n_uscita, stazioni.ids.size), np.nan, dtype=np.float32
    )
    ifs_pixel = contesto.ifs_pixel.campi(riferimento)
    ifs_stazioni = contesto.ifs_stazioni.campi(riferimento)
    if ifs_pixel is None or ifs_stazioni is None:
        vuote = np.zeros((contesto.n_uscita, len(SORGENTI), len(VARIABILI), len(QUANTITA)))
        return {"corsa_valida": np.array(False), "pixel": vuote, "stazioni": previste}
    campione = dataset[posizione]
    # La versione con INCA riceve lo stesso ingresso a 1 km senza i canali IFS in coda.
    senza_corse = {**campione, KEY_INCA: campione[KEY_INCA][:-CANALI_CORSE_IFS]}
    fini = {
        nome: uscite_a_1km(
            chiama_rete(rete, campione if nome == "nuovo" else senza_corse, aggiungi_lotto=True),
            campione,
            contesto.bersagli,
            contesto.n_uscita,
            contesto.stats,
        )
        for nome, rete in contesto.reti.items()
    }
    vero = ritenta_se_bloccato(contesto.inca.finestra)(
        inizio + contesto.n_ingresso, contesto.n_uscita, VARIABILI_FINI
    )
    vero["vento"] = np.hypot(vero["u10"], vero["v10"])
    pixel = somme_ai_pixel({**fini, "ifs": ifs_pixel}, vero)
    scarto = GRADIENTE_TERMICO_K_PER_M * (
        stazioni.quota_m - contesto.quota_inca[stazioni.righe, stazioni.colonne]
    )
    for indice, nome in enumerate(SORGENTI):
        previste[indice] = (
            ifs_stazioni["t2m"]
            if nome == "ifs"
            else fini[nome]["t2m"][:, stazioni.righe, stazioni.colonne] + scarto
        )
    return {"corsa_valida": np.array(True), "pixel": pixel, "stazioni": previste}


def finestra_in_cache(
    contesto: Contesto, cartella: Path, posizione: int, ingressi: str
) -> tuple[dict[str, np.ndarray], bool]:
    """Previsioni della finestra dalla cache in `cartella`, o calcolate e salvate; vero se
    calcolate ora."""
    inizio = contesto.dataset[ingressi].starts[posizione]
    percorso = cartella / f"{inizio}_{ingressi}.npz"
    salvate = leggi_npz(percorso)
    if (
        salvate is not None
        and {"corsa_valida", "pixel", "stazioni", "stazioni_id"} <= set(salvate)
        and np.array_equal(salvate["stazioni_id"], contesto.stazioni.ids)
    ):
        return salvate, False
    risultato = previsioni_della_finestra(contesto, posizione, ingressi)
    salva_npz(percorso, stazioni_id=contesto.stazioni.ids, **risultato)
    return risultato, True


# --------------------------------------------------------------------------- #
# Somme, confronti ed esito
# --------------------------------------------------------------------------- #


class Somme(NamedTuple):
    """Somme per finestra `(finestra, giorno, gruppo, sorgente, variabile, quantita')`."""

    valori: np.ndarray
    gruppi: tuple[str, ...]
    variabili: tuple[str, ...]

    def scegli(
        self, sorgente: str, variabile: str = "t2m", gruppo: int = 0, giorno: int | None = None
    ) -> np.ndarray:
        """`(finestra, quantita')` di una sorgente nel giorno `giorno` (da 0) o nei giorni 1-5."""
        indici = (gruppo, SORGENTI.index(sorgente), self.variabili.index(variabile))
        parte = self.valori[:, :, indici[0], indici[1], indici[2]]
        return parte.sum(axis=1) if giorno is None else parte[:, giorno]


def somme_della_prova(
    risultati: Sequence[Mapping[str, np.ndarray]],
    stazioni: StazioniArpav,
    colonne: Sequence[Sequence[int]],
) -> tuple[Somme, Somme]:
    """Somme per giorno di scadenza ai pixel INCA (riquadro) e alle stazioni (tutte e per fascia);
    `colonne` da' per finestra la colonna di `stazioni.osservate` di ogni scadenza."""
    maschere = maschere_delle_fasce(stazioni.quota_m)
    alle_stazioni = [
        somme_alle_stazioni(
            np.asarray(risultato["stazioni"], dtype=np.float64),
            stazioni.osservate[:, list(colonne_finestra)].T,
            maschere,
        )
        for risultato, colonne_finestra in zip(risultati, colonne, strict=True)
    ]
    pixel = per_giorno(np.stack([np.asarray(risultato["pixel"]) for risultato in risultati]))
    return (
        Somme(pixel[:, :, None], ("riquadro",), VARIABILI),
        Somme(per_giorno(np.stack(alle_stazioni))[..., None, :], GRUPPI_STAZIONI, ("t2m",)),
    )


def confronta(candidata: np.ndarray, rivale: np.ndarray, blocchi: np.ndarray) -> dict[str, Any]:
    """MAE e bias di due sorgenti da somme `(finestra, quantita')` sulle stesse coppie e
    variazione relativa del MAE candidata/rivale - 1, con l'intervallo al 95% jackknife-t sui
    blocchi (`intervallo_variazione_relativa` su |errori| e coppie); NaN senza coppie e, per
    l'intervallo, con meno di due blocchi."""
    totali = [somme.sum(axis=0) for somme in (candidata, rivale)]
    mae = [float(_rapporto(totale[ASSOLUTO], totale[CONTEGGIO])) for totale in totali]
    with np.errstate(divide="ignore", invalid="ignore"):
        variazione = float(np.float64(mae[0]) / np.float64(mae[1]) - 1.0)
    basso, alto = intervallo_variazione_relativa(
        candidata[:, [ASSOLUTO, CONTEGGIO]],
        rivale[:, [ASSOLUTO, CONTEGGIO]],
        blocchi,
        livello=LIVELLO,
    )
    return {
        "mae_nuovo": mae[0],
        "mae_rivale": mae[1],
        "bias_nuovo": float(_rapporto(totali[0][ERRORE], totali[0][CONTEGGIO])),
        "bias_rivale": float(_rapporto(totali[1][ERRORE], totali[1][CONTEGGIO])),
        "variazione": variazione,
        "basso": float(basso),
        "alto": float(alto),
        "coppie": int(totali[0][CONTEGGIO]),
    }


def condizione_rispettata(confronto: Mapping[str, Any] | None) -> bool:
    """Limite superiore dell'intervallo finito e sotto lo zero."""
    alto = None if confronto is None else confronto.get("alto")
    return alto is not None and math.isfinite(alto) and alto < 0.0


def esito_d41(
    condizioni: Mapping[tuple[str, str], Mapping[str, Any]],
    guardia: Mapping[str, bool | None] | None = None,
) -> tuple[bool, list[str]]:
    """Regola D41: vince solo se le 4 condizioni `(verita', rivale)` hanno il limite superiore
    sotto lo zero e la guardia delle secondarie tiene per ogni variabile; un limite NaN o None
    (nessuna coppia), una condizione assente o una guardia non valutabile non passano.
    Restituisce l'esito e le condizioni mancate."""
    mancate = []
    for verita in VERITA:
        for rivale in RIVALI:
            voce = condizioni.get((verita, rivale))
            if condizione_rispettata(voce):
                continue
            alto = None if voce is None else voce.get("alto")
            dettaglio = (
                f"limite superiore {100 * alto:+.1f}%"
                if alto is not None and math.isfinite(alto)
                else "non valutabile"
            )
            mancate.append(f"contro {NOMI_RIVALI[rivale]} {NOMI_VERITA[verita]}: {dettaglio}")
    for variabile, rispettata in (guardia or {}).items():
        if not rispettata:
            stato = "non valutabile" if rispettata is None else "violata"
            mancate.append(f"guardia {variabile} {stato}")
    return not mancate, mancate


def riga_esito(vince: bool, mancate: Sequence[str]) -> str:
    return "ESITO D41: VINCE" if vince else f"ESITO D41: NON VINCE ({'; '.join(mancate)})"


def guardia_rispettata(variazione: float) -> bool | None:
    """Guardia delle secondarie: il nuovo non oltre `GUARDIA` peggio della versione con INCA
    (stima puntuale); None se non valutabile."""
    return bool(variazione <= GUARDIA) if math.isfinite(variazione) else None


def analizza(pixel: Somme, stazioni: Somme, blocchi: np.ndarray) -> dict[str, Any]:
    """Le 4 condizioni della regola, le secondarie con la guardia e le descrittive per giorno e
    per fascia di quota delle stazioni."""
    verita = {"stazioni": stazioni, "pixel": pixel}

    def contro(somme: Somme, rivale: str, variabile: str = "t2m", **scelta: Any) -> dict[str, Any]:
        return confronta(
            somme.scegli("nuovo", variabile, **scelta),
            somme.scegli(rivale, variabile, **scelta),
            blocchi,
        )

    secondarie = {
        variabile: {rivale: contro(pixel, rivale, variabile) for rivale in rivali}
        for variabile, rivali in SECONDARIE
    }
    elenco_giorni = (
        ("stazioni", "t2m", RIVALI),
        ("pixel", "t2m", RIVALI),
        *(("pixel", variabile, rivali) for variabile, rivali in SECONDARIE),
    )
    return {
        "condizioni": {
            (nome, rivale): contro(somme, rivale)
            for nome, somme in verita.items()
            for rivale in RIVALI
        },
        "secondarie": secondarie,
        "guardia": {
            variabile: guardia_rispettata(voci["versione_inca"]["variazione"])
            for variabile, voci in secondarie.items()
        },
        "per_giorno": {
            f"{nome}/{variabile}": {
                rivale: [
                    contro(verita[nome], rivale, variabile, giorno=giorno)
                    for giorno in range(pixel.valori.shape[1])
                ]
                for rivale in rivali
            }
            for nome, variabile, rivali in elenco_giorni
        },
        "fasce": {
            fascia: {rivale: contro(stazioni, rivale, gruppo=indice) for rivale in RIVALI}
            for indice, fascia in enumerate(GRUPPI_STAZIONI)
            if indice
        },
    }


def controllo_era5(pixel: Somme, stazioni: Somme, blocchi: np.ndarray) -> dict[str, Any]:
    """Le due reti con ingressi ERA5 invece delle analisi IFS (descrittivo): t2m sui giorni 1-5."""
    return {
        f"{nome}/{rivale}": confronta(somme.scegli("nuovo"), somme.scegli(rivale), blocchi)
        for nome, somme in (("stazioni", stazioni), ("pixel", pixel))
        for rivale in RIVALI
    }


# --------------------------------------------------------------------------- #
# Stampa, file dell'esito e programma
# --------------------------------------------------------------------------- #


def _percento(valore: float) -> str:
    return f"{100 * valore:+.1f}%" if math.isfinite(valore) else "-"


def _gradi(valore: float) -> str:
    return f"{valore:.3f}" if math.isfinite(valore) else "-"


def testo_confronto(confronto: Mapping[str, Any], rivale: str) -> str:
    """MAE del nuovo e del rivale, variazione del MAE [IC 95%] e coppie, su una riga."""
    return (
        f"nuovo {_gradi(confronto['mae_nuovo'])}, {NOMI[rivale]} "
        f"{_gradi(confronto['mae_rivale'])}: {_percento(confronto['variazione'])} "
        f"[{_percento(confronto['basso'])}, {_percento(confronto['alto'])}] su "
        f"{confronto['coppie']} coppie"
    )


def stampa(
    analisi: Mapping[str, Any], controllo: Mapping[str, Any] | None, giorni_per_blocco: int
) -> None:
    """Descrittive, secondarie con la guardia, MAE di t2m e le 4 condizioni della regola, con
    gli intervalli a blocchi di `giorni_per_blocco` giorni di T0."""
    intervalli = f"IC 95% jackknife-t, blocchi di {giorni_per_blocco} giorni di T0"
    print(
        "\n== descrittive (non cambiano l'esito): MAE per giorno di scadenza e variazione del "
        f"nuovo contro ciascun rivale [{intervalli}], negativa = nuovo meglio"
    )
    for chiave, per_rivale in analisi["per_giorno"].items():
        for rivale, giorni in per_rivale.items():
            print(f"{chiave} contro {NOMI[rivale]}")
            for giorno, confronto in enumerate(giorni, start=1):
                print(f"  g{giorno} {testo_confronto(confronto, rivale)}")
    print("\n== descrittive: t2m alle stazioni ARPAV per fascia di quota, giorni 1-5")
    for fascia, per_rivale in analisi["fasce"].items():
        for rivale, confronto in per_rivale.items():
            print(f"  {fascia:<10} {testo_confronto(confronto, rivale)}")
    if controllo is not None:
        print(
            "\n== descrittive: le due reti con ingressi ERA5 invece delle analisi IFS, t2m giorni "
            "1-5 (anche la versione con INCA con ERA5)"
        )
        for chiave, confronto in controllo.items():
            verita, rivale = chiave.split("/")
            print(f"  {verita:<9} {testo_confronto(confronto, rivale)}")
    print(
        "\n== secondarie ai pixel INCA, giorni 1-5; guardia: il nuovo non oltre "
        f"+{100 * GUARDIA:g}% sulla versione con INCA (stima puntuale)"
    )
    for variabile, per_rivale in analisi["secondarie"].items():
        for rivale, confronto in per_rivale.items():
            print(f"  {variabile:<5} {testo_confronto(confronto, rivale)}")
        guardia = analisi["guardia"][variabile]
        stato = "non valutabile" if guardia is None else "rispettata" if guardia else "VIOLATA"
        print(f"  {variabile:<5} guardia {stato}")
    condizioni = analisi["condizioni"]
    print("\n== MAE di t2m sui giorni 1-5 (C), sulle coppie con tutte e tre le previsioni")
    for verita in VERITA:
        mae = {"nuovo": condizioni[(verita, RIVALI[0])]["mae_nuovo"]}
        mae.update({rivale: condizioni[(verita, rivale)]["mae_rivale"] for rivale in RIVALI})
        print(
            f"  {NOMI_VERITA[verita]:<20} "
            + "  ".join(f"{NOMI[nome]} {_gradi(valore)}" for nome, valore in mae.items())
            + f"  ({condizioni[(verita, RIVALI[0])]['coppie']} coppie)"
        )
    print(
        "\n== regola D41 (fissata prima dei risultati): MAE di t2m sui giorni 1-5, nuovo/rivale - 1"
        f" [{intervalli}]; verita' alle stazioni: {VERITA_STAZIONI}"
    )
    for (verita, rivale), confronto in condizioni.items():
        giudizio = "rispettata" if condizione_rispettata(confronto) else "NON rispettata"
        print(
            f"  contro {NOMI_RIVALI[rivale]} {NOMI_VERITA[verita]}: "
            f"{testo_confronto(confronto, rivale)} -> {giudizio}"
        )


def per_json(valore: Any) -> Any:
    """NaN e infiniti come null, tipi NumPy come quelli di Python, chiavi come stringhe."""
    if isinstance(valore, Mapping):
        return {str(chiave): per_json(voce) for chiave, voce in valore.items()}
    if isinstance(valore, list | tuple):
        return [per_json(voce) for voce in valore]
    if isinstance(valore, np.ndarray):
        return per_json(valore.tolist())
    if isinstance(valore, np.generic):
        valore = valore.item()
    if isinstance(valore, float) and not math.isfinite(valore):
        return None
    return valore


def _crea_esclusivo(percorso: Path, testo: str) -> None:
    """Crea `percorso` col `testo`, errore se esiste gia'; se la scrittura non finisce il file
    appena creato si toglie, cosi' un nuovo tentativo lo ricrea intero."""
    file = percorso.open("x", encoding="utf-8")
    try:
        with file:
            file.write(testo)
    except BaseException:
        percorso.unlink(missing_ok=True)
        raise


def scrivi_esito(percorso: Path, contenuto: Mapping[str, Any], *, una_volta: bool) -> None:
    """JSON dell'esito; con `una_volta` la creazione e' esclusiva (un file esistente resta) e si
    ritenta se un altro processo tiene bloccato il file (`ritenta_se_bloccato`)."""
    testo = json.dumps(per_json(contenuto), indent=2, ensure_ascii=False, allow_nan=False)
    if not una_volta:
        salva_atomico(percorso, testo.encode("utf-8"))
        return
    percorso.parent.mkdir(parents=True, exist_ok=True)
    ritenta_se_bloccato(_crea_esclusivo)(percorso, testo)


def concludi(
    percorso: Path,
    contenuto: Mapping[str, Any],
    analisi: Mapping[str, Any],
    controllo: Mapping[str, Any] | None,
    giorni_per_blocco: int,
    *,
    una_volta: bool,
) -> None:
    """Scrive l'esito `contenuto` e solo dopo stampa i numeri e la sua riga: un errore o
    un'interruzione prima della scrittura non ne mostra nessuno, e il test unico non si rilegge
    dopo averli visti."""
    scrivi_esito(percorso, contenuto, una_volta=una_volta)
    stampa(analisi, controllo, giorni_per_blocco)
    print(f"\nesito scritto in {percorso}")
    print(contenuto["esito"]["riga"])


def analizza_argomenti() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--blocco", choices=BLOCCHI, default="val")
    parser.add_argument(
        "--test-unico",
        action="store_true",
        help="legge il blocco test: una volta sola e a rifinitura finita",
    )
    parser.add_argument(
        "--ingressi-era5",
        action="store_true",
        help="controllo descrittivo con ingressi ERA5 per le due reti; nel test unico sempre",
    )
    parser.add_argument(
        "--max-finestre", type=int, default=None, help="solo le prime N finestre (prove su val)"
    )
    parser.add_argument(
        "--cartella",
        type=Path,
        default=None,
        help="rifinitura al posto di models/h_6h_5g_innesto_corse_ifs/fold_94 (prove su val)",
    )
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.test_unico != (args.blocco == "test"):
        parser.error("il test si legge solo con --blocco test e --test-unico insieme")
    if args.test_unico and (args.max_finestre is not None or args.cartella is not None):
        parser.error("il test unico usa tutte le finestre e la rifinitura del piano")
    if args.max_finestre is not None and args.max_finestre < 1:
        parser.error("--max-finestre deve essere almeno 1")
    # Il controllo con ingressi ERA5 sta dentro il test unico (D41): non si puo' saltare.
    args.ingressi_era5 = args.ingressi_era5 or args.test_unico
    # Blocchi della regola (D44), gli stessi nel test unico e nelle prove a secco.
    args.giorni_per_blocco = GIORNI_PER_BLOCCO
    return args


@torch.no_grad()
def main() -> None:
    args = analizza_argomenti()
    torch.set_num_threads(args.threads)
    avvio = time.perf_counter()
    config = Config.load(CONFIG, project_root=RADICE)
    sorgente = Config.load(CONFIG_SORGENTE, project_root=RADICE)
    controlla_copia(config, sorgente)
    limiti = limiti_della_config(config)
    cartella = (args.cartella if args.cartella is not None else config.fold_dir(FOLD)).resolve()
    esito = CARTELLA_USCITA / f"esito_{args.blocco}.json"
    if args.test_unico:
        controlla_test_unico(cartella, esito, limiti)
    elif (pid := rifinitura_in_corso(cartella)) is not None:
        raise ValutazioneError(f"rifinitura in corso in {cartella} (pid {pid}): best cambia")
    if not (cartella / BEST_NAME / WEIGHTS_NAME).is_file():
        raise ValutazioneError(f"nessun {BEST_NAME} in {cartella}")

    rete_inca, stats, ingressi, _, metadati_inca = ritenta_se_in_scrittura(carica_sorgente)(
        sorgente, FOLD
    )
    rete_nuova, metadati_nuovo = ritenta_se_in_scrittura(carica_rete_corse_ifs)(
        cartella / BEST_NAME, config
    )
    canali_inca = rete_inca.innesto.spec.in_channels
    if rete_nuova.innesto.spec.in_channels != canali_inca + CANALI_CORSE_IFS:
        raise ValutazioneError("ingresso a 1 km del nuovo diverso da INCA piu' i canali IFS")
    bersagli = tuple(config.features.inca_bersagli)
    n_ingresso, n_uscita = config.windows.input_slots, config.windows.output_slots
    if bersagli != VARIABILI_FINI or n_uscita != len(SCADENZE_ORE) or n_uscita % SLOT_PER_GIORNO:
        raise ValutazioneError("uscite a 1 km o scadenze diverse da quelle della regola")

    lettore = build_reader(config, ingressi)
    inca = LettoreInca(config.inca_path)
    cartella_corse = config.data_root / CARTELLA_CORSE
    corse = LettoreCorseIfs(cartella_corse, inca.lat, inca.lon, stats)
    impronta = impronta_finestre(
        finestre_con_corsa(config, "train", lettore, corse),
        finestre_con_corsa(config, "val", lettore, corse),
    )
    if args.test_unico:
        controlla_test_unico(cartella, esito, limiti, impronta)
    else:
        for problema in problemi_della_rifinitura(cartella, limiti, impronta):
            print(f"attenzione, rifinitura non finita come da piano (prova a secco): {problema}")
    inizi = finestre_del_blocco(config, args.blocco, lettore, corse, test_unico=args.test_unico)
    escluse = set(config.features.exclude_input_variables)
    variabili_ifs = [nome for nome in ingressi.dynamic_variables if nome not in escluse]
    correzione, periodo_escluso = correzione_degli_ingressi(
        config,
        variabili_ifs,
        [lettore.valid_time(inizio + passo) for inizio in inizi for passo in range(n_ingresso)],
        test_unico=args.test_unico,
    )
    lettore_ifs = LettoreIngressiIfs(
        lettore, config.ifs_store_path, variabili_ifs, ingressi=n_ingresso, correzione=correzione
    )
    coperte = lettore_ifs.inizi_coperti(inizi)
    scoperte = len(inizi) - len(coperte)
    inizi = coperte[: args.max_finestre]
    if not inizi:
        raise ValutazioneError(f"nessuna finestra del blocco {args.blocco} con le analisi IFS")
    t0 = [lettore.valid_time(inizio + n_ingresso - 1) for inizio in inizi]
    blocchi = blocchi_di_giorni(t0, args.giorni_per_blocco)

    # Pixel INCA sulla griglia del modello e loro quota, come `valuta_innesto.py`.
    righe_pixel, colonne_pixel, _ = lettore.geometria_inca
    latitudini, longitudini = lettore.latitudes, lettore.longitudes
    passo_griglia = float(latitudini[0] - latitudini[1])
    lat_pixel = float(latitudini[0]) - righe_pixel.astype(np.float64) * passo_griglia
    lon_pixel = float(longitudini[0]) + colonne_pixel.astype(np.float64) * passo_griglia
    quota_inca = lettore.statici_inca[0] * 1000.0 + QUOTA_RIFERIMENTO_M
    quota_riquadro, orografia = orografia_ifs(
        config.data_root / NOME_OROGRAFIA, corse.lat_griglia, corse.lon_griglia
    )
    istanti_finestre = [
        [lettore.valid_time(inizio + n_ingresso + passo) for passo in range(n_uscita)]
        for inizio in inizi
    ]
    istanti = sorted({istante for finestra in istanti_finestre for istante in finestra})
    colonna = {istante: indice for indice, istante in enumerate(istanti)}
    colonne = [[colonna[istante] for istante in finestra] for finestra in istanti_finestre]
    cache = CARTELLA_USCITA / "cache"
    chiave_stazioni = chiave_delle_stazioni(
        CARTELLA_STAZIONI / "arpav", istanti, lat_pixel, lon_pixel
    )
    stazioni = stazioni_della_prova(
        cache / f"stazioni_{args.blocco}_{chiave_stazioni}.npz", lat_pixel, lon_pixel, istanti
    )
    if not stazioni.ids.size:
        raise ValutazioneError("nessuna stazione ARPAV nel riquadro con osservazioni")
    ifs_pixel = IfsAlPunto(corse, quota_riquadro, quota_inca)
    ifs_stazioni = IfsAlPunto(
        LettoreCorseIfs(cartella_corse, stazioni.lat, stazioni.lon, stats),
        quota_riquadro,
        stazioni.quota_m,
    )
    letture = {"ifs": lettore_ifs, "era5": lettore} if args.ingressi_era5 else {"ifs": lettore_ifs}
    dataset = {
        nome: DatasetCorseIfs(
            config,
            ingressi,
            stats,
            inizi,
            lettura,
            crop_size=None,
            crops_per_window=1,
            seed=config.training.seed,
            deterministic_crops=True,
            corse=corse,
        )
        for nome, lettura in letture.items()
    }
    correzione = lettore_ifs.percorso_correzione
    impronte = {
        "nuovo": sha256_del_file(cartella / BEST_NAME / WEIGHTS_NAME),
        "versione_inca": sha256_del_file(sorgente.fold_dir(FOLD) / WEIGHTS_NAME),
        "correzione": None if correzione is None else sha256_del_file(correzione),
        "orografia_ifs": orografia["sha256"],
    }
    chiave_finestre = chiave_delle_finestre(
        config,
        dipendenze_numeriche(sorgente, FOLD),
        impronte,
        lettore_ifs.percorso_store,
        [corse.percorso(lettore.valid_time(inizio + n_ingresso - 1)) for inizio in coperte],
        stazioni,
    )
    cartella_finestre = cache / f"{args.blocco}_{chiave_finestre}"
    fasce = dict(
        zip(
            GRUPPI_STAZIONI,
            maschere_delle_fasce(stazioni.quota_m).sum(axis=1).tolist(),
            strict=True,
        )
    )
    print(
        f"prova D41 v1, blocco {args.blocco}: {len(inizi)} finestre con T0 alle 00 UTC e la corsa "
        f"IFS (T0 {t0[0]:%d/%m/%Y} - {t0[-1]:%d/%m/%Y}), {np.unique(blocchi).size} blocchi da "
        f"{args.giorni_per_blocco} giorni di T0 per gli intervalli jackknife-t"
        + (f"; fuori {scoperte} senza analisi IFS a ogni slot d'ingresso" if scoperte else "")
    )
    print(
        f"nuovo: {cartella / BEST_NAME} (epoca {metadati_nuovo.get('epoch')}, pesi "
        f"{metadati_nuovo.get('weights')}); versione con INCA: {sorgente.fold_dir(FOLD)} (epoca "
        f"{metadati_inca.get('epoch')}); IFS: {cartella_corse.name} al punto, quota della "
        f"griglia dall'orografia IFS {orografia['file']} (sha256 {orografia['sha256']}; "
        f"{orografia['parametro']}, corsa {orografia['corsa']}, messaggio GRIB sha256 "
        f"{orografia['sha256_messaggio']})"
    )
    print(
        f"ingressi: analisi IFS di {lettore_ifs.percorso_store.name} con la correzione "
        f"{'nessuna' if correzione is None else correzione.name}"
        + (
            ""
            if periodo_escluso is None
            else f" (stimata escludendo {periodo_escluso[0]} - {periodo_escluso[1]})"
        )
        + ", INCA e stazioni fino a T0"
        + ("; controllo con ingressi ERA5" if args.ingressi_era5 else "")
    )
    print(
        f"verita': {stazioni.ids.size} stazioni ARPAV nel riquadro ("
        + ", ".join(f"{gruppo} {numero}" for gruppo, numero in fasce.items())
        + f"), {VERITA_STAZIONI}; pixel INCA-v1 {quota_inca.shape[0]}x{quota_inca.shape[1]}; "
        f"cache {cartella_finestre}",
        flush=True,
    )

    contesto = Contesto(
        reti={"nuovo": rete_nuova, "versione_inca": rete_inca},
        dataset=dataset,
        stats=stats,
        bersagli=bersagli,
        n_ingresso=n_ingresso,
        n_uscita=n_uscita,
        inca=inca,
        ifs_pixel=ifs_pixel,
        ifs_stazioni=ifs_stazioni,
        stazioni=stazioni,
        quota_inca=quota_inca,
    )
    risultati: dict[str, list[dict[str, np.ndarray]]] = {nome: [] for nome in dataset}
    inizio_ciclo = time.perf_counter()
    calcolate = 0
    for posizione in range(len(inizi)):
        for nome in dataset:
            risultato, nuova = finestra_in_cache(contesto, cartella_finestre, posizione, nome)
            risultati[nome].append(risultato)
            calcolate += nuova
        if posizione == 0 or (posizione + 1) % 10 == 0 or posizione + 1 == len(inizi):
            print(
                f"  {posizione + 1}/{len(inizi)} finestre, {calcolate} previsioni calcolate ora "
                f"(le altre dalla cache), {time.perf_counter() - inizio_ciclo:.0f} s",
                flush=True,
            )

    valide = sum(bool(risultato["corsa_valida"]) for risultato in risultati["ifs"])
    if valide < len(inizi):
        print(f"{len(inizi) - valide} finestre con la corsa IFS non finita: fuori dai confronti")
    analisi = analizza(*somme_della_prova(risultati["ifs"], stazioni, colonne), blocchi)
    controllo = (
        controllo_era5(*somme_della_prova(risultati["era5"], stazioni, colonne), blocchi)
        if "era5" in risultati
        else None
    )
    vince, mancate = esito_d41(analisi["condizioni"], analisi["guardia"])
    riga = riga_esito(vince, mancate)
    if not args.test_unico:
        riga = f"PROVA A SECCO sul blocco {args.blocco}, non e' l'esito della regola: {riga}"
    contenuto = {
        "regola": "D41 v1, agent/DECISIONS.md (Plan v1, Clarifications)",
        "blocco": args.blocco,
        "test_unico": args.test_unico,
        "scritto_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "durata_s": round(time.perf_counter() - avvio, 1),
        "finestre": {
            "numero": len(inizi),
            "con_corsa_ifs_valida": valide,
            "fuori_senza_analisi_ifs": scoperte,
            "blocchi": int(np.unique(blocchi).size),
            "t0": [f"{istante:%Y-%m-%d %H}" for istante in t0],
        },
        "stazioni": {
            "verita": VERITA_STAZIONI,
            "numero": int(stazioni.ids.size),
            "per_fascia": fasce,
            "elenco": [
                {"id": codice, "nome": nome, "quota_m": quota, "km_dal_pixel": km}
                for codice, nome, quota, km in zip(
                    stazioni.ids.tolist(),
                    stazioni.nomi.tolist(),
                    stazioni.quota_m.tolist(),
                    stazioni.km.tolist(),
                    strict=True,
                )
            ],
        },
        "pixel": {"riquadro": list(quota_inca.shape), "per_scadenza": int(quota_inca.size)},
        "intervallo": {
            "metodo": "jackknife-t a blocchi (intervallo_variazione_relativa)",
            "giorni_per_blocco": args.giorni_per_blocco,
            "livello": LIVELLO,
        },
        "modelli": {
            "nuovo": {
                "cartella": str(cartella / BEST_NAME),
                "epoca": metadati_nuovo.get("epoch"),
                "val_1km": metadati_nuovo.get("val_1km"),
                "pesi": metadati_nuovo.get("weights"),
                "sha256": impronte["nuovo"],
            },
            "versione_inca": {
                "cartella": str(sorgente.fold_dir(FOLD)),
                "epoca": metadati_inca.get("epoch"),
                "sha256": impronte["versione_inca"],
            },
            "ifs": {
                "archivio": str(cartella_corse),
                "prodotto": "bilineare dal riquadro a 0,25 gradi; t2m con "
                f"{100 * GRADIENTE_TERMICO_K_PER_M:g} K/100 m dalla quota della griglia",
                "orografia": {"quota_della_griglia": "orografia IFS", **orografia},
            },
        },
        "ingressi": {
            "analisi_ifs": lettore_ifs.percorso_store.name,
            "correzione": None if correzione is None else correzione.name,
            "sha256_correzione": impronte["correzione"],
            "correzione_esclude": (
                None
                if periodo_escluso is None
                else [giorno.isoformat() for giorno in periodo_escluso]
            ),
            "controllo_era5": args.ingressi_era5,
        },
        "condizioni": [
            {"verita": verita, "rivale": rivale, **voce, "rispettata": condizione_rispettata(voce)}
            for (verita, rivale), voce in analisi["condizioni"].items()
        ],
        "esito": {"vince": vince, "condizioni_mancate": mancate, "riga": riga},
        "secondarie": analisi["secondarie"],
        "guardia": {"soglia": GUARDIA, "rispettata": analisi["guardia"]},
        "descrittive": {
            "per_giorno": analisi["per_giorno"],
            "fasce_stazioni": analisi["fasce"],
            "controllo_era5": controllo,
        },
        "provenienza": provenienza(config),
        "sha256_script": sha256_del_file(Path(__file__).resolve()),
    }
    concludi(
        esito, contenuto, analisi, controllo, args.giorni_per_blocco, una_volta=args.test_unico
    )


if __name__ == "__main__":
    with registra_esecuzione("valuta_corse_ifs", archivia_codice=True):
        try:
            main()
        except ValutazioneError as errore:
            raise SystemExit(f"prova non eseguita: {errore}") from errore
