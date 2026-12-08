"""Previsione operativa: ultime analisi IFS pubblicate come ingresso, uscita al punto scelto.

Prende le ultime `input_slots` analisi IFS a 6 ore consecutive dagli archivi (storico e
operativo), esegue il checkpoint e stampa la serie al punto con la temperatura riportata
alla quota reale (DEM Copernicus) e la neve fresca (SWE) attesa per giorno. Salva tabella e
provenienza in `datasets/previsioni/`, piu' i campi del riquadro del cerchio delle Dolomiti
(`<emissione>_<modello>_dolomiti.npz`) per la verifica di P contro ERA5. Gli ingressi IFS sono
corretti con lo scarto medio IFS - ERA5 per variabile, ora UTC e cella
(`scripts/stima_correzione_ifs.py`, todo 5.2); il campo `limiti` della provenienza riporta il MAE
di T sulle Dolomiti del modello in validazione, con questi ingressi e con ERA5
(`mae_dolomiti_in_validazione`). I modelli con `features.correzione_ifs_canali` (todo A26) li
ricevono invece grezzi, con accanto la correzione mensile della config e la provenienza 1, come
nella validazione dell'addestramento.

Con `--emissione` la finestra finisce all'analisi indicata (in P: le 00 UTC del giorno) e si
puo' calcolare anche in ritardo; se manca una sua analisi lo script si ferma, senza ripiego.
Una previsione gia' salvata per la stessa emissione e lo stesso modello non si sovrascrive
senza `--sovrascrivi`. I file si scrivono con nomi temporanei e si pubblicano rinominandoli, il
JSON per ultimo: senza un JSON valido che elenchi file presenti la previsione e' incompleta
(`controlla_archivi.previsione_completa`, lo stesso contratto del pianificatore) e il tentativo
dopo sposta i suoi file in `quarantena/`, senza cancellarli, e la ricalcola. Un file che c'e' ma
non si legge (OneDrive, antivirus) ferma invece la previsione, senza spostare nulla.

I modelli con ingressi da satellite li ricevono come in valutazione, con il codice
dell'addestramento: nuvole Meteosat dallo store di addestramento e poi da quello operativo
(`aggiorna_nuvole_meteosat.py`), neve MODIS/VIIRS dallo store di addestramento e da quello
operativo accanto (`scarica_neve_satellite.py --incrementale`) col ritardo di valutazione. Cio' che
manca resta mancante come in addestramento (nuvole a disponibilita' 0, neve a eta' 1): lo dicono
gli avvisi e la provenienza, per slot e per giorno. Scadenze e giorni vengono dalla config del
modello (20 slot = 5 giorni).

I modelli con l'innesto INCA (`features.include_inca`) leggono INCA sugli stessi istanti dagli
store di addestramento, aggiornati ogni giorno da `scarica_inca.py` (la v2 raccordata dove manca
la v1). Salvano anche i campi a 1 km del riquadro INCA (`<emissione>_<modello>_1km.npz`, in
centesimi interi, formato `VERSIONE_1KM`, riletti da `leggi_1km`) e, nella tabella, la serie
dalla cella a 1 km piu' vicina al punto, con t2m riportata alla quota reale. I modelli con la
griglia globale (`features.include_era5_globale`) la ricevono dalle analisi IFS a 2 gradi degli
stessi istanti (`Config.ifs_globale_path`, `scripts/costruisci_ifs_globale.py`); se ne manca una
lo script si ferma.

Uso:
    python scripts/previsione_operativa.py --config configs/h_6h_base.yaml
    python scripts/previsione_operativa.py --config configs/h_6h_base.yaml --emissione 2026-12-01T00
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import tempfile
import time
import zipfile
from collections import Counter
from collections.abc import Collection, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import torch
import xarray as xr

from dwf.config import Config
from dwf.credentials import load_env_file
from dwf.data.archivio_ifs import decodifica_campi_quota
from dwf.data.dataset import build_reader
from dwf.data.dem import assicura_tile
from dwf.data.era5_globale import LettoreEra5Globale
from dwf.data.features import (
    IMERG_VARIABLE,
    LAND_SEA_VARIABLE,
    NEVE_CANALI,
    NUVOLE_VARIABLE,
    STAZIONI_T2M,
    STAZIONI_TP,
    InputLayout,
    to_working_units,
    token_stazioni,
)
from dwf.data.finestra_ifs import (
    ORE_PER_SLOT,
    FinestraIncompleta,
    LettoreCorretto,
    LettoreFinestra,
    analisi_disponibili,
    imerg_per_istanti,
    ultima_finestra,
)
from dwf.data.inca import ORIGINE_SLOT, PASSO_SLOT, QUOTA_RIFERIMENTO_M
from dwf.data.ingressi_ifs import (
    campi_quota_della_config,
    correzione_ifs_per_variabili,
    correzione_mensile_del_modello,
)
from dwf.data.neve_satellite import SCALA_ETA_GIORNI, TERRA_MINIMA
from dwf.data.stazioni import PAUSA_SOSTITUZIONE_S, RAGGIO_TERRA_KM, TENTATIVI_SOSTITUZIONE
from dwf.data.stazioni_ingresso import (
    metadati_stazioni,
    stazioni_per_istanti,
    stazioni_punti_per_istanti,
    store_recente,
)
from dwf.data.topography import quota_in_metri
from dwf.neve24 import SLOT_PER_GIORNO, SOGLIE_MM, somme_24h
from dwf.neve_osservata import CorrezioneNeve, carica_correzione, probabilita_corrette, swe_corretta
from dwf.predict import Forecast, predict_window
from dwf.punto import (
    VIGO_DI_CADORE,
    correggi_t2m_per_quota,
    previsione_al_punto,
    quota_da_tile,
)
from dwf.registro import registra_esecuzione
from dwf.train import fold_dir, load_checkpoint
from dwf.valutazione_quota import cerchio_di_focus, metriche_da_somme

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Quando una previsione e' completa lo decide lo stesso contratto del pianificatore di P.
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.controlla_archivi import PrevisioneIlleggibile, previsione_completa  # noqa: E402

ARCHIVI = (
    PROJECT_ROOT / "datasets" / "operational_archive_storico",
    PROJECT_ROOT / "datasets" / "operational_archive",
)
# Campi in quota (u/v 850-700, q850) delle stesse analisi: `scarica_campi_quota_ifs.py`.
ARCHIVIO_QUOTA = PROJECT_ROOT / "datasets" / "operational_archive_quota"
CARTELLA_DEM = PROJECT_ROOT / "datasets" / "dem"
CARTELLA_USCITA = PROJECT_ROOT / "datasets" / "previsioni"
SUFFISSO_DOLOMITI = "_dolomiti.npz"
SUFFISSO_1KM = "_1km.npz"
# Campi a 1 km in interi da 0,01 (gradi, m/s): meta' dello spazio dei float32 e si comprimono
# meglio; -32768 dove manca il valore.
SCALA_1KM = 0.01
MANCANTE_1KM = -32768
# Interi rappresentabili fino a questo valore assoluto: oltre, il cast cambierebbe il segno.
INTERO_MASSIMO_1KM = 32767
# Somme di validazione di `valuta_per_quota.py` accanto al checkpoint, per ingressi: da li' il
# campo `limiti` della provenienza.
VALUTAZIONI_DI_VALIDAZIONE = {
    "ifs": "valutazione_quota_val_ifs.npz",
    "era5": "valutazione_quota_val.npz",
}
GRUPPO_DOLOMITI = "dolomiti/tutte"
# Versione del formato dei file a 1 km (chiave `versione`): quelli senza, fino al 05/12/2026,
# hanno lo stesso schema (`leggi_1km`).
VERSIONE_1KM = 1
# Le uscite si scrivono con questo suffisso e si rinominano solo a previsione intera (`pubblica`).
PARZIALE = ".parziale"
# Sottocartella dell'uscita per i file di previsioni incomplete o sostituite: non si cancellano.
QUARANTENA = "quarantena"
# Store operativo delle nuvole (`--store` di aggiorna_nuvole_meteosat.py), accanto a quello di
# addestramento della config, di cui continua l'asse finito l'11/08/2026.
STORE_NUVOLE_RECENTE = "msg_clm_recente.zarr"
# Store operativo delle stazioni (`aggiorna_stazioni_ingresso.py`), accanto a quello storico.
FUSO_LOCALE = ZoneInfo("Europe/Rome")
# Su 21 slot d'ingresso, 2 gia' mascherati: al piu' uno slot IMERG mancante in piu'.
IMERG_SLOT_MINIMI = 18
# Oltre questo ritardo dall'emissione la previsione e' in ritardo: per la regola del
# congelamento resta valida per P se i suoi ingressi erano archiviati.
RITARDO_MASSIMO = timedelta(hours=24)


def conta_slot_imerg(imerg: np.ndarray, mascherati: int) -> tuple[int, int]:
    """Slot IMERG con dati: (visti dalla rete, presenti nello store).

    La rete non vede gli ultimi `mascherati` slot anche se pubblicati (`predict_window`).
    """
    presenti = np.isfinite(imerg).any(axis=(1, 2))
    return int(presenti[: presenti.size - mascherati].sum()), int(presenti.sum())


def neve_corretta_al_punto(
    serie: dict[str, np.ndarray],
    nomi_soglie: dict[float, str],
    giorni_swe: np.ndarray,
    quota_m: float,
    correzione: CorrezioneNeve,
) -> dict[str, Any]:
    """Correzione A10 al punto: SWE di 24 h e probabilita' per soglia alle scadenze che chiudono
    le 24 h, riportate alla neve osservata con la fascia della quota reale."""
    chiusure = [(giorno + 1) * SLOT_PER_GIORNO - 1 for giorno in range(len(giorni_swe))]
    teste = {
        soglia: np.array([float(serie[nome][slot]) for slot in chiusure])
        for soglia, nome in nomi_soglie.items()
    }
    probabilita = probabilita_corrette(teste, quota_m, correzione) if len(teste) >= 2 else {}

    def arrotonda(valori: np.ndarray, cifre: int) -> list[float | None]:
        return [round(float(v), cifre) if np.isfinite(v) else None for v in np.asarray(valori)]

    return {
        "quota_m": round(float(quota_m), 1),
        "swe_24h_mm": arrotonda(swe_corretta(giorni_swe, quota_m, correzione), 2),
        "probabilita_24h": {
            f"{soglia:g}": arrotonda(valori, 3) for soglia, valori in probabilita.items()
        },
    }


def riepilogo_stazioni(
    campi: dict[str, np.ndarray], istanti: Sequence[datetime]
) -> tuple[dict[str, Any], list[str]]:
    """Celle con stazioni nell'ultimo slot e slot senza alcuna stazione, con gli avvisi."""
    temperatura = np.isfinite(campi[STAZIONI_T2M]).reshape(len(istanti), -1).sum(axis=1)
    pioggia = np.isfinite(campi[STAZIONI_TP]).reshape(len(istanti), -1).sum(axis=1)
    vuoti = [istante for istante, quante in zip(istanti, temperatura, strict=True) if not quante]
    riepilogo = {
        "celle_temperatura_ultimo_slot": int(temperatura[-1]),
        "celle_pioggia_ultimo_slot": int(pioggia[-1]),
        "slot_senza_stazioni": [f"{istante:%Y-%m-%dT%H:%MZ}" for istante in vuoti],
    }
    avvisi = []
    if vuoti:
        avvisi.append(
            f"nessuna stazione negli slot {', '.join(f'{i:%d/%m %H}' for i in vuoti)} UTC: "
            "aggiornare con scripts/aggiorna_stazioni_ingresso.py"
        )
    return riepilogo, avvisi


def copertura_delle_stazioni(recente: Path) -> dict[str, Any] | None:
    """L'esito dell'ultimo aggiornamento dello store recente delle stazioni (attributo `copertura`
    di `aggiorna_stazioni_ingresso.py`: per rete stazioni con dati, fallite, non tentate e valori
    negli ultimi slot); None se lo store manca o non lo registra."""
    if not recente.exists():
        return None
    with xr.open_zarr(recente, consolidated=True, chunks=None) as dati:
        testo = dati.attrs.get("copertura")
    return json.loads(testo) if testo else None


def avvisi_copertura(copertura: dict[str, Any] | None) -> list[str]:
    """Reti senza risposta o con stazioni senza dati nuovi nell'ultimo aggiornamento delle
    stazioni: la previsione gira lo stesso, coi valori gia' nello store."""
    if copertura is None:
        return []
    parti = []
    for rete, voce in copertura["reti"].items():
        if "errore" in voce:
            parti.append(f"{rete} senza risposta ({voce['errore']})")
        elif voce["fallite"] or voce["non_tentate"]:
            senza = len(voce["fallite"]) + len(voce["non_tentate"])
            parti.append(f"{rete} {senza} stazioni su {voce['stazioni']} senza dati nuovi")
    if not parti:
        return []
    return [f"aggiornamento delle stazioni del {copertura['aggiornato_utc']}: {'; '.join(parti)}"]


def mae_dolomiti_in_validazione(cartella: Path) -> dict[str, float] | None:
    """MAE di t2m sul cerchio delle Dolomiti (`dolomiti/tutte`, tutte le scadenze) nella
    validazione del modello, con ingressi IFS corretti ("ifs") ed ERA5 ("era5"): dalle somme che
    `valuta_per_quota.py` salva accanto al checkpoint (`cartella`), con le sue stesse metriche.
    None se una delle due manca o non si legge."""
    mae = {}
    for ingressi, nome in VALUTAZIONI_DI_VALIDAZIONE.items():
        try:
            with np.load(cartella / nome, allow_pickle=False) as salvate:
                gruppi = [str(gruppo) for gruppo in salvate["gruppi"]]
                metriche = metriche_da_somme(salvate["somme"].sum(axis=(0, 1)))
            mae[ingressi] = float(metriche["t2m_mae_c"][gruppi.index(GRUPPO_DOLOMITI)])
        except (OSError, KeyError, IndexError, ValueError, zipfile.BadZipFile):
            return None
    return mae if all(np.isfinite(valore) for valore in mae.values()) else None


def testo_dei_limiti(mae: dict[str, float] | None, *, correzione_accanto: bool = False) -> str:
    """Il campo `limiti` della provenienza, con i MAE di `mae_dolomiti_in_validazione`; con
    `correzione_accanto` per un modello che riceve la correzione mensile accanto agli ingressi."""
    if mae is None:
        validazione = "il MAE di T sulle Dolomiti in validazione non e' salvato col checkpoint"
    else:
        ifs, era5 = (f"{mae[chiave]:.2f}".replace(".", ",") for chiave in ("ifs", "era5"))
        validazione = (
            f"in validazione il MAE di T sulle Dolomiti resta {ifs} C contro {era5} C con "
            "ingressi ERA5"
        )
    correzione = (
        "La correzione accanto agli ingressi grezzi e' solo lo scarto medio IFS - ERA5 per cella, "
        "ora UTC e mese"
        if correzione_accanto
        else "La correzione toglie solo lo scarto medio IFS - ERA5"
    )
    return (
        f"{correzione}: {validazione}; neve SWE = "
        "probabilita' x quantita' x frazione attese; le probabilita' di neve fresca a 24 h oltre "
        "soglia, se presenti, vengono dalle teste per soglia."
    )


def inizi_24h(istanti_validi: Sequence[datetime]) -> list[datetime]:
    """Inizio di ogni somma di `somme_24h`: ogni slot accumula le 6 h che lo precedono."""
    return [
        istanti_validi[fine] - timedelta(hours=24)
        for fine in range(SLOT_PER_GIORNO - 1, len(istanti_validi), SLOT_PER_GIORNO)
    ]


def avvisi_ingressi(
    istanti: Sequence[datetime], disponibili: Collection[datetime], imerg_visti: int | None
) -> list[str]:
    """Ingressi peggiori del previsto, da segnalare: la previsione non cambia."""
    avvisi = []
    if imerg_visti is not None and imerg_visti < IMERG_SLOT_MINIMI:
        avvisi.append(
            f"IMERG visto dalla rete solo in {imerg_visti}/{len(istanti)} slot "
            f"(minimo {IMERG_SLOT_MINIMI})"
        )
    recente = max(disponibili)
    if istanti[-1] < recente:
        # `ultima_finestra` ripiega sulla finestra completa precedente senza dirlo.
        attesi = [recente - timedelta(hours=6 * passo) for passo in range(len(istanti))]
        mancanti = ", ".join(
            f"{istante:%d/%m %H}" for istante in reversed(attesi) if istante not in disponibili
        )
        avvisi.append(
            f"finestra IFS ferma alle {istanti[-1]:%d/%m %H} UTC, l'ultima analisi e' delle "
            f"{recente:%d/%m %H} UTC: mancano le analisi delle {mancanti} UTC"
        )
    return avvisi


def istante_emissione(testo: str) -> datetime:
    """`--emissione AAAA-MM-GGTHH`: istante UTC dell'ultima analisi della finestra."""
    try:
        istante = datetime.strptime(testo, "%Y-%m-%dT%H")
    except ValueError as errore:
        raise argparse.ArgumentTypeError(f"atteso AAAA-MM-GGTHH, non {testo!r}") from errore
    if istante.hour % ORE_PER_SLOT:
        raise argparse.ArgumentTypeError(
            f"analisi solo alle 00, 06, 12 e 18 UTC, non alle {istante:%H}"
        )
    return istante


def finestra_emissione(
    disponibili: Collection[datetime], n_slot: int, emissione: datetime
) -> list[datetime]:
    """Gli `n_slot` istanti a 6 ore che finiscono a `emissione`; se ne manca uno, errore."""
    istanti = [emissione - timedelta(hours=ORE_PER_SLOT * passo) for passo in range(n_slot)]
    mancanti = [istante for istante in reversed(istanti) if istante not in disponibili]
    if mancanti:
        elenco = ", ".join(f"{istante:%Y-%m-%d %H}" for istante in mancanti)
        raise FinestraIncompleta(
            f"emissione {emissione:%Y-%m-%d %H} UTC: mancano {len(mancanti)} analisi IFS su "
            f"{n_slot}, delle {elenco} UTC"
        )
    return istanti[::-1]


def parziale(percorso: Path) -> Path:
    """Il nome temporaneo, accanto a `percorso`, con cui lo si scrive prima di pubblicarlo."""
    return percorso.with_name(percorso.name + PARZIALE)


def file_della_previsione(base: Path) -> list[Path]:
    """File presenti della previsione di questa emissione e modello, definitivi e temporanei."""
    definitivi = [
        base.parent / f"{base.name}{suffisso}"
        for suffisso in (".csv", SUFFISSO_DOLOMITI, SUFFISSO_1KM, ".json")
    ]
    candidati = [*definitivi, *map(parziale, definitivi)]
    return [percorso for percorso in candidati if percorso.exists()]


def rinomina(sorgente: Path, destinazione: Path) -> None:
    """`os.replace`, ritentato finche' sincronizzazione o antivirus tengono aperto il file."""
    for tentativo in range(TENTATIVI_SOSTITUZIONE):
        try:
            os.replace(sorgente, destinazione)
            return
        except PermissionError:
            if tentativo == TENTATIVI_SOSTITUZIONE - 1:
                raise
            time.sleep(PAUSA_SOSTITUZIONE_S)


def metti_in_quarantena(base: Path, file: Sequence[Path]) -> Path:
    """Sposta i `file` della previsione in una cartella nuova sotto `QUARANTENA`, accanto."""
    radice = base.parent / QUARANTENA
    radice.mkdir(exist_ok=True)
    prefisso = f"{base.name}_{datetime.now(UTC):%Y%m%dT%H%M%SZ}_"
    cartella = Path(tempfile.mkdtemp(prefix=prefisso, dir=radice))
    for percorso in file:
        rinomina(percorso, cartella / percorso.name)
    return cartella


def controlla_uscita_libera(base: Path, sovrascrivi: bool) -> None:
    """Si ferma se la previsione di questa emissione e modello e' gia' salvata.

    Salvata vuol dire completa, con lo stesso contratto del pianificatore (`previsione_completa`).
    I file di una previsione incompleta vanno in quarantena e la previsione si ricalcola; un file
    che c'e' ma non si legge (`PrevisioneIlleggibile`) ferma tutto, senza spostare nulla.
    """
    presenti = file_della_previsione(base)
    try:
        completa = previsione_completa(base)
    except PrevisioneIlleggibile as errore:
        raise SystemExit(str(errore)) from None
    if completa and not sovrascrivi:
        salvati = [percorso for percorso in presenti if percorso.suffix != PARZIALE]
        raise SystemExit(
            f"previsione gia' salvata: {', '.join(map(str, salvati))}. Le previsioni di P non "
            "si ricalcolano in silenzio: --sovrascrivi solo per sostituirla di proposito"
        )
    if presenti and not completa:
        nomi = ", ".join(percorso.name for percorso in presenti)
        cartella = metti_in_quarantena(base, presenti)
        print(f"previsione {base.name} incompleta: {nomi} spostati in {cartella}, la si ricalcola")


def pubblica(base: Path, definitivi: Sequence[Path]) -> None:
    """Rinomina nei `definitivi`, nell'ordine, i loro temporanei gia' scritti (`parziale`).

    L'ultimo, il JSON, rende completa la previsione. I file di una previsione sostituita
    (`--sovrascrivi`) vanno prima in quarantena: un'interruzione lascia una previsione
    incompleta, mai un JSON valido accanto a file in parte nuovi.
    """
    vecchi = [percorso for percorso in file_della_previsione(base) if percorso.suffix != PARZIALE]
    if vecchi:
        print(f"previsione precedente spostata in {metti_in_quarantena(base, vecchi)}")
    for percorso in definitivi:
        rinomina(parziale(percorso), percorso)


def campi_emissione(emissione: datetime, calcolata: datetime) -> dict[str, str | bool]:
    """Provenienza: emissione (fine della finestra), momento del calcolo (UTC) e ritardo.

    `in_ritardo` vale per ogni previsione calcolata piu' di `RITARDO_MASSIMO` dopo
    l'emissione, con o senza `--emissione`.
    """
    ritardo = calcolata.astimezone(UTC).replace(tzinfo=None) - emissione
    return {
        "emissione_utc": f"{emissione:%Y-%m-%dT%H:%MZ}",
        "calcolata_utc": calcolata.isoformat(timespec="seconds"),
        "in_ritardo": ritardo > RITARDO_MASSIMO,
    }


def scadenze_ore(emissione: datetime, istanti_validi: Sequence[datetime]) -> list[int]:
    """Ore dall'emissione di ogni scadenza, dagli istanti previsti: valgono per ogni orizzonte."""
    return [int((valido - emissione).total_seconds() // 3600) for valido in istanti_validi]


def campi_delle_dolomiti(
    previsione: Forecast, centro_lat: float, centro_lon: float, raggio_gradi: float
) -> dict[str, np.ndarray]:
    """Campi della previsione nel riquadro del cerchio delle Dolomiti, per verificare P contro ERA5.

    Il cerchio e' quello dei gruppi `dolomiti/*` della valutazione (`cerchio_di_focus`): si
    salvano le celle del riquadro che lo contiene, con la maschera del cerchio e gli estremi del
    riquadro nella griglia intera (righe e colonne, semiaperti). Unita' di `Forecast`.
    """
    cerchio = cerchio_di_focus(
        previsione.latitudes, previsione.longitudes,
        center_lat=centro_lat, center_lon=centro_lon, radius_deg=raggio_gradi,
    )
    righe = np.flatnonzero(cerchio.any(axis=1))
    colonne = np.flatnonzero(cerchio.any(axis=0))
    estremi = (int(righe[0]), int(righe[-1]) + 1, int(colonne[0]), int(colonne[-1]) + 1)
    riquadro = (slice(*estremi[:2]), slice(*estremi[2:]))
    campi = {
        "t2m": previsione.t2m_mean,
        "t2m_std": previsione.t2m_std,
        "prob_precipitazione": previsione.precip_probability,
        "precipitazione_mm": previsione.precip_amount,
        "prob_neve": previsione.snow_probability,
        "nuvolosita_pct": previsione.tcc_percent,
        "u10": previsione.u10,
        "v10": previsione.v10,
        **{
            f"p_neve24_ge_{soglia:g}mm": valori
            for soglia, valori in (previsione.snow_threshold_probability or {}).items()
        },
    }
    return {
        "istanti_utc": np.array(
            [f"{istante:%Y-%m-%dT%H:%MZ}" for istante in previsione.valid_times]
        ),
        "latitudini": np.asarray(previsione.latitudes)[riquadro[0]],
        "longitudini": np.asarray(previsione.longitudes)[riquadro[1]],
        "riquadro": np.array(estremi),
        "cerchio": cerchio[riquadro],
        **{
            nome: np.asarray(valori)[(slice(None), *riquadro)]
            for nome, valori in campi.items()
            if valori is not None
        },
    }


def nuvole_in_esercizio(
    istanti: Sequence[datetime], archivi: Sequence[Path]
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """`nuvole_sat` degli istanti come in addestramento (NaN dove nessuno store li ha osservati)
    e, per slot, lo store da cui vengono e la quota di celle disponibili."""
    # Qui e non in testa: i modelli senza satellite non dipendono dai lettori in tempo reale.
    from dwf.data.nuvole_operative import fonte_degli_istanti, leggi_stato, nuvole_per_istanti

    campo, disponibile = nuvole_per_istanti(istanti, archivi)
    fonti = fonte_degli_istanti(istanti, [leggi_stato(Path(archivio)) for archivio in archivi])
    slot = [
        {
            "istante_utc": f"{istante:%Y-%m-%dT%H:%MZ}",
            "fonte": None if fonte is None else Path(archivi[fonte]).name,
            "osservato": fonte is not None,
            "frazione_celle_disponibili": round(float(disponibile[posizione].mean()), 4),
        }
        for posizione, (istante, fonte) in enumerate(zip(istanti, fonti, strict=True))
    ]
    return campo, slot


def neve_in_esercizio(
    store: Path, terra: np.ndarray, emissione: datetime, ritardo: int
) -> tuple[np.ndarray, dict[str, Any]]:
    """Canali `NEVE_CANALI` della finestra che finisce all'`emissione`, come in valutazione.

    Provenienza: per giorno letto lo store che lo ha (storico o operativo accanto), codice della
    fonte, granulo (dal manifest dello store), se ha osservazioni e la quota di terra con dati;
    per i canali la quota di terra con un giorno utile e l'eta' media in giorni
    (`SCALA_ETA_GIORNI` = nessun giorno utile).
    """
    import xarray as xr

    from dwf.data.neve_operativa import (
        canali_neve,
        giorni_letti,
        giorni_mancanti,
        percorso_operativo,
    )

    terra_utile = np.asarray(terra) >= TERRA_MINIMA
    letti = giorni_letti(emissione, ritardo)
    dettagli: dict[date, dict[str, Any]] = {}
    codici: dict[str, Any] = {}
    for percorso in (store, percorso_operativo(store)):
        if not percorso.exists():
            continue
        manifest = percorso.with_name(percorso.stem + "_manifest.json")
        granuli = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
        with xr.open_zarr(percorso, consolidated=True, chunks=None) as dati:
            codici[percorso.name] = dati.attrs.get("fonte")
            asse = dati.giorno.values.astype("datetime64[D]").tolist()
            posizioni = {giorno: indice for indice, giorno in enumerate(asse)}
            fonti = np.asarray(dati["fonte"].values)
            for giorno in letti:
                if giorno not in posizioni:
                    continue
                valori = np.asarray(dati["neve"].isel(giorno=posizioni[giorno]).values)
                dettagli[giorno] = {
                    "store": percorso.name,
                    "fonte": int(fonti[posizioni[giorno]]),
                    "granulo": (granuli.get(giorno.isoformat()) or {}).get("granulo"),
                    "frazione_terra_valida": round(
                        float(np.isfinite(valori)[terra_utile].mean()), 4
                    ),
                }
    with xr.open_zarr(store, consolidated=True, chunks=None) as neve:
        canali = canali_neve(neve, terra, emissione, ritardo)
        mancanti = giorni_mancanti(neve, emissione, ritardo)
    fuori = dict.fromkeys(("store", "fonte", "granulo", "frazione_terra_valida"))
    giorni = [
        {
            "giorno": giorno.isoformat(),
            **dettagli.get(giorno, fuori),
            "osservato": giorno not in mancanti,
            "motivo": mancanti.get(giorno),
        }
        for giorno in letti
    ]
    eta = canali[NEVE_CANALI.index("neve_sat_eta")][terra_utile]
    return canali, {
        "codici_fonte": codici,
        "ritardo_giorni": ritardo,
        "giorni": giorni,
        "frazione_terra_con_giorno_utile": round(float((eta < 1.0).mean()), 4),
        "eta_media_giorni": round(float(eta.mean()) * SCALA_ETA_GIORNI, 2),
    }


def ingressi_satellite(
    config: Config,
    input_layout: InputLayout,
    istanti: Sequence[datetime],
    statici: dict[str, np.ndarray],
) -> tuple[np.ndarray | None, np.ndarray | None, dict[str, Any]]:
    """Ingressi da satellite che il modello usa, per la finestra degli `istanti`.

    `nuvole_sat` da aggiungere alla finestra, canali della neve per `predict_window` e
    provenienza; None, e nessuno store aperto, per cio' che il modello non usa.
    """
    nuvole = neve = None
    provenienza: dict[str, Any] = {}
    if input_layout.include_nuvole_satellite:
        archivi = [config.nuvole_path, config.nuvole_path.with_name(STORE_NUVOLE_RECENTE)]
        nuvole, provenienza["nuvole"] = nuvole_in_esercizio(istanti, archivi)
    if input_layout.include_neve_satellite:
        neve, provenienza["neve"] = neve_in_esercizio(
            config.neve_path,
            statici[LAND_SEA_VARIABLE],
            istanti[-1],
            config.features.neve_ritardo_valutazione,
        )
    return nuvole, neve, provenienza


def avvisi_satellite(provenienza: dict[str, Any]) -> list[str]:
    """Ingressi da satellite mancanti: la rete li vede come in addestramento, ma va detto."""
    avvisi = []
    slot = provenienza.get("nuvole", [])
    mancanti = [voce["istante_utc"] for voce in slot if not voce["osservato"]]
    if mancanti:
        avvisi.append(
            f"nuvole Meteosat mancanti in {len(mancanti)}/{len(slot)} slot "
            f"({', '.join(mancanti)}): valore 0 e disponibilita' 0, come in addestramento"
        )
    neve = provenienza.get("neve")
    senza = [voce for voce in neve["giorni"] if not voce["osservato"]] if neve else []
    if senza:
        elenco = ", ".join(f"{voce['giorno']} ({voce['motivo']})" for voce in senza)
        avvisi.append(
            f"neve da satellite senza osservazioni in {len(senza)}/{len(neve['giorni'])} giorni "
            f"({elenco}): ne tiene conto l'eta' dei canali, come in addestramento"
        )
    return avvisi


def riepilogo_satellite(provenienza: dict[str, Any]) -> list[str]:
    """Una riga per ingresso da satellite usato dal modello."""
    righe = []
    if "nuvole" in provenienza:
        slot = provenienza["nuvole"]
        per_store = Counter(voce["fonte"] for voce in slot if voce["osservato"])
        righe.append(
            f"nuvole Meteosat: {sum(per_store.values())}/{len(slot)} slot osservati"
            + "".join(f", {numero} da {nome}" for nome, numero in sorted(per_store.items()))
        )
    if "neve" in provenienza:
        neve = provenienza["neve"]
        giorni = neve["giorni"]
        per_store = Counter(voce["store"] for voce in giorni if voce["osservato"])
        righe.append(
            f"neve da satellite: {sum(per_store.values())}/{len(giorni)} giorni osservati dal "
            f"{giorni[0]['giorno']} al {giorni[-1]['giorno']} (ritardo {neve['ritardo_giorni']})"
            + "".join(f", {numero} da {nome}" for nome, numero in sorted(per_store.items()))
            + f"; terra con un giorno utile {neve['frazione_terra_con_giorno_utile']:.0%}, "
            f"eta' media {neve['eta_media_giorni']} giorni"
        )
    return righe


def analisi_con_quota(
    config: Config,
    disponibili: dict[datetime, Path],
    archivio_quota: Path = ARCHIVIO_QUOTA,
) -> tuple[dict[datetime, Path], dict[datetime, Path], tuple[str, ...]]:
    """Analisi usabili, GRIB in quota per istante e campi in quota fra gli ingressi della config.

    Senza campi in quota restano le `disponibili` (lo stesso oggetto) e nessun GRIB in quota; con
    i campi, solo gli istanti che li hanno anche nell'archivio in quota.
    """
    campi = campi_quota_della_config(config)
    if not campi:
        return disponibili, {}, ()
    quota = analisi_disponibili([archivio_quota], campi)
    usabili = {istante: percorso for istante, percorso in disponibili.items() if istante in quota}
    return usabili, {istante: quota[istante] for istante in usabili}, campi


def campi_quota_per_istanti(
    quota: dict[datetime, Path],
    istanti: Sequence[datetime],
    campi: Sequence[str],
    latitudini: np.ndarray,
    longitudini: np.ndarray,
) -> dict[str, np.ndarray]:
    """I `campi` in quota degli istanti, (istante, lat, lon) in unita' di lavoro, per `aggiunti`."""
    pile: dict[str, list[np.ndarray]] = {nome: [] for nome in campi}
    for istante in istanti:
        decodificati = decodifica_campi_quota(
            quota[istante], latitudini, longitudini, np.datetime64(istante, "ns")
        )
        for nome in campi:
            valori = np.asarray(decodificati[nome], dtype=np.float32)
            pile[nome].append(to_working_units(nome, valori))
    return {nome: np.stack(valori) for nome, valori in pile.items()}


def avvisi_quota(
    istanti: Sequence[datetime], tutte: Collection[datetime], usabili: Collection[datetime]
) -> list[str]:
    """Analisi dopo la finestra senza i campi in quota: la finestra si ferma prima di loro."""
    senza = sorted(istante for istante in tutte if istante > istanti[-1] and istante not in usabili)
    if not senza:
        return []
    return [
        f"campi in quota assenti per le analisi delle {', '.join(f'{i:%d/%m %H}' for i in senza)} "
        f"UTC: finestra IFS ferma alle {istanti[-1]:%d/%m %H} UTC"
    ]


def campi_senza_correzione(correzione: Path, campi: Sequence[str]) -> list[str]:
    """I `campi` che il file della correzione non copre (tutti, se il file manca)."""
    if not correzione.is_file():
        return list(campi)
    with np.load(correzione) as dati:
        coperti = {str(nome) for nome in dati["variabili"]}
    return [nome for nome in campi if nome not in coperti]


def scarto_da_togliere(
    config: Config, campi_quota: Sequence[str], scelta: Path | None, senza: bool
) -> Path | None:
    """Lo scarto medio IFS - ERA5 da togliere alle analisi: `scelta` (--correzione) o quello della
    config, `_quota` accanto con campi in quota; None con `senza` (--senza-correzione) o se la
    rifinitura della config dichiara ingressi senza correzione. I modelli con la correzione mensile
    accanto ricevono le analisi grezze: per loro None, e le due opzioni non si applicano."""
    if config.features.correzione_ifs_canali:
        if scelta is not None or senza:
            raise SystemExit(
                "il modello riceve le analisi IFS grezze con la correzione mensile accanto "
                "(features.correzione_ifs_canali): --correzione e --senza-correzione non si "
                "applicano"
            )
        return None
    if senza:
        return None
    return scelta or correzione_ifs_per_variabili(config.ifs_correction_path, campi_quota)


def slot_era5(istante: datetime) -> int:
    """Slot di `istante` sull'asse degli store di addestramento (0 = 2002-01-01 00 UTC)."""
    return int((np.datetime64(istante, "ns") - ORIGINE_SLOT) // PASSO_SLOT)


class LettoreConInca:
    """La finestra operativa con INCA sugli stessi istanti, per i modelli con l'innesto.

    INCA viene dal lettore di addestramento della config, che ha lo stesso asse degli slot:
    lo slot `start` della finestra e' lo slot `primo_slot + start` degli store.
    """

    def __init__(self, lettore: Any, addestramento: Any, primo_slot: int) -> None:
        self._lettore = lettore
        self._addestramento = addestramento
        self._primo_slot = primo_slot

    def __getattr__(self, nome: str) -> Any:
        return getattr(self._lettore, nome)

    def inca(self, start: int, length: int, variabili: Sequence[str]) -> dict[str, np.ndarray]:
        return self._addestramento.inca(self._primo_slot + start, length, variabili)

    @property
    def statici_inca(self) -> np.ndarray:
        return self._addestramento.statici_inca


class LettoreConGlobale:
    """La finestra operativa con i campi globali a 2 gradi delle analisi IFS sugli stessi istanti,
    per i modelli con la griglia globale: dallo store IFS globale
    (`scripts/costruisci_ifs_globale.py`), sull'asse degli slot degli store di addestramento.
    """

    def __init__(self, lettore: Any, globale: Any, primo_slot: int) -> None:
        self._lettore = lettore
        self._globale = globale
        self._primo_slot = primo_slot

    def __getattr__(self, nome: str) -> Any:
        return getattr(self._lettore, nome)

    def campi_globali(self, start: int, length: int) -> dict[str, np.ndarray]:
        return self._globale.finestra(self._primo_slot + start, length)

    @property
    def riquadro_globale(self) -> np.ndarray:
        return self._globale.riquadro


def coordinate_1km(lettore: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Latitudine, longitudine e quota INCA `(y, x)` dei pixel a 1 km del lettore di training."""
    righe, colonne, _ = lettore.geometria_inca
    latitudini, longitudini = lettore.latitudes, lettore.longitudes
    passo = float(latitudini[0] - latitudini[1])
    return (
        float(latitudini[0]) - righe.astype(np.float64) * passo,
        float(longitudini[0]) + colonne.astype(np.float64) * passo,
        lettore.statici_inca[0] * 1000.0 + QUOTA_RIFERIMENTO_M,
    )


def serie_al_pixel(
    campi_fini: dict[str, tuple[np.ndarray, np.ndarray]],
    lettore: Any,
    lat: float,
    lon: float,
    quota_reale: float,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Serie dalla cella a 1 km piu' vicina: t2m alla quota reale, td2m e vento alla cella."""
    lat_pixel, lon_pixel, quota_pixel = coordinate_1km(lettore)
    distanze = RAGGIO_TERRA_KM * np.hypot(
        np.radians(lat_pixel - lat),
        np.radians(lon_pixel - lon) * np.cos(np.radians((lat_pixel + lat) / 2.0)),
    )
    y, x = np.unravel_index(int(np.argmin(distanze)), distanze.shape)
    media, sigma = campi_fini["t2m"]
    serie = {
        "t2m_1km": correggi_t2m_per_quota(media[:, y, x], float(quota_pixel[y, x]), quota_reale),
        "t2m_1km_std": sigma[:, y, x],
    }
    if "td2m" in campi_fini:
        serie["td2m_1km"] = campi_fini["td2m"][0][:, y, x]
    if "u10" in campi_fini and "v10" in campi_fini:
        u, v = campi_fini["u10"][0][:, y, x], campi_fini["v10"][0][:, y, x]
        serie["vento_1km_ms"] = np.hypot(u, v)
        serie["vento_1km_da_gradi"] = np.mod(np.degrees(np.arctan2(-u, -v)), 360.0)
    punto = {
        "pixel_y_x": [int(y), int(x)],
        "distanza_km": round(float(distanze[y, x]), 3),
        "quota_pixel_m": round(float(quota_pixel[y, x]), 1),
    }
    return punto, serie


def centesimi_1km(valori: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    """`valori` in interi da `SCALA_1KM` e quanti ne sono diventati `MANCANTE_1KM`.

    Mancano i non finiti e, contati a parte, quelli oltre +-`INTERO_MASSIMO_1KM` (fuori scala):
    il cast diretto rovescerebbe un valore fuori scala in uno valido di segno opposto.
    """
    finiti = np.isfinite(valori)
    interi = np.round(np.where(finiti, valori, 0.0) / SCALA_1KM)
    validi = finiti & (np.abs(interi) <= INTERO_MASSIMO_1KM)
    conteggi = {"non_finiti": int((~finiti).sum()), "fuori_scala": int((finiti & ~validi).sum())}
    return np.where(validi, interi, MANCANTE_1KM).astype(np.int16), conteggi


def campi_1km(
    campi_fini: dict[str, tuple[np.ndarray, np.ndarray]], lettore: Any
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, int]]]:
    """Medie a 1 km per variabile e deviazione di t2m in interi da `SCALA_1KM`, con i pixel, e
    per campo i valori salvati come mancanti (`centesimi_1km`)."""
    valori = {nome: media for nome, (media, _) in campi_fini.items()}
    valori["t2m_std"] = campi_fini["t2m"][1]
    uscita: dict[str, np.ndarray] = {}
    mancanti: dict[str, dict[str, int]] = {}
    for nome, campo in valori.items():
        uscita[nome], mancanti[nome] = centesimi_1km(campo)
    lat_pixel, lon_pixel, quota_pixel = coordinate_1km(lettore)
    uscita.update(
        lat=lat_pixel.astype(np.float32),
        lon=lon_pixel.astype(np.float32),
        quota_m=quota_pixel.astype(np.float32),
        scala=np.float32(SCALA_1KM),
        mancante=np.int16(MANCANTE_1KM),
        versione=np.int16(VERSIONE_1KM),
    )
    return uscita, mancanti


def leggi_1km(percorso: Path) -> dict[str, np.ndarray]:
    """I campi di un file a 1 km (`campi_1km`) in float32, NaN dove mancano, con `lat`, `lon` e
    `quota_m`. Un file senza `versione` e' di prima del 05/12/2026, con lo stesso schema."""
    with np.load(percorso) as dati:
        valori = {nome: dati[nome] for nome in dati.files}
    versione = int(valori.pop("versione", 0))
    if versione not in (0, VERSIONE_1KM):
        raise ValueError(
            f"{percorso.name}: formato a 1 km versione {versione}, atteso {VERSIONE_1KM}"
        )
    scala, mancante = float(valori.pop("scala")), int(valori.pop("mancante"))
    return {
        nome: interi
        if nome in ("lat", "lon", "quota_m")
        else np.where(interi == mancante, np.nan, interi * scala).astype(np.float32)
        for nome, interi in valori.items()
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=94)
    parser.add_argument("--lat", type=float, default=VIGO_DI_CADORE[0])
    parser.add_argument("--lon", type=float, default=VIGO_DI_CADORE[1])
    parser.add_argument("--nome-punto", default="Vigo di Cadore")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--env-file", type=Path, default=PROJECT_ROOT / ".env")
    parser.add_argument(
        "--correzione", type=Path, default=None, help="al posto di quella della config"
    )
    parser.add_argument("--senza-correzione", action="store_true")
    parser.add_argument(
        "--correzione-neve", type=Path, default=None,
        help="correzione A10 (json di stima_correzione_neve.py): aggiunge SWE e probabilita' di "
        "neve riportate all'osservato per la quota reale; i valori del modello restano",
    )
    parser.add_argument(
        "--emissione",
        type=istante_emissione,
        help="AAAA-MM-GGTHH: ultima analisi della finestra, UTC (default: la piu' recente)",
    )
    parser.add_argument(
        "--sovrascrivi", action="store_true", help="sostituisce una previsione gia' salvata"
    )
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    load_env_file(args.env_file)
    adesso = datetime.now(UTC)

    quota_reale = quota_da_tile(assicura_tile(args.lat, args.lon, CARTELLA_DEM), args.lat, args.lon)
    config = Config.load(args.config, project_root=PROJECT_ROOT)
    n_ingresso = config.windows.input_slots
    tutte = analisi_disponibili(ARCHIVI)
    # Con campi in quota fra gli ingressi servono anche i loro GRIB, dall'archivio a parte.
    disponibili, grib_quota, campi_quota = analisi_con_quota(config, tutte)
    if args.emissione is None:
        istanti = ultima_finestra(disponibili, n_ingresso)
    else:
        try:
            istanti = finestra_emissione(disponibili, n_ingresso, args.emissione)
        except FinestraIncompleta as errore:
            attesi = [
                args.emissione - timedelta(hours=ORE_PER_SLOT * passo)
                for passo in range(n_ingresso)
            ]
            senza = [
                istante for istante in attesi if istante in tutte and istante not in disponibili
            ]
            nota = (
                f"; {len(senza)} di queste sono archiviate senza i campi in quota "
                "(scripts/scarica_campi_quota_ifs.py --incrementale)"
                if senza
                else ""
            )
            raise SystemExit(
                f"{errore}{nota}. Recuperarle (scripts/controlla_archivi.py) e rilanciare"
            ) from None
    # None se la rifinitura della config dichiara ingressi IFS senza correzione o se il modello li
    # riceve grezzi con la correzione mensile accanto; con campi in quota quella `_quota` accanto.
    correzione = scarto_da_togliere(config, campi_quota, args.correzione, args.senza_correzione)
    if correzione is not None and campi_quota:
        scoperti = campi_senza_correzione(correzione, campi_quota)
        if scoperti:
            raise SystemExit(
                f"la correzione {correzione} manca o non copre i campi in quota {scoperti}: "
                "stimarla con scripts/stima_correzione_ifs.py --quota, oppure --correzione o "
                "--senza-correzione"
            )
    ultimo = istanti[-1]
    base = CARTELLA_USCITA / f"{ultimo:%Y%m%d%H}_{config.paths.models_subdir}"
    controlla_uscita_libera(base, args.sovrascrivi)
    network, stats, input_layout, output_layout = load_checkpoint(config, args.fold)
    statici = build_reader(config, input_layout)
    escluse = config.features.exclude_input_variables
    correzione_mensile = correzione_mensile_del_modello(
        config,
        [nome for nome in input_layout.dynamic_variables if nome not in escluse],
        statici.shape,
    )

    aggiunti: dict[str, np.ndarray] = {}
    imerg_visti = imerg_presenti = None
    mascherati = config.features.imerg_mascherati_valutazione
    if input_layout.include_imerg:
        # Gli slot non ancora pubblicati restano NaN: la rete li vede come non disponibili.
        aggiunti[IMERG_VARIABLE] = imerg_per_istanti(config.imerg_path, istanti)
        imerg_visti, imerg_presenti = conta_slot_imerg(aggiunti[IMERG_VARIABLE], mascherati)
    nuvole, neve_satellite, satellite = ingressi_satellite(
        config, input_layout, istanti, statici.static
    )
    if nuvole is not None:
        aggiunti[NUVOLE_VARIABLE] = nuvole
    if campi_quota:
        aggiunti.update(
            campi_quota_per_istanti(
                grib_quota, istanti, campi_quota, statici.latitudes, statici.longitudes
            )
        )
    stazioni: dict[str, Any] | None = None
    avvisi_delle_stazioni: list[str] = []
    if input_layout.include_stazioni:
        archivi_stazioni = [config.stazioni_path, store_recente(config.stazioni_path)]
        campi_stazioni = stazioni_per_istanti(
            istanti, archivi_stazioni, (statici.latitudes.size, statici.longitudes.size)
        )
        aggiunti.update(campi_stazioni)
        stazioni, avvisi_delle_stazioni = riepilogo_stazioni(campi_stazioni, istanti)
        stazioni["store"] = [str(percorso) for percorso in archivi_stazioni]
    token_punti = None
    if input_layout.include_stazioni_puntuali:
        archivi_stazioni = [
            config.stazioni_punti_path, store_recente(config.stazioni_punti_path)
        ]
        valori_punti, elenco_punti = stazioni_punti_per_istanti(istanti, archivi_stazioni)
        token_punti = token_stazioni(
            valori_punti[STAZIONI_T2M],
            valori_punti[STAZIONI_TP],
            metadati_stazioni(elenco_punti, statici.latitudes, statici.longitudes),
            stats,
        )
        stazioni, avvisi_delle_stazioni = riepilogo_stazioni(valori_punti, istanti)
        stazioni["store"] = [str(percorso) for percorso in archivi_stazioni]
    if stazioni is not None:
        # L'ultimo aggiornamento dello store recente: reti senza risposta, stazioni senza dati.
        stazioni["copertura"] = copertura_delle_stazioni(Path(stazioni["store"][1]))
        avvisi_delle_stazioni += avvisi_copertura(stazioni["copertura"])
    # Con --emissione la finestra e' quella chiesta: nessun ripiego da segnalare.
    avvisi = avvisi_ingressi(istanti, istanti if args.emissione else disponibili, imerg_visti)
    if campi_quota and not args.emissione:
        avvisi += avvisi_quota(istanti, tutte, disponibili)
    avvisi += avvisi_satellite(satellite)
    avvisi += avvisi_delle_stazioni
    lettore = LettoreFinestra.da_analisi(
        disponibili,
        istanti,
        [nome for nome in input_layout.dynamic_variables if nome not in campi_quota],
        statici.static,
        statici.latitudes,
        statici.longitudes,
        escluse_dagli_ingressi=config.features.exclude_input_variables,
        aggiunti=aggiunti,
    )
    impronta_correzione = None
    if correzione is not None:
        impronta_correzione = hashlib.sha256(correzione.read_bytes()).hexdigest()
        lettore = LettoreCorretto(lettore, correzione)
    corretto = correzione is not None
    impronta_mensile = None
    if correzione_mensile is not None:
        with config.correzione_ifs_mensile_path.open("rb") as file:
            impronta_mensile = hashlib.file_digest(file, "sha256").hexdigest()
    inca: dict[str, Any] | None = None
    if input_layout.include_inca:
        primo_slot = slot_era5(istanti[0])
        lettore = LettoreConInca(lettore, statici, primo_slot)
        t2m_inca = statici.inca(primo_slot, n_ingresso, ("t2m",))["t2m"]
        presenti = np.isfinite(t2m_inca).any(axis=(1, 2))
        inca = {"slot_presenti": int(presenti.sum()), "slot_attesi": n_ingresso}
        if not presenti.all():
            avvisi.append(
                f"INCA presente solo in {int(presenti.sum())}/{n_ingresso} slot d'ingresso: "
                "le uscite a 1 km partono da un'ancora incompleta"
            )
    griglia_globale: dict[str, Any] | None = None
    if input_layout.include_era5_globale:
        primo_slot = slot_era5(istanti[0])
        globale = LettoreEra5Globale(
            config.ifs_globale_path, tempi_regionali=statici.lettore_globale.tempi
        )
        if globale.inizi_non_scritti([primo_slot], n_ingresso):
            raise SystemExit(
                f"analisi IFS globali a 2 gradi assenti in {config.ifs_globale_path} per qualche "
                f"istante dal {istanti[0]:%Y-%m-%dT%H} al {istanti[-1]:%Y-%m-%dT%H}: scriverle con "
                f"scripts/costruisci_ifs_globale.py --da {istanti[0]:%Y-%m-%dT%H} "
                f"--fino {istanti[-1]:%Y-%m-%dT%H} e rilanciare"
            )
        lettore = LettoreConGlobale(lettore, globale, primo_slot)
        griglia_globale = {"store": str(config.ifs_globale_path), "slot": n_ingresso}
    previsione = predict_window(
        config,
        network,
        input_layout,
        output_layout,
        stats,
        lettore,
        start=0,
        neve_satellite=neve_satellite,
        stazioni=token_punti,
        ingressi_ifs=True,
        correzione_ifs=correzione_mensile,
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        frazione_neve = np.where(
            previsione.precip_probability > 0,
            previsione.snow_probability / previsione.precip_probability,
            0.0,
        )
    campi = {
        "t2m": previsione.t2m_mean,
        "t2m_std": previsione.t2m_std,
        "prob_precipitazione": previsione.precip_probability,
        "precipitazione_mm": previsione.precip_amount,
        "prob_neve": previsione.snow_probability,
        "neve_swe_mm": previsione.precip_amount * frazione_neve,
    }
    for nome, valori in (
        ("nuvolosita_pct", previsione.tcc_percent),
        ("u10", previsione.u10),
        ("v10", previsione.v10),
    ):
        if valori is not None:
            campi[nome] = valori
    nomi_soglie = {}
    for soglia, valori in (previsione.snow_threshold_probability or {}).items():
        nomi_soglie[soglia] = f"p_neve24_ge_{soglia:g}mm"
        campi[nomi_soglie[soglia]] = valori
    serie = previsione_al_punto(
        campi,
        previsione.latitudes,
        previsione.longitudes,
        quota_in_metri(statici.static["z"]),
        args.lat,
        args.lon,
        quota_reale,
    )
    # Velocita' e direzione dalle componenti gia' interpolate: interpolare la direzione
    # come angolo sbaglierebbe attorno ai 360 gradi.
    if "u10" in serie and "v10" in serie:
        serie["vento_ms"] = np.hypot(serie["u10"], serie["v10"])
        serie["vento_da_gradi"] = np.mod(
            np.degrees(np.arctan2(-serie["u10"], -serie["v10"])), 360.0
        )
    extra = [nome for nome in ("nuvolosita_pct", "vento_ms", "vento_da_gradi") if nome in serie]
    punto_1km: dict[str, Any] | None = None
    colonne_1km: list[str] = []
    if previsione.campi_fini is not None:
        punto_1km, serie_1km = serie_al_pixel(
            previsione.campi_fini, statici, args.lat, args.lon, quota_reale
        )
        serie.update(serie_1km)
        colonne_1km = list(serie_1km)
    tempi = campi_emissione(ultimo, adesso)
    ritardo_ore = (adesso.replace(tzinfo=None) - ultimo).total_seconds() / 3600
    # Con --emissione l'eta' si misura all'emissione, dove la finestra finisce: zero.
    eta_ore = 0.0 if args.emissione else ritardo_ore
    quando = (
        f"emissione chiesta, calcolata {ritardo_ore:.1f} h dopo"
        if args.emissione
        else f"{ritardo_ore:.1f} h fa"
    ) + (", in ritardo" if tempi["in_ritardo"] else "")
    trattamento = (
        "grezzi, con la correzione mensile verso ERA5 accanto"
        if correzione_mensile is not None
        else f"{'corretti' if corretto else 'NON corretti'} verso ERA5"
    )
    print(
        f"{config.paths.models_subdir} | {args.nome_punto} {args.lat:.4f} N {args.lon:.4f} E | "
        f"quota reale {quota_reale:.0f} m, griglia {float(serie['quota_griglia_m']):.0f} m\n"
        f"ultima analisi IFS {ultimo:%Y-%m-%d %H:%M} UTC ({quando}), "
        f"ingressi {istanti[0]:%d/%m %H} - {ultimo:%d/%m %H} UTC, {trattamento}"
        + (
            f"; IMERG visto dalla rete in {imerg_visti}/{n_ingresso} slot "
            f"({imerg_presenti} presenti nello store, ultimi {mascherati} mascherati)"
            if input_layout.include_imerg
            else ""
        )
    )
    if impronta_correzione is not None:
        print(f"correzione verso ERA5: {correzione} (sha256 {impronta_correzione[:12]})")
    if impronta_mensile is not None:
        print(
            f"correzione mensile accanto agli ingressi: {config.correzione_ifs_mensile_path} "
            f"(sha256 {impronta_mensile[:12]})"
        )
    if campi_quota:
        print(f"campi in quota {', '.join(campi_quota)} da {ARCHIVIO_QUOTA}")
    if stazioni is not None:
        print(
            "stazioni nell'ultimo slot: temperatura in "
            f"{stazioni['celle_temperatura_ultimo_slot']} celle, "
            f"pioggia in {stazioni['celle_pioggia_ultimo_slot']}"
        )
    for riga in riepilogo_satellite(satellite):
        print(riga)
    for avviso in avvisi:
        print(f"ATTENZIONE: {avviso}")
    print(
        "valida (ora locale)    T C  +-   p(prec)  prec mm  p(neve)  neve SWE mm"
        + ("  nuvole %  vento m/s  da gradi" if extra else "")
    )
    righe = []
    ore = scadenze_ore(previsione.init_time, previsione.valid_times)
    for passo, valido in enumerate(previsione.valid_times):
        locale = valido.replace(tzinfo=UTC).astimezone(FUSO_LOCALE)
        riga = {
            "valida_utc": f"{valido:%Y-%m-%dT%H:%MZ}",
            "valida_locale": locale.isoformat(timespec="minutes"),
            "scadenza_h": ore[passo],
            **{
                nome: round(float(serie[nome][passo]), 3)
                for nome in (
                    "t2m",
                    "t2m_std",
                    "prob_precipitazione",
                    "precipitazione_mm",
                    "prob_neve",
                    "neve_swe_mm",
                    *extra,
                    *nomi_soglie.values(),
                    *colonne_1km,
                )
            },
        }
        righe.append(riga)
        print(
            f"{locale:%a %d/%m %H:%M}   {riga['t2m']:6.1f} {riga['t2m_std']:4.1f} "
            f"{riga['prob_precipitazione']:8.2f} {riga['precipitazione_mm']:8.1f} "
            f"{riga['prob_neve']:8.2f} {riga['neve_swe_mm']:12.1f}"
            + "".join(
                f" {riga[nome]:10.1f}" if nome == "vento_ms" else f" {riga[nome]:9.0f}"
                for nome in extra
            )
        )
    if punto_1km is not None:
        print(
            f"a 1 km, dalla cella a {punto_1km['distanza_km']:.2f} km dal punto "
            f"({punto_1km['quota_pixel_m']:.0f} m; T riportata a {quota_reale:.0f} m):"
        )
        print("valida (ora locale)    T C  +-   Td C  vento m/s  da gradi")
        for passo, riga in enumerate(righe):
            locale = previsione.valid_times[passo].replace(tzinfo=UTC).astimezone(FUSO_LOCALE)
            print(
                f"{locale:%a %d/%m %H:%M}   {riga['t2m_1km']:6.1f} {riga['t2m_1km_std']:4.1f} "
                f"{riga.get('td2m_1km', float('nan')):6.1f} "
                f"{riga.get('vento_1km_ms', float('nan')):10.1f} "
                f"{riga.get('vento_1km_da_gradi', float('nan')):9.0f}"
            )
    giorni = somme_24h(serie["neve_swe_mm"])
    inizi = inizi_24h(previsione.valid_times)
    print("neve fresca attesa (SWE) per 24 h:")
    for giorno, valore in enumerate(giorni):
        soglie = ", ".join(
            f">= {soglia:.0f} mm: {'si' if valore >= soglia else 'no'}" for soglia in SOGLIE_MM
        )
        # La testa per soglia alla scadenza che chiude le 24 h.
        ultimo_slot = (giorno + 1) * SLOT_PER_GIORNO - 1
        probabilita = ", ".join(
            f"p(>= {soglia:g} mm) {float(serie[nome][ultimo_slot]):.2f}"
            for soglia, nome in nomi_soglie.items()
        )
        print(
            f"  dalle {inizi[giorno]:%d/%m %H} UTC +24 h: {valore:.1f} mm ({soglie})"
            + (f"; probabilita' (riferimento ERA5): {probabilita}" if probabilita else "")
        )
    neve_corretta = None
    if args.correzione_neve is not None:
        neve_corretta = neve_corretta_al_punto(
            serie, nomi_soglie, np.asarray(giorni), quota_reale,
            carica_correzione(args.correzione_neve),
        )
        neve_corretta["correzione"] = str(args.correzione_neve)
        neve_corretta["sha256"] = hashlib.sha256(args.correzione_neve.read_bytes()).hexdigest()
        print(f"neve riportata all'osservato a {quota_reale:.0f} m (A10):")
        for giorno, valore in enumerate(neve_corretta["swe_24h_mm"]):
            probabilita = ", ".join(
                f"p(>= {soglia} mm) {valori[giorno] if valori[giorno] is not None else 'n.d.'}"
                for soglia, valori in neve_corretta["probabilita_24h"].items()
            )
            print(f"  dalle {inizi[giorno]:%d/%m %H} UTC +24 h: {valore} mm; {probabilita}")

    CARTELLA_USCITA.mkdir(parents=True, exist_ok=True)
    tabella = base.with_suffix(".csv")
    with parziale(tabella).open("w", newline="", encoding="utf-8") as file:
        scrittore = csv.DictWriter(file, fieldnames=list(righe[0]))
        scrittore.writeheader()
        scrittore.writerows(righe)
    pesi = config.training.spatial_weighting
    dolomiti = campi_delle_dolomiti(
        previsione, pesi.focus_lat, pesi.focus_lon, pesi.focus_radius_deg
    )
    percorso_dolomiti = base.parent / f"{base.name}{SUFFISSO_DOLOMITI}"
    # Su file aperto: dato il nome, numpy aggiungerebbe .npz al temporaneo.
    with parziale(percorso_dolomiti).open("wb") as file:
        np.savez_compressed(file, **dolomiti)
    definitivi = [tabella, percorso_dolomiti]
    uscite_1km: dict[str, Any] | None = None
    if previsione.campi_fini is not None and punto_1km is not None:
        percorso_1km = base.parent / f"{base.name}{SUFFISSO_1KM}"
        interi_1km, mancanti_1km = campi_1km(previsione.campi_fini, statici)
        with parziale(percorso_1km).open("wb") as file:
            np.savez_compressed(file, **interi_1km)
        definitivi.append(percorso_1km)
        fuori_scala = [
            f"{nome} {conteggi['fuori_scala']}"
            for nome, conteggi in mancanti_1km.items()
            if conteggi["fuori_scala"]
        ]
        if fuori_scala:
            avvisi.append(
                f"valori a 1 km oltre +-{INTERO_MASSIMO_1KM * SCALA_1KM:g} salvati come mancanti "
                f"(celle per campo: {', '.join(fuori_scala)})"
            )
            print(f"ATTENZIONE: {avvisi[-1]}")
        uscite_1km = {
            "file": percorso_1km.name,
            "variabili": [*previsione.campi_fini, "t2m_std"],
            "scala": SCALA_1KM,
            "mancante": MANCANTE_1KM,
            # Per campo, quanti valori sono salvati come `mancante`: non finiti o fuori scala.
            "valori_mancanti": mancanti_1km,
            "punto": punto_1km,
            "nota": "colonne *_1km della tabella dalla cella piu' vicina al punto: t2m riportata "
            "alla quota reale col gradiente di dwf.punto, td2m e vento alla quota della cella",
        }
    provenienza = {
        "emessa_utc": adesso.isoformat(timespec="seconds"),
        **tempi,
        "modello": config.paths.models_subdir,
        "checkpoint": str(fold_dir(config, args.fold)),
        "punto": {
            "nome": args.nome_punto,
            "lat": args.lat,
            "lon": args.lon,
            "quota_reale_m": quota_reale,
            "quota_griglia_m": float(serie["quota_griglia_m"]),
        },
        "ingressi": {
            "fonte": "analisi ECMWF IFS (step 0), open data ECMWF e mirror AWS gestito da ECMWF",
            "istanti_utc": [f"{istante:%Y-%m-%dT%H:%MZ}" for istante in istanti],
            "eta_ultima_analisi_ore": round(eta_ore, 2),
            "correzione_verso_era5": str(correzione) if corretto else False,
            "correzione_sha256": impronta_correzione,
            **(
                {
                    "correzione_accanto": {
                        "file": str(config.correzione_ifs_mensile_path),
                        "sha256": impronta_mensile,
                        "provenienza": 1,
                    }
                }
                if correzione_mensile is not None
                else {}
            ),
            "escluse": list(config.features.exclude_input_variables),
            # Slot con dati nello store, prima del mascheramento degli ultimi.
            "imerg_slot_presenti": imerg_presenti,
            "imerg_slot_visti_dalla_rete": imerg_visti,
            **({"satellite": satellite} if satellite else {}),
            **(
                {"campi_quota": {"campi": list(campi_quota), "archivio": str(ARCHIVIO_QUOTA)}}
                if campi_quota
                else {}
            ),
            **({"stazioni": stazioni} if stazioni is not None else {}),
            **({"inca": inca} if inca is not None else {}),
            **({"griglia_globale": griglia_globale} if griglia_globale is not None else {}),
        },
        # Dalla config del modello: chi verifica non deve presumere 7 giorni.
        "orizzonte": {
            "scadenze": len(ore),
            "ultima_scadenza_h": ore[-1],
            "giorni_24h": len(giorni),
        },
        "avvisi": avvisi,
        "neve_24h_swe_mm": [round(float(valore), 2) for valore in giorni],
        "campi_dolomiti": {
            "file": percorso_dolomiti.name,
            "riquadro_righe_colonne": dolomiti["riquadro"].tolist(),
            "celle_nel_cerchio": int(dolomiti["cerchio"].sum()),
        },
        **({"neve_corretta_a10": neve_corretta} if neve_corretta is not None else {}),
        **({"uscite_1km": uscite_1km} if uscite_1km is not None else {}),
        "limiti": testo_dei_limiti(
            mae_dolomiti_in_validazione(fold_dir(config, args.fold)),
            correzione_accanto=correzione_mensile is not None,
        ),
    }
    provenienza_json = base.with_suffix(".json")
    parziale(provenienza_json).write_text(
        json.dumps(provenienza, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    pubblica(base, [*definitivi, provenienza_json])
    print(
        f"salvata in {base}.csv/.json e {percorso_dolomiti.name}"
        + (f" e {uscite_1km['file']}" if uscite_1km is not None else "")
    )


if __name__ == "__main__":
    with registra_esecuzione("previsione_operativa"):
        main()
