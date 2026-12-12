"""Differenze IFS - ERA5 di tutte le variabili di stato per l'aumento dei dati (todo A26).

Per ogni istante a 6 ore da `--dal` alla fine dello store ERA5, fuori dalla validazione del fold
con `split.gap_slots` slot di distacco per parte e fuori dagli slot non utilizzabili o riservati
(come `costruisci_differenze_ifs.py`), salva l'analisi IFS grezza, senza correzione, meno ERA5 per
le variabili di `training.differenze_ifs_variabili`. Prima del primo istante dello store IFS
`_quota` le analisi vengono dalla copia Planetary Computer di ECMWF Open Data (il mirror AWS
risponde 503), solo i messaggi che servono, e il GRIB si cancella dopo la decodifica. I campi che
Open Data non pubblicava (tcc e sd prima del 20/11/2025, 2d prima di fine 2024) restano NaN: in
addestramento quelle variabili restano ERA5 e la loro correzione vale 0.

Lo store cresce in ordine di tempo e, se interrotto, riprende dall'ultimo istante scritto; il segno
`VARIABILE_SCRITTO` vale 1 solo a costruzione finita, cosi' `LettoreDifferenzeIfs` rifiuta uno
store a meta'. Float32 con BitRound a 6 bit di mantissa e zstd, come i campi ERA5 in quota.

Uso:
    python scripts/costruisci_differenze_complete.py --config configs/h_6h_5g_grezzi.yaml
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
import warnings
from collections import Counter, deque
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import date, datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request

import cfgrib
import numpy as np
import pandas as pd
import xarray as xr
import zarr

from dwf.config import Config
from dwf.data.archivio_ifs import (
    ConversioneIFSException,
    estrai_campi_gruppi,
    estrai_campi_quota,
)
from dwf.data.dataset import ZarrWindowReader, holdout_mask, split_bounds, usable_mask
from dwf.data.features import to_working_units
from dwf.data.ingressi_ifs import (
    PASSO_ORE,
    VARIABILE_SCRITTO,
    LettoreDifferenzeIfs,
    store_ifs_per_variabili,
)
from dwf.data.operational import (
    IndexEntry,
    OperationalRun,
    byte_range,
    selected_analysis_entries,
    stream_for_run,
)
from dwf.persistence import rimuovi_cartella
from scripts.archivio_operativo import open_with_retry
from scripts.costruisci_differenze_ifs import periodi
from scripts.costruisci_store_quota import codec_quota
from scripts.scarica_storico_ifs import FirmaPC, indirizzi

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DIMENSIONI = ("istante", "latitude", "longitude")
# Campi che Open Data poteva non pubblicare: se mancano restano NaN, gli altri sono obbligatori.
FACOLTATIVI = ("tcc", "sd", "d2m")
BIT_MANTISSA = 6
ISTANTI_PER_CHUNK = 4
DISCO_MINIMO_GB = 8.0
TENTATIVI_CORSA = 3
INTESTAZIONE = {"User-Agent": "deep-weather-forecasting/operational"}


class CorsaAssente(RuntimeError):
    """La copia non ha la corsa richiesta."""


def corse_non_convertite(
    archivi_15: Sequence[Path], archivio_quota: Path, manifest_quota: Path
) -> list[str]:
    """Corse archiviate con i 15 canali e i campi in quota ma assenti dallo store IFS `_quota`.

    Dopo il suo primo istante le analisi vengono da quello store: una corsa non ancora convertita
    vi risulta assente e diventerebbe un buco permanente, quindi prima si finisce la conversione
    (`converti_archivio_ifs.py`, poi `converti_campi_quota_ifs.py`).
    """

    def chiavi(percorso: Path) -> set[str]:
        return set(json.loads(percorso.read_text(encoding="utf-8"))) if percorso.exists() else set()

    con_15 = set().union(*(chiavi(radice / "manifest.json") for radice in archivi_15))
    archiviate = con_15 & chiavi(archivio_quota / "manifest.json")
    return sorted(archiviate - chiavi(manifest_quota))


def errore_temporaneo(errore: BaseException) -> bool:
    """Vero se l'errore puo' sparire riprovando piu' tardi (rete, server, risposta troncata).

    Una corsa saltata non si recupera: lo store cresce in ordine di tempo e la ripresa parte
    dall'ultimo istante scritto. Su questi errori quindi ci si ferma e si riprende rilanciando;
    si saltano solo le corse che il server rifiuta in modo definitivo (4xx diversi da 408 e 429).
    """
    if isinstance(errore, HTTPError):
        return errore.code >= 500 or errore.code in (408, 429)
    return isinstance(errore, (URLError, TimeoutError, ConnectionError, RuntimeError))


def istanti_candidati(
    config: Config, fold: int, base: ZarrWindowReader, dal: date
) -> tuple[list[int], str]:
    """Slot ERA5 da `dal` in poi, utilizzabili, fuori dalla validazione con distacco e dalla
    riserva, e la descrizione del periodo escluso."""
    confini = split_bounds(config, fold, "val")
    if confini is None:
        raise SystemExit(f"Il fold {fold} non ha un blocco di validazione")
    distacco = config.split.gap_slots
    primo = max(confini[0] - distacco, 0)
    ultimo = min(confini[1] + distacco, base.n_slots) - 1
    utilizzabili = usable_mask(config)
    riservati = holdout_mask(config)
    if utilizzabili.size != base.n_slots:
        raise SystemExit(f"Catalogo di {utilizzabili.size} slot, store ERA5 di {base.n_slots}")
    inizio = datetime(dal.year, dal.month, dal.day)
    candidati = [
        slot
        for slot in range(base.n_slots)
        if base.valid_time(slot) >= inizio
        and utilizzabili[slot]
        and not primo <= slot <= ultimo
        and (riservati is None or not riservati[slot])
    ]
    escluso = (
        f"{base.valid_time(primo):%Y-%m-%d %H} - {base.valid_time(ultimo):%Y-%m-%d %H} UTC, "
        f"validazione del fold {fold} con {distacco} slot di distacco"
    )
    return candidati, escluso


def scarica_corsa(
    istante: datetime, variabili: tuple[str, ...], firma: FirmaPC, cartella: Path
) -> Path:
    """GRIB con i soli messaggi delle variabili all'analisi di `istante` (step 0), dalla copia del
    Planetary Computer; riprova gli errori di rete, non una corsa assente."""
    corsa = OperationalRun(
        istante.date(), istante.hour, 0, stream_for_run(istante.date(), istante.hour)
    )
    for tentativo in range(TENTATIVI_CORSA):
        try:
            return _scarica_una_volta(corsa, variabili, firma, cartella)
        except CorsaAssente:
            raise
        except (HTTPError, URLError, TimeoutError, ConnectionError, RuntimeError):
            if tentativo == TENTATIVI_CORSA - 1:
                raise
            time.sleep(30 * (tentativo + 1))
    raise AssertionError("non raggiunto")


def _scarica_una_volta(
    corsa: OperationalRun, variabili: tuple[str, ...], firma: FirmaPC, cartella: Path
) -> Path:
    url_indice, url_grib = indirizzi(corsa, firma)
    try:
        with open_with_retry(Request(url_indice, headers=INTESTAZIONE)) as risposta:
            righe = risposta.read().decode("utf-8").splitlines()
    except HTTPError as errore:
        if errore.code == 404:
            raise CorsaAssente(f"indice assente: {corsa.directory_token}/{corsa.stem}") from errore
        raise
    voci = tuple(IndexEntry.from_record(json.loads(riga)) for riga in righe if riga.strip())
    destinazione = cartella / f"{corsa.stem}.grib2"
    with destinazione.open("wb") as file:
        for voce in selected_analysis_entries(voci, 0, variabili):
            inizio, fine = byte_range(voce)
            intestazione = {**INTESTAZIONE, "Range": f"bytes={inizio}-{fine}"}
            with open_with_retry(Request(url_grib, headers=intestazione)) as risposta:
                if risposta.status != 206:
                    raise RuntimeError(f"Range ignorato per {corsa.stem}: HTTP {risposta.status}")
                dati = risposta.read()
            if len(dati) != voce.length:
                raise RuntimeError(
                    f"Messaggio incompleto in {corsa.stem}: {len(dati)} != {voce.length} byte"
                )
            file.write(dati)
    return destinazione


def decodifica(
    percorso: Path, latitudini: np.ndarray, longitudini: np.ndarray, istante: datetime
) -> dict[str, np.ndarray]:
    """Campi di stato del GRIB sul reticolo di H, nelle unita' del GRIB; i facoltativi assenti
    mancano dal dizionario."""
    atteso = np.datetime64(istante, "ns")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning, module="cfgrib.xarray_store")
        gruppi = cfgrib.open_datasets(str(percorso), backend_kwargs={"indexpath": ""})
    try:
        campi = estrai_campi_gruppi(
            gruppi, latitudini, longitudini, atteso, facoltativi=FACOLTATIVI
        )
        campi.update(estrai_campi_quota(gruppi, latitudini, longitudini, atteso))
        return campi
    finally:
        for gruppo in gruppi:
            gruppo.close()


class StoreIfs:
    """Analisi IFS gia' convertite (`_quota`), per istante."""

    def __init__(self, percorso: Path, variabili: tuple[str, ...]) -> None:
        self._store = xr.open_zarr(percorso, consolidated=True, chunks=None)
        mancanti = [nome for nome in variabili if nome not in self._store]
        if mancanti:
            raise SystemExit(f"Variabili assenti da {percorso}: {mancanti}")
        self._variabili = variabili
        tempi = pd.to_datetime(self._store.valid_time.values).to_pydatetime()
        self._indice = {tempo: posizione for posizione, tempo in enumerate(tempi)}
        self.primo = min(tempi)
        self.nome = percorso.name

    def campi(self, istante: datetime) -> dict[str, np.ndarray] | None:
        posizione = self._indice.get(istante)
        if posizione is None:
            return None
        return {
            nome: np.asarray(self._store[nome].isel(slot=posizione).values, dtype=np.float32)
            for nome in self._variabili
        }


def aggiungi_blocco(
    destinazione: Path,
    base: ZarrWindowReader,
    variabili: tuple[str, ...],
    tempi: list[datetime],
    slot: list[int],
    campi: dict[str, list[np.ndarray]],
    attributi: dict[str, str],
) -> None:
    """Accoda gli istanti allo store, creandolo al primo blocco; il segno resta a 0."""
    dati = xr.Dataset(
        {
            **{nome: (DIMENSIONI, np.stack(campi[nome])) for nome in variabili},
            VARIABILE_SCRITTO: (("istante",), np.zeros(len(tempi), dtype=np.uint8)),
        },
        coords={
            "valid_time": ("istante", np.array(tempi, dtype="datetime64[ns]")),
            "slot": ("istante", np.array(slot, dtype=np.int32)),
        },
    )
    if destinazione.exists():
        dati.to_zarr(destinazione, append_dim="istante", consolidated=True, zarr_format=2)
        return
    altezza, larghezza = base.shape
    filtro, compressore = codec_quota(BIT_MANTISSA)
    codifica: dict[str, dict[str, object]] = {
        nome: {
            "chunks": (ISTANTI_PER_CHUNK, altezza, larghezza),
            "filters": [filtro],
            "compressor": compressore,
        }
        for nome in variabili
    }
    codifica[VARIABILE_SCRITTO] = {"chunks": (4096,)}
    dati = dati.assign_coords(latitude=base.latitudes, longitude=base.longitudes)
    dati.attrs.update(attributi)
    dati.to_zarr(destinazione, mode="w", consolidated=True, zarr_format=2, encoding=codifica)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=94)
    parser.add_argument("--dal", type=date.fromisoformat, default=date(2024, 2, 29))
    parser.add_argument("--blocco", type=int, default=16, help="istanti per scrittura")
    parser.add_argument("--operai", type=int, default=4, help="corse scaricate in parallelo")
    parser.add_argument("--ricrea", action="store_true", help="cancella lo store e ricomincia")
    args = parser.parse_args()
    if args.blocco % ISTANTI_PER_CHUNK:
        raise SystemExit(f"--blocco deve essere multiplo di {ISTANTI_PER_CHUNK}")

    config = Config.load(args.config, project_root=PROJECT_ROOT)
    variabili = tuple(config.training.differenze_ifs_variabili)
    obbligatori = tuple(nome for nome in variabili if nome not in FACOLTATIVI)
    destinazione = config.differenze_ifs_path
    base = ZarrWindowReader(config.zarr_path, variabili)
    altezza, larghezza = base.shape
    candidati, escluso = istanti_candidati(config, args.fold, base, args.dal)
    percorso_ifs = store_ifs_per_variabili(config.ifs_store_path, variabili)
    archivi_15 = ("operational_archive_storico", "operational_archive")
    mancanti = corse_non_convertite(
        [config.data_root / nome for nome in archivi_15],
        config.data_root / "operational_archive_quota",
        percorso_ifs.with_name(f"{percorso_ifs.stem}_manifest.json"),
    )
    if mancanti:
        raise SystemExit(
            f"{len(mancanti)} corse archiviate non ancora in {percorso_ifs.name} (la prima "
            f"{mancanti[0]}): finire converti_archivio_ifs.py e converti_campi_quota_ifs.py"
        )
    ifs = StoreIfs(percorso_ifs, variabili)

    if destinazione.exists() and args.ricrea:
        rimuovi_cartella(destinazione)
    if destinazione.exists():
        with xr.open_zarr(destinazione, consolidated=True, chunks=None) as esistente:
            mancanti = [nome for nome in variabili if nome not in esistente]
            if mancanti:
                raise SystemExit(f"Store esistente senza {mancanti}: rilanciare con --ricrea")
            segno = np.asarray(esistente[VARIABILE_SCRITTO].values)
            if segno.size and (segno == 1).all():
                raise SystemExit(f"{destinazione} e' gia' completo: --ricrea per rifarlo")
            tempi = pd.to_datetime(esistente.valid_time.values).to_pydatetime()
        if len(tempi):
            candidati = [slot for slot in candidati if base.valid_time(slot) > tempi[-1]]
            print(f"ripresa: {len(tempi)} istanti gia' scritti, fino al {tempi[-1]:%d/%m/%Y %H}")

    attributi = {
        "descrizione": "analisi IFS grezza - ERA5 (unita' di lavoro) per l'aumento di todo A26",
        "store_ifs": ifs.nome,
        "store_era5": config.zarr_path.name,
        "storico": "ECMWF Open Data, copia Microsoft Planetary Computer, prima di store_ifs",
        "facoltativi": ", ".join(FACOLTATIVI),
        "escluso": escluso,
        "creato": date.today().isoformat(),
    }
    da_scaricare = deque(slot for slot in candidati if base.valid_time(slot) < ifs.primo)
    print(
        f"{len(candidati)} istanti da fare, {len(da_scaricare)} dalla copia Planetary Computer, "
        f"il resto da {ifs.nome} (dal {ifs.primo:%d/%m/%Y %H}); escluso {escluso}",
        flush=True,
    )

    cartella = Path(tempfile.mkdtemp(prefix="dwf_differenze_"))
    firma = FirmaPC()
    saltati: Counter[str] = Counter()
    somme = np.zeros((len(variabili), 24 // PASSO_ORE))
    quadrati = np.zeros_like(somme)
    conteggi = np.zeros_like(somme)
    buffer_tempi: list[datetime] = []
    buffer_slot: list[int] = []
    buffer_campi: dict[str, list[np.ndarray]] = {nome: [] for nome in variabili}
    scritti = 0
    partenza = time.monotonic()

    def svuota() -> None:
        nonlocal scritti
        if not buffer_tempi:
            return
        aggiungi_blocco(
            destinazione, base, variabili, buffer_tempi, buffer_slot, buffer_campi, attributi
        )
        scritti += len(buffer_tempi)
        libero = shutil.disk_usage(destinazione.parent).free / 1e9
        trascorsi = time.monotonic() - partenza
        ritmo = trascorsi / max(scritti, 1)
        print(
            f"  scritti {scritti}/{len(candidati)} (fino al {buffer_tempi[-1]:%d/%m/%Y %H}), "
            f"{ritmo:.1f} s/istante, fine fra ~{ritmo * (len(candidati) - scritti) / 3600:.1f} h, "
            f"saltati {sum(saltati.values())}, disco libero {libero:.1f} GB",
            flush=True,
        )
        buffer_tempi.clear()
        buffer_slot.clear()
        for elenco in buffer_campi.values():
            elenco.clear()
        if libero < DISCO_MINIMO_GB:
            raise SystemExit(f"disco libero sotto {DISCO_MINIMO_GB} GB: si riprende rilanciando")

    try:
        with ThreadPoolExecutor(max_workers=args.operai) as esecutore:
            in_corso: dict[int, Future[Path]] = {}

            def rifornisci() -> None:
                while da_scaricare and len(in_corso) < 2 * args.operai:
                    slot = da_scaricare.popleft()
                    in_corso[slot] = esecutore.submit(
                        scarica_corsa, base.valid_time(slot), variabili, firma, cartella
                    )

            rifornisci()
            for slot in candidati:
                istante = base.valid_time(slot)
                if istante < ifs.primo:
                    futuro = in_corso.pop(slot)
                    rifornisci()
                    try:
                        grib = futuro.result()
                        try:
                            campi = decodifica(grib, base.latitudes, base.longitudes, istante)
                        finally:
                            grib.unlink(missing_ok=True)
                    except CorsaAssente:
                        saltati["corsa assente"] += 1
                        continue
                    except ConversioneIFSException as errore:
                        saltati["GRIB non decodificabile"] += 1
                        print(f"  {istante:%d/%m/%Y %H}: {errore}", flush=True)
                        continue
                    except (
                        HTTPError,
                        URLError,
                        TimeoutError,
                        ConnectionError,
                        RuntimeError,
                    ) as errore:
                        print(
                            f"  {istante:%d/%m/%Y %H}: {type(errore).__name__}: {errore}",
                            flush=True,
                        )
                        if errore_temporaneo(errore):
                            # Gli istanti ancora in memoria non si scrivono: si rifanno alla
                            # ripresa, e i blocchi scritti restano allineati ai chunk.
                            raise SystemExit(
                                f"{istante:%d/%m/%Y %H} non scaricata dopo {TENTATIVI_CORSA} "
                                "tentativi: si riprende rilanciando, senza buchi"
                            ) from errore
                        saltati["corsa rifiutata dal server"] += 1
                        continue
                else:
                    campi = ifs.campi(istante)
                    if campi is None:
                        saltati["analisi assente dallo store"] += 1
                        continue
                era5 = base.read_window(slot, 1)
                differenze: dict[str, np.ndarray] = {}
                for nome in variabili:
                    grezzo = campi.get(nome)
                    if grezzo is None or not np.isfinite(grezzo).all():
                        differenze[nome] = np.full((altezza, larghezza), np.nan, np.float32)
                        continue
                    differenze[nome] = (to_working_units(nome, grezzo) - era5[nome][0]).astype(
                        np.float32
                    )
                if not all(np.isfinite(differenze[nome]).all() for nome in obbligatori):
                    saltati["campo obbligatorio non finito"] += 1
                    continue
                ora = istante.hour // PASSO_ORE
                for indice, nome in enumerate(variabili):
                    if np.isfinite(differenze[nome]).all():
                        valori = differenze[nome].astype(np.float64)
                        somme[indice, ora] += valori.sum()
                        quadrati[indice, ora] += np.square(valori).sum()
                        conteggi[indice, ora] += valori.size
                buffer_tempi.append(istante)
                buffer_slot.append(slot)
                for nome in variabili:
                    buffer_campi[nome].append(differenze[nome])
                if len(buffer_tempi) >= args.blocco:
                    svuota()
            svuota()
    finally:
        shutil.rmtree(cartella, ignore_errors=True)

    with xr.open_zarr(destinazione, consolidated=True, chunks=None) as finito:
        totale = int(finito.sizes["istante"])
        tempi = pd.to_datetime(finito.valid_time.values).to_pydatetime()
    xr.Dataset({VARIABILE_SCRITTO: (("istante",), np.ones(totale, dtype=np.uint8))}).to_zarr(
        destinazione, mode="r+", region={"istante": slice(0, totale)}, consolidated=False
    )
    zarr.consolidate_metadata(str(destinazione))

    print(f"saltati: {dict(saltati) or 'nessuno'}")
    for primo, ultimo, quanti in periodi(list(tempi)):
        print(f"  {primo:%d/%m/%Y %H} -> {ultimo:%d/%m/%Y %H} UTC: {quanti} istanti")
    print("media / deviazione standard delle differenze di questo giro, per variabile e ora UTC:")
    for indice, nome in enumerate(variabili):
        parti = []
        for ora in range(somme.shape[1]):
            if not conteggi[indice, ora]:
                parti.append(f"{ora * PASSO_ORE:02d} -")
                continue
            media = somme[indice, ora] / conteggi[indice, ora]
            deviazione = np.sqrt(max(quadrati[indice, ora] / conteggi[indice, ora] - media**2, 0.0))
            parti.append(f"{ora * PASSO_ORE:02d} {media:+.4g} / {deviazione:.4g}")
        print(f"  {nome:5s} " + "; ".join(parti))
    verifica = LettoreDifferenzeIfs(
        destinazione,
        lunghezza=config.windows.input_slots,
        forma=base.shape,
        ore=config.time.slot_hours,
        variabili=variabili,
    )
    print(
        f"store {destinazione}: {totale} istanti; sequenze da {verifica.lunghezza} per ora UTC "
        f"{verifica.sequenze_per_ora}"
    )


if __name__ == "__main__":
    main()
