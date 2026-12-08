"""Controllo leggero degli archivi operativi: buchi recenti e comandi per recuperarli.

Non legge dati. Le analisi IFS (00/06/12/18 UTC) vengono dai manifest degli archivi, come per
la previsione (`analisi_disponibili`); gli slot IMERG dal manifest dello store, che registra
ogni slot scritto con il numero di celle NaN, e dal suo asse del tempo; gli step +6...+168 h
delle corse IFS 00/12 UTC dall'elenco delle cartelle `<data>/<ora>z`. Conta solo cio' che
dovrebbe gia' esserci: fino ad adesso meno la latenza normale di ogni fonte. Stampa i comandi
di recupero (IFS dal mirror AWS con `archivio_operativo.py`, come il backfill 1212/1212; IMERG
come il lavoro del supervisore) e con `--recupera` li esegue con l'ambiente corrente (per
IMERG dietro il proxy serve `REQUESTS_CA_BUNDLE`, come nel supervisore). Esce con 0 senza
buchi oltre la latenza normale, con 1 altrimenti.

Con `--piano` elenca invece, per ogni config, le emissioni di P (una al giorno alle
`--ora-emissione` UTC) senza previsione completa in `datasets/previsioni` (`previsione_completa`:
il JSON, scritto per ultimo, si legge, e' dell'emissione e del modello del nome e i file che elenca
ci sono) e con gli ingressi archiviati, nelle righe `DA_CALCOLARE <indice config> <AAAA-MM-GGTHH>`
lette da `scripts/giornata_p.ps1`, dalla piu' vecchia; quelle con ingressi incompleti nelle righe
`INCOMPLETA <indice config> <AAAA-MM-GGTHH>`, con ` oggi` in fondo per l'emissione di oggi gia'
passata (la giornata le conta ed esce con 1 se e' della prima config). Di default guarda gli ultimi
`GIORNI_RECUPERO_MASSIMI` giorni, non prima della prima previsione salvata del modello ne'
dell'inizio di P (`inizio_di_p`, D43: le emissioni di prima sono prove a secco), ma sempre oggi:
anche un'emissione fallita o parziale seguita da una salvata resta nel piano finche' e' nella
finestra.
Un file di una previsione che c'e' ma non si legge (OneDrive, antivirus) si ritenta; se resta
illeggibile il piano salta solo quell'emissione, con un avviso e senza ricalcolarla ne'
metterla in quarantena (non e' incompleta), e continua con le altre.

Uso (dalla radice del progetto):
    python scripts/controlla_archivi.py                      # ultimi 30 giorni
    python scripts/controlla_archivi.py --da 2026-11-20 --recupera
    python scripts/controlla_archivi.py --piano configs/<modello_P>.yaml [configs/<altro>.yaml]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from time import sleep

import pandas as pd
import xarray as xr

from dwf.config import Config
from dwf.data.finestra_ifs import ORE_PER_SLOT, analisi_disponibili
from dwf.data.ingressi_ifs import campi_quota_della_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARCHIVI_ANALISI = (
    PROJECT_ROOT / "datasets" / "operational_archive_storico",
    PROJECT_ROOT / "datasets" / "operational_archive",
)
# Campi in quota delle stesse analisi, solo per le config che li hanno fra gli ingressi.
ARCHIVIO_QUOTA = PROJECT_ROOT / "datasets" / "operational_archive_quota"
# Relativo alla radice, da cui partono i comandi di recupero (come nel supervisore).
ARCHIVIO_STEP = Path("datasets") / "operational_forecast_steps"
CARTELLA_STEP = PROJECT_ROOT / ARCHIVIO_STEP
STORE_IMERG = PROJECT_ROOT / "datasets" / "imerg_late_6h.zarr"
CONFIG_IMERG = Path("configs") / "h_6h_base.yaml"
# GB liberi minimi del recupero IMERG: come il lavoro "IMERG recente" di supervisore.ps1.
LIBERO_MINIMO_IMERG_GB = 3
CARTELLA_PREVISIONI = PROJECT_ROOT / "datasets" / "previsioni"
# D43: P (verifica e recupero automatico) parte dalla prima emissione dopo il congelamento,
# al piu' tardi il 21/12/2026.
INIZIO_P_DI_RISERVA = date(2026, 12, 21)
MANIFESTO_CONGELAMENTO = PROJECT_ROOT / "configs" / "congelamento_p.json"
ORE_ANALISI = (0, 6, 12, 18)
ORE_STEP = (0, 12)
# Step e campi del lavoro "step IFS" di supervisore.ps1.
PASSI_STEP = tuple(range(6, 169, 6))
CAMPI_STEP = ("t2m", "tcc", "u10", "v10", "tp", "sf")
# Latenza normale: analisi pubblicate in ~6-11 h; IMERG Late in ~15-18 h piu' l'aggiornamento
# dello store ogni 6 h; i 28 step di una corsa si raccolgono 4 ogni 30 minuti.
RITARDO_ANALISI = timedelta(hours=12)
RITARDO_IMERG = timedelta(hours=24)
RITARDO_STEP = timedelta(hours=18)
GIORNI_CONTROLLO = 30
GIORNI_RECUPERO_MASSIMI = 14
# Come la soglia degli avvisi di previsione_operativa.py (18 slot su 21 con 2 mascherati).
IMERG_MANCANTI_TOLLERATI = 1
GRIB_STEP = re.compile(r"(\d{10})0000-(\d+)h-[a-z]+-fc\.selected\.grib2")
NOME_PREVISIONE = re.compile(r"(\d{10})_(.+)\.json")
# Un file di una previsione salvata che c'e' ma non si legge (OneDrive o l'antivirus lo tengono
# aperto) si rilegge dopo 1, 2, 4 e 8 s; poi `PrevisioneIlleggibile`.
TENTATIVI_LETTURA = 5
PAUSA_LETTURA_S = 1.0


@dataclass
class Buchi:
    """Buchi oltre la latenza normale, per fonte."""

    analisi: list[datetime]
    imerg: list[datetime]
    # Gia' nel manifest con tutte le celle NaN: scarica_imerg.py non li riscarica.
    imerg_vuoti: list[datetime]
    step: dict[datetime, list[int]]
    asse_imerg: tuple[datetime, datetime] | None

    @property
    def vuoto(self) -> bool:
        return not (self.analisi or self.imerg or self.step)


def istanti_attesi(inizio: datetime, fine: datetime, ore: Collection[int]) -> list[datetime]:
    """Istanti alle `ore` UTC (multipli di 6) fra `inizio` e `fine` compresi."""
    istante = datetime.combine(inizio.date(), time())
    attesi = []
    while istante <= fine:
        if istante >= inizio and istante.hour in ore:
            attesi.append(istante)
        istante += timedelta(hours=ORE_PER_SLOT)
    return attesi


def slot_imerg(manifest: dict[str, dict], celle: int) -> tuple[set[datetime], set[datetime]]:
    """Slot del manifest di `scarica_imerg.py`: con dati e vuoti (tutte le `celle` NaN)."""
    con_dati: set[datetime] = set()
    vuoti: set[datetime] = set()
    for chiave, voce in manifest.items():
        gruppo = vuoti if int(voce.get("celle_nan", 0)) >= celle else con_dati
        gruppo.add(datetime.fromisoformat(chiave))
    return con_dati, vuoti


def leggi_imerg(store: Path) -> tuple[list[datetime], set[datetime], set[datetime]]:
    """Asse del tempo dello store, slot con dati e slot vuoti, senza leggere `tp_imerg`."""
    if not store.exists():
        return [], set(), set()
    with xr.open_zarr(store, consolidated=True, chunks=None) as dati:
        asse = list(pd.to_datetime(dati.time.values).to_pydatetime())
        celle = dati.sizes["latitude"] * dati.sizes["longitude"]
    percorso = store.with_name(store.stem + "_manifest.json")
    manifest = json.loads(percorso.read_text(encoding="utf-8")) if percorso.exists() else {}
    con_dati, vuoti = slot_imerg(manifest, celle)
    sull_asse = set(asse)
    return asse, con_dati & sull_asse, vuoti & sull_asse


def step_archiviati(archivio: Path, corse: Iterable[datetime]) -> dict[datetime, set[int]]:
    """Step con GRIB selezionato di ogni corsa, dall'elenco della cartella `<data>/<ora>z`."""
    archiviati = {}
    for corsa in corse:
        cartella = archivio / f"{corsa:%Y%m%d}" / f"{corsa:%H}z"
        nomi = [percorso.name for percorso in cartella.iterdir()] if cartella.is_dir() else []
        archiviati[corsa] = {
            int(trovato.group(2))
            for nome in nomi
            if (trovato := GRIB_STEP.fullmatch(nome)) and trovato.group(1) == f"{corsa:%Y%m%d%H}"
        }
    return archiviati


def corse_incomplete(
    archiviati: dict[datetime, set[int]], passi: Sequence[int] = PASSI_STEP
) -> dict[datetime, list[int]]:
    """Step mancanti delle corse incomplete."""
    return {
        corsa: mancanti
        for corsa, presenti in archiviati.items()
        if (mancanti := [passo for passo in passi if passo not in presenti])
    }


def cerca_buchi(inizio: datetime, adesso: datetime, archivio_step: Path = CARTELLA_STEP) -> Buchi:
    """Buchi da `inizio` ad `adesso` meno la latenza normale di ogni fonte."""
    analisi = analisi_disponibili(ARCHIVI_ANALISI)
    asse, imerg, vuoti = leggi_imerg(STORE_IMERG)
    imerg_mancanti = [
        istante
        for istante in istanti_attesi(inizio, adesso - RITARDO_IMERG, ORE_ANALISI)
        if istante not in imerg
    ]
    corse = istanti_attesi(inizio, adesso - RITARDO_STEP, ORE_STEP)
    return Buchi(
        analisi=[
            istante
            for istante in istanti_attesi(inizio, adesso - RITARDO_ANALISI, ORE_ANALISI)
            if istante not in analisi
        ],
        imerg=imerg_mancanti,
        imerg_vuoti=[istante for istante in imerg_mancanti if istante in vuoti],
        step=corse_incomplete(step_archiviati(archivio_step, corse)),
        asse_imerg=(asse[0], asse[-1]) if asse else None,
    )


def intervalli(
    per_giorno: dict[date, tuple[str, ...]],
) -> list[tuple[date, date, tuple[str, ...]]]:
    """Giorni consecutivi con le stesse opzioni uniti in (primo, ultimo, opzioni)."""
    uniti: list[tuple[date, date, tuple[str, ...]]] = []
    for giorno in sorted(per_giorno):
        opzioni = per_giorno[giorno]
        if uniti and uniti[-1][2] == opzioni and uniti[-1][1] + timedelta(days=1) == giorno:
            uniti[-1] = (uniti[-1][0], giorno, opzioni)
        else:
            uniti.append((giorno, giorno, opzioni))
    return uniti


def comandi_archivio(
    per_giorno: dict[date, tuple[str, ...]], comuni: Sequence[str] = ()
) -> list[list[str]]:
    """`archivio_operativo.py` dal mirror AWS, un comando per intervallo di giorni."""
    comandi = []
    for primo, ultimo, opzioni in intervalli(per_giorno):
        fino = ["--fino", ultimo.isoformat()] if ultimo > primo else []
        comandi.append(
            [
                str(Path("scripts") / "archivio_operativo.py"),
                *comuni,
                "--date",
                primo.isoformat(),
                *fino,
                *opzioni,
                "--source",
                "aws",
            ]
        )
    return comandi


def comando_imerg(asse_imerg: tuple[datetime, datetime] | None, oggi: date) -> list[str]:
    """Come il lavoro "IMERG recente" del supervisore, fino a oggi."""
    comando = [str(Path("scripts") / "scarica_imerg.py"), "--config", str(CONFIG_IMERG)]
    fine = oggi
    if asse_imerg is not None:
        # Stesso `--from` e `--to` non prima della fine: l'asse dello store puo' solo allungarsi.
        comando += ["--from", f"{asse_imerg[0]:%Y-%m-%d}"]
        fine = max(oggi, asse_imerg[1].date())
    return [*comando, "--to", fine.isoformat(), "--min-free-gb", str(LIBERO_MINIMO_IMERG_GB)]


def comandi_recupero(buchi: Buchi, oggi: date) -> list[list[str]]:
    """Comandi che riempiono i buchi: IFS dal mirror AWS, IMERG come il supervisore."""
    ore_analisi: dict[date, list[str]] = defaultdict(list)
    for istante in buchi.analisi:
        ore_analisi[istante.date()].append(str(istante.hour))
    ore_step: dict[date, set[int]] = defaultdict(set)
    passi_step: dict[date, set[int]] = defaultdict(set)
    for corsa, passi in buchi.step.items():
        ore_step[corsa.date()].add(corsa.hour)
        passi_step[corsa.date()].update(passi)
    comandi = comandi_archivio({giorno: ("--hours", *ore) for giorno, ore in ore_analisi.items()})
    comandi += comandi_archivio(
        {
            giorno: (
                "--hours",
                *map(str, sorted(ore_step[giorno])),
                "--steps",
                *map(str, sorted(passi_step[giorno])),
            )
            for giorno in ore_step
        },
        ("--root", str(ARCHIVIO_STEP), "--fields", *CAMPI_STEP),
    )
    if set(buchi.imerg) - set(buchi.imerg_vuoti):
        comandi.append(comando_imerg(buchi.asse_imerg, oggi))
    return comandi


def testo_comando(argomenti: Sequence[str]) -> str:
    """Il comando da incollare in PowerShell nella radice del progetto."""
    python = Path(sys.executable)
    eseguibile = (
        os.curdir + os.sep + str(python.relative_to(PROJECT_ROOT))
        if python.is_relative_to(PROJECT_ROOT)
        else str(python)
    )
    testo = subprocess.list2cmdline([eseguibile, *argomenti])
    return f"& {testo}" if testo.startswith('"') else testo


def esegui(argomenti: Sequence[str]) -> int:
    """Esegue un comando di recupero dalla radice del progetto, senza shell."""
    print(f"esecuzione: {testo_comando(argomenti)}", flush=True)
    return subprocess.run([sys.executable, *argomenti], cwd=PROJECT_ROOT, check=False).returncode


def elenca(istanti: Sequence[datetime], massimo: int = 12) -> str:
    """I primi `massimo` istanti come `gg/mm HH`, poi il conto degli altri."""
    testo = ", ".join(f"{istante:%d/%m %H}" for istante in istanti[:massimo])
    return testo + (f" e altri {len(istanti) - massimo}" if len(istanti) > massimo else "")


def riga_fonte(nome: str, attesi: Sequence[datetime], mancanti: Sequence[datetime]) -> str:
    intervallo = f"{attesi[0]:%d/%m %H} - {attesi[-1]:%d/%m %H} UTC" if attesi else "nessuno"
    return f"{nome}: {len(attesi)} attesi ({intervallo}), {len(mancanti)} mancanti" + (
        f": {elenca(mancanti)}" if mancanti else ""
    )


def stampa_buchi(buchi: Buchi, inizio: datetime, adesso: datetime) -> None:
    """Riepilogo per fonte: attesi fino alla latenza normale e mancanti."""
    attese = istanti_attesi(inizio, adesso - RITARDO_ANALISI, ORE_ANALISI)
    print(riga_fonte("analisi IFS", attese, buchi.analisi))
    attesi = istanti_attesi(inizio, adesso - RITARDO_IMERG, ORE_ANALISI)
    print(riga_fonte("slot IMERG", attesi, buchi.imerg))
    if buchi.asse_imerg is None:
        print("  store IMERG assente")
    else:
        print(f"  asse dello store IMERG fino al {buchi.asse_imerg[1]:%d/%m/%Y %H} UTC")
    if buchi.imerg_vuoti:
        print(f"  vuoti nel manifest, non si riscaricano: {elenca(buchi.imerg_vuoti)}")
    corse = istanti_attesi(inizio, adesso - RITARDO_STEP, ORE_STEP)
    print(riga_fonte("corse IFS 00/12 con step +6...+168 h", corse, sorted(buchi.step)))
    if buchi.step:
        incomplete = sorted(buchi.step.items())
        print(
            "  step mancanti per corsa: "
            + ", ".join(f"{corsa:%d/%m %H} ({len(passi)})" for corsa, passi in incomplete[:12])
            + (f" e altre {len(incomplete) - 12}" if len(incomplete) > 12 else "")
        )


class PrevisioneIlleggibile(RuntimeError):
    """Un file della previsione c'e' ma non si legge: non e' una previsione incompleta, da
    spostare in quarantena e ricalcolare."""


def _ritentando[T](leggi: Callable[[], T], percorso: Path) -> T:
    """`leggi()` ripetuta dopo `PAUSA_LETTURA_S`, poi il doppio, ... se `percorso` c'e' ma non si
    legge; un file mancante (FileNotFoundError) non si ritenta."""
    for tentativo in range(TENTATIVI_LETTURA - 1):
        try:
            return leggi()
        except FileNotFoundError:
            raise
        except OSError:
            sleep(PAUSA_LETTURA_S * 2**tentativo)
    try:
        return leggi()
    except FileNotFoundError:
        raise
    except OSError as errore:
        raise PrevisioneIlleggibile(
            f"{percorso} c'e' ma non si legge dopo {TENTATIVI_LETTURA} tentativi ({errore}): la "
            "previsione non va in quarantena ne' si ricalcola; liberare il file (OneDrive, "
            "antivirus) e rilanciare"
        ) from errore


def previsione_completa(base: Path) -> bool:
    """Vero se la previsione `base` (`<cartella>/AAAAMMGGHH_<modello>`) e' completa.

    `previsione_operativa.py` pubblica il JSON della provenienza per ultimo: conta se si legge,
    e' del modello e dell'emissione del nome (`emissione_utc` o, nelle prime previsioni, l'ultima
    analisi d'ingresso) e accanto ci sono la tabella `.csv` e i file che elenca (campi delle
    Dolomiti, uscite a 1 km; le previsioni fino al 23/11/2026 non ne elencano). Un file che c'e'
    ma non si legge nemmeno coi tentativi di `_ritentando` solleva `PrevisioneIlleggibile`.
    """
    provenienza_json = base.with_suffix(".json")
    try:
        provenienza = json.loads(
            _ritentando(lambda: provenienza_json.read_text(encoding="utf-8"), provenienza_json)
        )
        emissione, modello = base.name.split("_", 1)
        dichiarata = provenienza.get("emissione_utc")
        if dichiarata is None and "ingressi" in provenienza:
            dichiarata = provenienza["ingressi"]["istanti_utc"][-1]
        del_nome = provenienza["modello"] == modello and (
            dichiarata is None
            or datetime.strptime(dichiarata, "%Y-%m-%dT%H:%MZ")
            == datetime.strptime(emissione, "%Y%m%d%H")
        )
        elencati = [
            provenienza[voce]["file"]
            for voce in ("campi_dolomiti", "uscite_1km")
            if voce in provenienza
        ]
    except (FileNotFoundError, ValueError, TypeError, KeyError, IndexError, AttributeError):
        return False
    tabella = base.with_suffix(".csv")
    return (
        del_nome
        and _ritentando(tabella.is_file, tabella)
        and all(
            isinstance(nome, str)
            and Path(nome).name == nome
            and _ritentando((base.parent / nome).is_file, base.parent / nome)
            for nome in elencati
        )
    )


def previsioni_salvate(
    cartella: Path, modello: str, illeggibili: dict[datetime, str] | None = None
) -> set[datetime]:
    """Emissioni del `modello` con previsione completa (`previsione_completa`) in `cartella`.

    Una previsione con un file che c'e' ma non si legge (`PrevisioneIlleggibile`) ferma tutto;
    con `illeggibili` vi si annota invece, col motivo, e resta fuori dalle salvate.
    """
    if not cartella.is_dir():
        return set()
    salvate = set()
    for percorso in cartella.iterdir():
        trovato = NOME_PREVISIONE.fullmatch(percorso.name)
        if not trovato or trovato.group(2) != modello:
            continue
        try:
            emissione = datetime.strptime(trovato.group(1), "%Y%m%d%H")
        except ValueError:
            continue
        try:
            completa = previsione_completa(percorso.with_suffix(""))
        except PrevisioneIlleggibile as errore:
            if illeggibili is None:
                raise
            illeggibili[emissione] = str(errore)
            continue
        if completa:
            salvate.add(emissione)
    return salvate


def inizio_di_p(manifesto: Path = MANIFESTO_CONGELAMENTO) -> tuple[date, str]:
    """Primo giorno di P (D43) e da dove viene: la prima emissione delle 00 UTC non prima di
    `congelato_utc` del manifesto di `congela_p.py`, `INIZIO_P_DI_RISERVA` senza manifesto."""
    if not manifesto.is_file():
        return INIZIO_P_DI_RISERVA, f"{manifesto.name} assente: data di riserva"
    try:
        congelato = datetime.fromisoformat(
            json.loads(manifesto.read_text(encoding="utf-8"))["congelato_utc"]
        )
    except (KeyError, TypeError, ValueError) as errore:
        raise SystemExit(f"{manifesto}: congelato_utc illeggibile ({errore!r})") from None
    if congelato.tzinfo is not None:
        congelato = congelato.astimezone(UTC).replace(tzinfo=None)
    primo = datetime(congelato.year, congelato.month, congelato.day)
    if primo < congelato:
        primo += timedelta(days=1)
    return primo.date(), (
        f"prima emissione delle 00 UTC dopo il congelamento del {congelato:%Y-%m-%d %H:%M} UTC, "
        f"{manifesto.name}"
    )


def primo_giorno_di_recupero(
    salvate: Collection[datetime], oggi: date, ora: int, inizio_p: date | None = None
) -> date:
    """Primo giorno del recupero automatico: la prima previsione salvata alle `ora` UTC, al piu'
    `GIORNI_RECUPERO_MASSIMI` giorni fa e non prima di `inizio_p` (`inizio_di_p`); senza
    previsioni, oggi. Mai dopo oggi: l'emissione del giorno si calcola sempre."""
    giorni = [istante.date() for istante in salvate if istante.hour == ora]
    primo = min(giorni) if giorni else oggi
    primo = max(primo, oggi - timedelta(days=GIORNI_RECUPERO_MASSIMI))
    return primo if inizio_p is None else min(max(primo, inizio_p), oggi)


def emissioni_candidate(
    salvate: Collection[datetime],
    oggi: date,
    ora: int,
    prima: date | None = None,
    inizio_p: date | None = None,
) -> list[datetime]:
    """Emissioni alle `ora` UTC da `prima` a oggi senza previsione salvata, dalla piu' vecchia.

    Senza `prima`: dal `primo_giorno_di_recupero` (con `inizio_p`), quindi anche un'emissione
    fallita o parziale seguita da una salvata; senza previsioni salvate, solo oggi.
    """
    if prima is None:
        prima = primo_giorno_di_recupero(salvate, oggi, ora, inizio_p)
    emissioni = [
        datetime.combine(prima + timedelta(days=giorno), time(ora))
        for giorno in range((oggi - prima).days + 1)
    ]
    return [emissione for emissione in emissioni if emissione not in salvate]


def ingressi_mancanti(
    emissione: datetime,
    n_slot: int,
    analisi: Collection[datetime],
    imerg: Collection[datetime] | None,
    mascherati: int,
) -> tuple[list[datetime], list[datetime]]:
    """Analisi IFS della finestra e slot IMERG visibili alla rete non ancora archiviati.

    Finestra di `previsione_operativa.py --emissione`; gli ultimi `mascherati` slot IMERG la
    rete non li vede, quindi non servono. `imerg` None: modello senza IMERG.
    """
    finestra = [emissione - timedelta(hours=ORE_PER_SLOT * passo) for passo in range(n_slot)]
    finestra.reverse()
    analisi_mancanti = [istante for istante in finestra if istante not in analisi]
    if imerg is None:
        return analisi_mancanti, []
    visibili = finestra[: n_slot - mascherati]
    return analisi_mancanti, [istante for istante in visibili if istante not in imerg]


def quota_mancanti(
    emissione: datetime, n_slot: int, analisi: Collection[datetime], quota: Collection[datetime]
) -> list[datetime]:
    """Istanti della finestra con l'analisi archiviata ma senza i campi in quota."""
    finestra = [emissione - timedelta(hours=ORE_PER_SLOT * passo) for passo in range(n_slot)]
    finestra.reverse()
    return [istante for istante in finestra if istante in analisi and istante not in quota]


def stampa_piano(
    configurazioni: Sequence[Path], prima: date | None, ora: int, adesso: datetime
) -> None:
    """Emissioni di P da calcolare per ogni config; in fondo le righe `DA_CALCOLARE` e `INCOMPLETA`.

    Per le config con campi in quota fra gli ingressi servono anche quelli, dall'archivio a parte.
    """
    analisi = analisi_disponibili(ARCHIVI_ANALISI)
    inizio_p, origine = inizio_di_p()
    print(f"inizio di P {inizio_p:%Y-%m-%d} ({origine}): il recupero automatico non va prima")
    imerg_per_store: dict[Path, set[datetime]] = {}
    quota_per_campi: dict[tuple[str, ...], set[datetime]] = {}
    da_calcolare: list[tuple[datetime, int]] = []
    con_ingressi_incompleti: list[tuple[datetime, int]] = []
    for indice, percorso in enumerate(configurazioni):
        config = Config.load(percorso, project_root=PROJECT_ROOT)
        modello = config.paths.models_subdir
        imerg = None
        if config.features.include_imerg:
            if config.imerg_path not in imerg_per_store:
                imerg_per_store[config.imerg_path] = leggi_imerg(config.imerg_path)[1]
            imerg = imerg_per_store[config.imerg_path]
        campi_quota = campi_quota_della_config(config)
        if campi_quota and campi_quota not in quota_per_campi:
            quota_per_campi[campi_quota] = set(analisi_disponibili([ARCHIVIO_QUOTA], campi_quota))
        illeggibili: dict[datetime, str] = {}
        salvate = previsioni_salvate(CARTELLA_PREVISIONI, modello, illeggibili)
        ultima = max((istante for istante in salvate if istante.hour == ora), default=None)
        candidate = emissioni_candidate(salvate, adesso.date(), ora, prima, inizio_p)
        print(
            f"{modello}: ultima previsione salvata delle {ora:02d} UTC "
            + (f"{ultima:%Y-%m-%d}" if ultima else "nessuna")
            + f", {len(candidate)} emissioni da valutare"
        )
        pronte, incomplete, saltate = [], [], []
        for emissione in candidate:
            if emissione in illeggibili:
                # Ne' salvata ne' incompleta: niente ricalcolo (e quarantena) finche' non si legge.
                saltate.append(emissione)
                print(f"  {emissione:%Y-%m-%dT%H} saltata: {illeggibili[emissione]}")
                continue
            analisi_mancanti, imerg_mancanti = ingressi_mancanti(
                emissione,
                config.windows.input_slots,
                analisi,
                imerg,
                config.features.imerg_mascherati_valutazione,
            )
            senza_quota = (
                quota_mancanti(
                    emissione, config.windows.input_slots, analisi, quota_per_campi[campi_quota]
                )
                if campi_quota
                else []
            )
            dettagli = []
            if analisi_mancanti:
                dettagli.append(f"analisi IFS {elenca(analisi_mancanti)}")
            if senza_quota:
                dettagli.append(f"campi in quota IFS {elenca(senza_quota)}")
            if imerg_mancanti:
                dettagli.append(f"IMERG {elenca(imerg_mancanti)}")
            pronta = (
                not analisi_mancanti
                and not senza_quota
                and len(imerg_mancanti) <= IMERG_MANCANTI_TOLLERATI
            )
            (pronte if pronta else incomplete).append(emissione)
            print(
                f"  {emissione:%Y-%m-%dT%H} {'da calcolare' if pronta else 'ingressi incompleti'}"
                + (f" (mancano: {'; '.join(dettagli)})" if dettagli else "")
            )
        # Un'emissione passata non calcolata resta nel piano finche' e' nella finestra.
        primo_automatico = primo_giorno_di_recupero(salvate, adesso.date(), ora, inizio_p)
        for emissione in sorted([*incomplete, *saltate]):
            if emissione.date() >= adesso.date():
                continue
            fino = emissione.date() + timedelta(days=GIORNI_RECUPERO_MASSIMI)
            quando = (
                f"il recupero automatico la ritenta fino al {fino:%d/%m}, poi"
                if emissione.date() >= primo_automatico
                else "e' fuori dal recupero automatico:"
            )
            motivo = "il file si legge" if emissione in saltate else "gli ingressi sono archiviati"
            print(
                f"ATTENZIONE: {emissione:%Y-%m-%dT%H} non calcolata: {quando} calcolarla con "
                f"-Da {emissione:%Y-%m-%d} (giornata_p.ps1) quando {motivo}"
            )
        da_calcolare += [(emissione, indice) for emissione in pronte]
        con_ingressi_incompleti += [(emissione, indice) for emissione in incomplete]
    for emissione, indice in sorted(da_calcolare):
        print(f"DA_CALCOLARE {indice} {emissione:%Y-%m-%dT%H}")
    # " oggi" se e' l'emissione di oggi gia' passata: per la prima config giornata_p.ps1 esce con 1.
    for emissione, indice in sorted(con_ingressi_incompleti):
        oggi = emissione.date() == adesso.date() and emissione <= adesso
        print(f"INCOMPLETA {indice} {emissione:%Y-%m-%dT%H}" + (" oggi" if oggi else ""))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--da",
        type=date.fromisoformat,
        help=f"primo giorno UTC del controllo (default: {GIORNI_CONTROLLO} giorni fa)",
    )
    parser.add_argument("--recupera", action="store_true", help="esegue i comandi di recupero")
    parser.add_argument(
        "--piano",
        type=Path,
        nargs="+",
        metavar="CONFIG",
        help="elenca le emissioni di P da calcolare per queste config",
    )
    parser.add_argument(
        "--prima-emissione",
        type=date.fromisoformat,
        help=(
            f"con --piano: primo giorno (default: gli ultimi {GIORNI_RECUPERO_MASSIMI} giorni, "
            "non prima della prima previsione salvata ne' dell'inizio di P)"
        ),
    )
    parser.add_argument("--ora-emissione", type=int, choices=ORE_ANALISI, default=0)
    args = parser.parse_args()
    adesso = datetime.now(UTC).replace(tzinfo=None)
    if args.piano:
        if args.da or args.recupera:
            parser.error("--piano non va con --da o --recupera")
        stampa_piano(args.piano, args.prima_emissione, args.ora_emissione, adesso)
        return
    if args.prima_emissione:
        parser.error("--prima-emissione vale solo con --piano")

    primo_giorno = args.da or (adesso.date() - timedelta(days=GIORNI_CONTROLLO))
    inizio = datetime.combine(primo_giorno, time())
    buchi = cerca_buchi(inizio, adesso)
    stampa_buchi(buchi, inizio, adesso)
    # Data locale come il supervisore, per `--to` di scarica_imerg.py.
    comandi = comandi_recupero(buchi, date.today())
    if buchi.vuoto:
        print("nessun buco oltre la latenza normale")
    elif comandi:
        print("comandi di recupero (dalla radice del progetto):")
        for comando in comandi:
            print(f"  {testo_comando(comando)}")
    if args.recupera and comandi:
        for comando in comandi:
            print(f"uscita {esegui(comando)}", flush=True)
        adesso = datetime.now(UTC).replace(tzinfo=None)
        buchi = cerca_buchi(inizio, adesso)
        print("dopo il recupero:")
        stampa_buchi(buchi, inizio, adesso)
    raise SystemExit(0 if buchi.vuoto else 1)


if __name__ == "__main__":
    main()
