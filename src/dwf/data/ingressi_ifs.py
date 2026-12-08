"""Finestre con gli ingressi che H riceve in esercizio: analisi IFS corrette, non ERA5.

Le analisi IFS stanno in uno store con lo stesso reticolo di ERA5 ma un proprio asse degli
istanti (`converti_archivio_ifs.py`); qui si allineano per `valid_time` agli slot ERA5.
Nei primi `ingressi` slot di ogni finestra i campi d'ingresso vengono da IFS, corretti con
lo scarto medio IFS - ERA5 (A1) se dato; il resto (bersagli, pioggia e neve cadute, che le
analisi non hanno, IMERG) resta quello del lettore ERA5.

Le differenze IFS - ERA5 salvate da `scripts/costruisci_differenze_ifs.py` servono invece
all'aumento dei dati in addestramento (`LettoreDifferenzeIfs`, prova B del todo A13).

Un modello con `features.correzione_ifs_canali` (todo A26) riceve le analisi grezze e, accanto, la
correzione mensile (`CorrezioneMensileIfs`): `ingressi_ifs_del_modello` sceglie per ogni modello
come la validazione dell'addestramento.

Uso:
    lettore = LettoreIngressiIfs(build_reader(config, layout), store_ifs, variabili,
                                 ingressi=config.windows.input_slots, correzione=npz)
    inizi = lettore.inizi_coperti(sample_starts(config, fold, "val"))
    lettore, mensile = ingressi_ifs_del_modello(config, base, variabili, correzione=npz)
    dataset = WeatherWindowDataset(..., correzione_ifs=mensile, ingressi_ifs=True)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from dwf.data.features import to_working_units
from dwf.data.operational import EXTENSION_FIELDS

# Le variabili il cui scarto IFS - ERA5 spiega tre quarti del peggioramento con ingressi IFS
# (todo A13); la quarta, `tcc`, nella prova A lascia il posto alle nuvole da satellite.
VARIABILI_DIFFERENZE = ("t2m", "u10", "v10")
PASSO_ORE = 6
# Periodo della distanza fra giorni dell'anno nel peso stagionale delle differenze.
GIORNI_ANNO = 365.25
# Mesi della correzione mensile (`CorrezioneMensileIfs`).
MESI = 12
# Vale 1 per ogni istante solo a costruzione finita: in uno store interrotto i blocchi non
# ancora scritti si leggerebbero come NaN.
VARIABILE_SCRITTO = "scritto"
# Campi in quota (u/v 850-700, q850): solo nello store IFS `_quota` accanto, che ripete i canali di
# quello di base negli istanti che li hanno tutti (`converti_campi_quota_ifs.py`), e solo nella
# correzione `_quota` accanto (`stima_correzione_ifs.py --quota`).
CAMPI_QUOTA = tuple(EXTENSION_FIELDS)
SUFFISSO_QUOTA = "_quota"


class IngressiIfsError(RuntimeError):
    """Gli ingressi IFS mancano o non sono allineati agli slot richiesti."""


def campi_quota_della_config(config: Any) -> tuple[str, ...]:
    """Campi in quota fra gli ingressi: in `variables.pressure`, tolte le variabili escluse."""
    pressione = {voce.spec.short_name for voce in config.variables.pressure}
    escluse = set(config.features.exclude_input_variables)
    return tuple(nome for nome in CAMPI_QUOTA if nome in pressione and nome not in escluse)


def _accanto_quota(percorso: Path) -> Path:
    percorso = Path(percorso)
    if percorso.stem.endswith(SUFFISSO_QUOTA):
        return percorso
    return percorso.with_name(f"{percorso.stem}{SUFFISSO_QUOTA}{percorso.suffix}")


def store_ifs_per_variabili(store: Path, variabili: Sequence[str]) -> Path:
    """Lo store `_quota` accanto se fra le variabili ci sono campi in quota, altrimenti `store`."""
    return _accanto_quota(store) if set(variabili) & set(CAMPI_QUOTA) else Path(store)


def correzione_ifs_per_variabili(
    correzione: Path | None, variabili: Sequence[str]
) -> Path | None:
    """Come `store_ifs_per_variabili` per il file della correzione; None (nessuna) resta None."""
    if correzione is None or not set(variabili) & set(CAMPI_QUOTA):
        return correzione
    return _accanto_quota(correzione)


class LettoreIngressiIfs:
    """Lettore di finestre con ingressi IFS e bersagli ERA5; stessa interfaccia del lettore Zarr.

    Con campi in quota fra le variabili legge store e correzione `_quota` accanto a quelli dati
    (`percorso_store`, `percorso_correzione`); senza, proprio quelli dati. Per un modello con la
    griglia globale `globale` e' un `dwf.data.era5_globale.LettoreEra5Globale` sullo store delle
    analisi IFS a 2 gradi: con ingressi IFS anche la griglia globale riceve analisi IFS (decisione
    dell'autore 08/12), e senza di esso i campi globali non si leggono.
    """

    def __init__(
        self,
        base: Any,
        store_ifs: Path,
        variabili: Sequence[str],
        *,
        ingressi: int,
        correzione: Path | None = None,
        globale: Any | None = None,
    ) -> None:
        self._base = base
        self._store_ifs_path = Path(store_ifs)
        self._variabili = tuple(variabili)
        self._ingressi = int(ingressi)
        self._correzione_path = None if correzione is None else Path(correzione)
        self._globale = globale
        self._apri()

    @property
    def percorso_store(self) -> Path:
        return store_ifs_per_variabili(self._store_ifs_path, self._variabili)

    @property
    def percorso_correzione(self) -> Path | None:
        return correzione_ifs_per_variabili(self._correzione_path, self._variabili)

    def _apri(self) -> None:
        import pandas as pd
        import xarray as xr

        quota = [nome for nome in self._variabili if nome in CAMPI_QUOTA]
        if quota and not self.percorso_store.exists():
            raise IngressiIfsError(
                f"Store IFS con i campi in quota assente: {self.percorso_store} "
                "(scripts/converti_campi_quota_ifs.py)"
            )
        self._store = xr.open_zarr(self.percorso_store, consolidated=True, chunks=None)
        mancanti = [nome for nome in self._variabili if nome not in self._store]
        if mancanti:
            raise IngressiIfsError(f"Variabili assenti dallo store IFS: {mancanti}")
        tempi = pd.to_datetime(self._store.valid_time.values).to_pydatetime()
        self._indice: dict[datetime, int] = {
            tempo: posizione for posizione, tempo in enumerate(tempi)
        }
        self._ore: list[int] = []
        self._scarti: dict[str, np.ndarray] = {}
        correzione = self.percorso_correzione
        if correzione is not None:
            if quota and not correzione.exists():
                raise IngressiIfsError(
                    f"Correzione IFS - ERA5 con i campi in quota assente: {correzione} "
                    "(scripts/stima_correzione_ifs.py --quota)"
                )
            dati = np.load(correzione)
            self._ore = [int(ora) for ora in dati["ore"]]
            self._scarti = {
                str(nome): dati["scarto"][posizione]
                for posizione, nome in enumerate(dati["variabili"])
            }
            scoperti = [nome for nome in quota if nome not in self._scarti]
            if scoperti:
                raise IngressiIfsError(f"La correzione {correzione} non copre {scoperti}")

    def __getstate__(self) -> dict[str, Any]:
        stato = self.__dict__.copy()
        stato.pop("_store", None)
        return stato

    def __setstate__(self, stato: dict[str, Any]) -> None:
        self.__dict__.update(stato)
        self._apri()

    def __getattr__(self, nome: str) -> Any:
        # Solo per gli attributi non definiti qui: reticolo, statici, istanti dello store ERA5.
        if nome.startswith("__") or nome == "_base":
            raise AttributeError(nome)
        return getattr(self._base, nome)

    @property
    def lettore_globale(self) -> Any:
        return self._base.lettore_globale if self._globale is None else self._globale

    def campi_globali(self, start: int, length: int) -> dict[str, np.ndarray]:
        """Campi globali a 2 gradi degli slot chiesti (quelli d'ingresso) dallo store IFS globale;
        l'ERA5 globale non si mescola agli ingressi IFS."""
        if self._globale is None:
            raise IngressiIfsError(
                "Ingressi IFS per un modello con la griglia globale: manca lo store delle analisi "
                "IFS globali (globale=, Config.ifs_globale_path)"
            )
        return self._globale.finestra(start, length)

    @property
    def riquadro_globale(self) -> np.ndarray:
        return self.lettore_globale.riquadro

    def _posizioni_ifs(self, start: int, length: int) -> list[int]:
        posizioni = []
        for slot in range(start, start + length):
            istante = self._base.valid_time(slot)
            if istante not in self._indice:
                raise IngressiIfsError(f"Analisi IFS assente per {istante:%Y-%m-%d %H} UTC")
            posizioni.append(self._indice[istante])
        return posizioni

    def inizi_coperti(self, inizi: Sequence[int], *, controlla: str = "t2m") -> list[int]:
        """Gli inizi i cui slot d'ingresso hanno tutti un'analisi IFS con valori finiti e, con lo
        store IFS globale, scritta anche li'."""
        punto = self._store[controlla].isel(
            latitude=self._store.sizes["latitude"] // 2,
            longitude=self._store.sizes["longitude"] // 2,
        )
        finiti = np.isfinite(np.asarray(punto.values))
        validi = {
            tempo for tempo, posizione in self._indice.items() if bool(finiti[posizione])
        }
        coperti = [
            inizio
            for inizio in inizi
            if all(
                self._base.valid_time(slot) in validi
                for slot in range(inizio, inizio + self._ingressi)
            )
        ]
        if self._globale is None:
            return coperti
        scoperti = set(self._globale.inizi_non_scritti(coperti, self._ingressi))
        return [inizio for inizio in coperti if inizio not in scoperti]

    def read_window(self, start: int, length: int) -> dict[str, np.ndarray]:
        """Finestra ERA5 con i primi `ingressi` slot dei campi d'ingresso presi da IFS."""
        finestra = dict(self._base.read_window(start, length))
        quanti = min(length, self._ingressi)
        posizioni = self._posizioni_ifs(start, quanti)
        ore = [self._base.valid_time(start + passo).hour for passo in range(quanti)]
        for nome in self._variabili:
            ifs = to_working_units(
                nome,
                np.asarray(self._store[nome].isel(slot=posizioni).values, dtype=np.float32),
            )
            if nome in self._scarti:
                ifs = ifs - self._scarti[nome][[self._ore.index(ora) for ora in ore]]
            if not np.isfinite(ifs).all():
                raise IngressiIfsError(f"Valori non finiti in {nome} IFS dallo slot {start}")
            # Copia: il lettore ERA5 tiene la finestra in cache e non va modificata.
            unita = finestra[nome].copy()
            unita[:quanti] = ifs
            finestra[nome] = unita
        return finestra


class LettoreDifferenzeIfs:
    """Sequenze consecutive di campi IFS - ERA5 per l'aumento dei dati in addestramento.

    Lo store ha un asse `istante` con la coordinata `valid_time` e il segno di fine costruzione
    `VARIABILE_SCRITTO`. Una sequenza e' fatta di `lunghezza` istanti consecutivi a 6 ore e si
    estrae fra quelle che iniziano all'ora UTC richiesta: l'errore delle analisi dipende
    dall'ora, e sommato a una finestra che inizia a un'altra ora finirebbe sugli slot sbagliati.
    A richiesta si preferiscono anche le sequenze della stagione della finestra.
    """

    def __init__(
        self,
        store: Path,
        *,
        lunghezza: int,
        forma: tuple[int, int],
        ore: Sequence[int],
        variabili: Sequence[str] = VARIABILI_DIFFERENZE,
    ) -> None:
        self._store_path = Path(store)
        self.lunghezza = int(lunghezza)
        self._forma = (int(forma[0]), int(forma[1]))
        self._ore = tuple(sorted({int(ora) for ora in ore}))
        self.variabili = tuple(variabili)
        if self._ore != tuple(range(0, 24, PASSO_ORE)):
            raise IngressiIfsError(f"Servono slot ogni {PASSO_ORE} ore, non {list(self._ore)}")
        self._apri()

    def _apri(self) -> None:
        import pandas as pd
        import xarray as xr

        if not self._store_path.exists():
            raise IngressiIfsError(f"Store delle differenze IFS - ERA5 assente: {self._store_path}")
        self._store = xr.open_zarr(self._store_path, consolidated=True, chunks=None)
        mancanti = [nome for nome in self.variabili if nome not in self._store]
        if mancanti:
            raise IngressiIfsError(f"Variabili assenti dallo store delle differenze: {mancanti}")
        scritto = self._store.get(VARIABILE_SCRITTO)
        if scritto is None or not (np.asarray(scritto.values) == 1).all():
            raise IngressiIfsError(
                f"Store delle differenze incompleto, da ricostruire: {self._store_path}"
            )
        forma = (int(self._store.sizes["latitude"]), int(self._store.sizes["longitude"]))
        if forma != self._forma:
            raise IngressiIfsError(
                f"Reticolo delle differenze {forma}, delle finestre {self._forma}"
            )

        tempi = pd.DatetimeIndex(pd.to_datetime(self._store.valid_time.values))
        if not (tempi.is_monotonic_increasing and tempi.is_unique):
            raise IngressiIfsError("Istanti dello store delle differenze non ordinati o ripetuti")
        ore = tempi.hour.to_numpy()
        if not (np.isin(ore, self._ore).all() and (tempi.minute == 0).all()):
            raise IngressiIfsError(f"Istanti delle differenze fuori dagli slot a {PASSO_ORE} ore")
        # Istanti unici e sugli slot: la sequenza e' completa se il primo e l'ultimo distano
        # esattamente lunghezza - 1 passi.
        quanti = max(0, len(tempi) - self.lunghezza + 1)
        valori = tempi.to_numpy()
        complete = (valori[self.lunghezza - 1 :] - valori[:quanti]) == np.timedelta64(
            PASSO_ORE * (self.lunghezza - 1), "h"
        )
        self._inizi = {ora: np.flatnonzero(complete & (ore[:quanti] == ora)) for ora in self._ore}
        giorni = tempi.dayofyear.to_numpy().astype(np.float64)
        self._giorni = {ora: giorni[inizi] for ora, inizi in self._inizi.items()}
        vuote = [ora for ora, inizi in self._inizi.items() if not inizi.size]
        if vuote:
            raise IngressiIfsError(
                f"Nessuna sequenza di {self.lunghezza} differenze consecutive alle ore {vuote} UTC"
            )

    def __getstate__(self) -> dict[str, Any]:
        stato = self.__dict__.copy()
        stato.pop("_store", None)
        return stato

    def __setstate__(self, stato: dict[str, Any]) -> None:
        self.__dict__.update(stato)
        self._apri()

    @property
    def sequenze_per_ora(self) -> dict[int, int]:
        return {ora: int(inizi.size) for ora, inizi in self._inizi.items()}

    def sequenza(
        self,
        ora: int,
        generatore: np.random.Generator,
        *,
        giorno_dell_anno: float | None = None,
        sigma_giorni: float = 0.0,
    ) -> dict[str, np.ndarray]:
        """Differenze `(lunghezza, H, W)` per variabile, da una sequenza a caso di quell'ora.

        Con `sigma_giorni` > 0 ogni sequenza pesa exp(-0.5 (d / sigma)^2), d la distanza
        circolare fra `giorno_dell_anno` e il giorno dell'anno del suo primo istante.
        """
        inizi = self._inizi.get(int(ora))
        if inizi is None:
            raise IngressiIfsError(f"Nessuna sequenza di differenze alle {ora:02d} UTC")
        probabilita = self._probabilita(int(ora), giorno_dell_anno, sigma_giorni)
        # Senza peso la stessa estrazione di prima: stesse chiamate al generatore.
        if probabilita is None:
            scelta = generatore.integers(inizi.size)
        else:
            scelta = generatore.choice(inizi.size, p=probabilita)
        inizio = int(inizi[int(scelta)])
        fetta = slice(inizio, inizio + self.lunghezza)
        return {
            nome: np.asarray(self._store[nome].isel(istante=fetta).values, dtype=np.float32)
            for nome in self.variabili
        }

    def _probabilita(
        self, ora: int, giorno_dell_anno: float | None, sigma_giorni: float
    ) -> np.ndarray | None:
        """Probabilita' stagionali delle sequenze di quell'ora; None = estrazione uniforme."""
        if sigma_giorni <= 0:
            return None
        if giorno_dell_anno is None:
            raise IngressiIfsError("Il peso stagionale richiede il giorno dell'anno")
        distanza = np.abs(self._giorni[ora] - float(giorno_dell_anno)) % GIORNI_ANNO
        distanza = np.minimum(distanza, GIORNI_ANNO - distanza)
        pesi = np.exp(-0.5 * (distanza / sigma_giorni) ** 2)
        totale = pesi.sum()
        # Pesi tutti sotto il minimo rappresentabile (sigma minuscola lontano dai dati).
        if totale == 0.0:
            return None
        return pesi / totale


class CorrezioneMensileIfs:
    """Correzione IFS -> ERA5 da sommare all'analisi grezza, per variabile, cella, ora UTC e
    giorno dell'anno (todo A26).

    Il file di `scripts/stima_correzione_mensile.py` ha lo scarto medio IFS - ERA5 di ogni mese,
    stimato sui tre mesi centrati su di esso, per ora UTC; fra i centri dei mesi si interpola
    linearmente.
    """

    def __init__(self, percorso: Path, variabili: Sequence[str], forma: tuple[int, int]) -> None:
        percorso = Path(percorso)
        if not percorso.exists():
            raise IngressiIfsError(
                f"Correzione mensile IFS - ERA5 assente: {percorso} "
                "(scripts/stima_correzione_mensile.py)"
            )
        with np.load(percorso) as dati:
            nomi = [str(nome) for nome in dati["variabili"]]
            ore = tuple(int(ora) for ora in dati["ore"])
            mancanti = [nome for nome in variabili if nome not in nomi]
            if mancanti:
                raise IngressiIfsError(f"La correzione mensile {percorso} non copre {mancanti}")
            if ore != tuple(range(0, 24, PASSO_ORE)):
                raise IngressiIfsError(
                    f"Ore della correzione mensile {list(ore)}: servono slot ogni {PASSO_ORE} ore"
                )
            scarto = dati["scarto"]
            attesa = (len(nomi), MESI, len(ore), int(forma[0]), int(forma[1]))
            if scarto.shape != attesa:
                raise IngressiIfsError(
                    f"Correzione mensile di forma {scarto.shape}, attesa {attesa}"
                )
            self._scarti = {
                nome: np.ascontiguousarray(scarto[nomi.index(nome)], dtype=np.float32)
                for nome in variabili
            }
        self.variabili = tuple(variabili)
        self._ore = ore

    def correzione(self, nome: str, riferimento: datetime) -> np.ndarray:
        """`(ore del giorno, H, W)`: la correzione all'ora UTC di `riferimento` e a quelle degli
        slot precedenti, in quest'ordine (lag 0, 1, 2, 3)."""
        mensile = self._scarti[nome]
        # 0 al centro di gennaio, 1 al centro di febbraio...
        posizione = (riferimento.timetuple().tm_yday - 0.5) / GIORNI_ANNO * MESI - 0.5
        primo = math.floor(posizione)
        peso = np.float32(posizione - primo)
        indici = [
            self._ore.index((riferimento.hour - PASSO_ORE * lag) % 24)
            for lag in range(len(self._ore))
        ]
        prima, dopo = mensile[primo % MESI][indici], mensile[(primo + 1) % MESI][indici]
        return -((np.float32(1.0) - peso) * prima + peso * dopo)


def correzione_mensile_del_modello(
    config: Any, variabili: Sequence[str], forma: tuple[int, int]
) -> CorrezioneMensileIfs | None:
    """La correzione mensile che il modello di `config` riceve accanto alle analisi IFS grezze
    delle `variabili` di stato (`features.correzione_ifs_canali`); None per i modelli che le
    ricevono corrette con lo scarto medio (A1)."""
    if not config.features.correzione_ifs_canali:
        return None
    return CorrezioneMensileIfs(config.correzione_ifs_mensile_path, variabili, forma)


def ingressi_ifs_del_modello(
    config: Any, base: Any, variabili: Sequence[str], *, correzione: Path | None
) -> tuple[LettoreIngressiIfs, CorrezioneMensileIfs | None]:
    """Lettore con le analisi IFS nelle `variabili` d'ingresso come le riceve il modello di
    `config`, e la correzione mensile da dare al dataset insieme a `ingressi_ifs=True`.

    Con `features.correzione_ifs_canali` le analisi restano grezze e la correzione mensile va
    accanto, come nella validazione dell'addestramento (`dwf.train`): `correzione` non si usa.
    Senza, sono corrette con lo scarto medio `correzione` (A1, come in P) e la mensile e' None.
    Con la griglia globale (`features.include_era5_globale`) anche questa riceve le analisi IFS, a
    2 gradi da `Config.ifs_globale_path`, come nella validazione dell'addestramento; le finestre
    con uno slot d'ingresso non scritto li' restano fuori da `inizi_coperti`.
    """
    mensile = correzione_mensile_del_modello(config, variabili, base.shape)
    globale = None
    if config.features.include_era5_globale:
        # Import qui: `dwf.data.era5_globale` importa questo modulo.
        from dwf.data.era5_globale import LettoreEra5Globale

        globale = LettoreEra5Globale(
            config.ifs_globale_path, tempi_regionali=base.lettore_globale.tempi
        )
    lettore = LettoreIngressiIfs(
        base,
        config.ifs_store_path,
        variabili,
        ingressi=config.windows.input_slots,
        correzione=None if mensile is not None else correzione,
        globale=globale,
    )
    return lettore, mensile


__all__ = [
    "CAMPI_QUOTA",
    "GIORNI_ANNO",
    "MESI",
    "PASSO_ORE",
    "SUFFISSO_QUOTA",
    "VARIABILE_SCRITTO",
    "VARIABILI_DIFFERENZE",
    "CorrezioneMensileIfs",
    "IngressiIfsError",
    "LettoreDifferenzeIfs",
    "LettoreIngressiIfs",
    "campi_quota_della_config",
    "correzione_ifs_per_variabili",
    "correzione_mensile_del_modello",
    "ingressi_ifs_del_modello",
    "store_ifs_per_variabili",
]
