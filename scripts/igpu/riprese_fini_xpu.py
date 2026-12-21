"""Riprese fini per l'addestramento sulla iGPU, senza toccare dwf: si sostituisce
`dwf.train.run_epoch` con un involucro che salva in `ztemp/riprese_fini/`:

- a fine addestramento di un'epoca, lo stato completo (pesi, ottimizzatore, scheduler, EMA,
  generatori) e il risultato. Dopo una caduta in validazione la ripresa dallo snapshot a meta' epoca
  (l'ultimo e' un intervallo prima della fine, nessuno all'ultimo passo) non rifa' quei passi:
  ritrova lo stato esatto di fine addestramento. Vale solo se i pesi da cui si riparte sono quelli
  dell'ultimo snapshot scritto da chi ha salvato (impronta dei pesi), cioe' la stessa traiettoria;
- in validazione, il contributo di ogni lotto (perdita, componenti, metriche leggibili, totali di
  precipitazione) in un file per epoca, fase e impronta dei pesi valutati. Una ripresa salta i lotti
  gia' fatti; il risultato si ricompone con le stesse somme, nello stesso ordine, di `run_epoch`.

Senza questo la validazione (2 x 200 lotti, ~37 min) deve stare tutta fra due cadute del driver,
che arrivano in media ogni ~10 min di calcolo: un ciclo senza fine (20/12).
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import random
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch

import dwf.train as addestramento

RADICE = Path(__file__).resolve().parents[2]
CARTELLA = Path(os.environ.get("RIPRESE_FINI_CARTELLA", RADICE / "ztemp" / "riprese_fini"))
_ORIGINALE = addestramento.run_epoch
_FIRMA = inspect.signature(_ORIGINALE)
_ORIGINALI = {
    "precipitation_validation_totals": addestramento.precipitation_validation_totals,
    "readable_validation_metrics": addestramento.readable_validation_metrics,
    "_errore_t2m_fine": addestramento._errore_t2m_fine,
}
# Contributi del lotto in corso, raccolti dalle funzioni sostituite; None fuori dalla validazione
# fine.
_lotto_in_corso: dict[str, Any] | None = None


def scrivi(testo: str) -> None:
    print(f"[riprese {time.strftime('%H:%M:%S')}] {testo}", file=sys.stderr, flush=True)


def impronta(rete: torch.nn.Module) -> str:
    """Impronta dei byte di tutto lo stato della rete (parametri e buffer)."""
    somma = hashlib.blake2b(digest_size=16)
    for nome, valore in rete.state_dict().items():
        somma.update(nome.encode())
        somma.update(
            valore.detach().to("cpu").contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        )
    return somma.hexdigest()


def contesto(avanzamento: Any) -> tuple[int, int] | None:
    """Epoca e fase dalla chiusura di `avanzamento` creata da `train_fold`."""
    codice = getattr(avanzamento, "__code__", None)
    chiusura = getattr(avanzamento, "__closure__", None)
    if codice is None or chiusura is None:
        return None
    variabili = dict(
        zip(codice.co_freevars, (cella.cell_contents for cella in chiusura), strict=True)
    )
    if not isinstance(variabili.get("epoca"), int) or not isinstance(variabili.get("fase"), int):
        return None
    return variabili["epoca"], variabili["fase"]


def su_cpu(valore: Any) -> Any:
    if isinstance(valore, torch.Tensor):
        return valore.detach().to("cpu").clone()
    if isinstance(valore, dict):
        return {chiave: su_cpu(voce) for chiave, voce in valore.items()}
    if isinstance(valore, list):
        return [su_cpu(voce) for voce in valore]
    if isinstance(valore, tuple):
        return tuple(su_cpu(voce) for voce in valore)
    return valore


def scrivi_atomico(percorso: Path, contenuto: dict[str, Any]) -> None:
    provvisorio = percorso.with_suffix(".provvisorio")
    with open(provvisorio, "wb") as file:
        torch.save(contenuto, file)
        file.flush()
        os.fsync(file.fileno())
    os.replace(provvisorio, percorso)


def pulisci_altre_epoche(epoca: int) -> None:
    for percorso in CARTELLA.glob("*_e*"):
        if not percorso.name.startswith(
            (f"fine_addestramento_e{epoca}.", f"validazione_e{epoca}_")
        ):
            percorso.unlink(missing_ok=True)


# --- fine addestramento
# ----------------------------------------------------------------------------


def _addestramento(argomenti: dict[str, Any], epoca: int) -> tuple[float, dict[str, float]]:
    rete = argomenti["network"]
    loader = argomenti["loader"]
    ottimizzatore = argomenti["optimizer"]
    scheduler = argomenti["scheduler"]
    media = argomenti["media"]
    dispositivo = argomenti["device"]
    file = CARTELLA / f"fine_addestramento_e{epoca}.pt"
    CARTELLA.mkdir(parents=True, exist_ok=True)
    pulisci_altre_epoche(epoca)
    impronta_ingresso = impronta(rete)

    if argomenti["ripresa"] is not None and file.exists():
        try:
            salvato = torch.load(file, map_location="cpu", weights_only=False)
            valido = (
                salvato["epoca"] == epoca
                and salvato["passi"] == len(loader)
                and salvato["impronta_partenza"] == impronta_ingresso
                and (salvato["scheduler"] is None) == (scheduler is None)
                and (salvato["media"] is None) == (media is None)
            )
        except Exception as errore:  # file illeggibile: si rifa' l'addestramento, come senza
            scrivi(f"stato di fine addestramento illeggibile ({errore!r}): si rifanno i passi")
            valido = False
        if valido:
            try:
                rete.load_state_dict(salvato["rete"])
                ottimizzatore.load_state_dict(salvato["ottimizzatore"])
                if scheduler is not None:
                    scheduler.load_state_dict(salvato["scheduler"])
                if media is not None:
                    media.ombra = {
                        nome: valore.to(dispositivo)
                        for nome, valore in salvato["media"]["ombra"].items()
                    }
                    media.passi = salvato["media"]["passi"]
                torch.set_rng_state(salvato["generatori"]["torch"])
                np.random.set_state(salvato["generatori"]["numpy"])
                random.setstate(salvato["generatori"]["python"])
                if salvato["generatori"]["xpu"] is not None:
                    torch.xpu.set_rng_state(salvato["generatori"]["xpu"], dispositivo)
            except Exception:
                # Stato gia' toccato a meta': non si puo' proseguire. Il file si scarta perche' la
                # prossima ripresa rifaccia i passi invece di ricadere qui.
                file.replace(file.with_suffix(".scartato"))
                raise
            # Il campionatore va avanti come se i lotti saltati fossero stati letti: consuma il
            # salto pendente della ripresa e il giro dell'epoca, come avrebbe fatto il loader.
            campionatore = getattr(loader, "batch_sampler", None)
            if campionatore is not None:
                for _ in campionatore:
                    pass
            rete.train(True)
            if argomenti["avanzamento"] is not None:
                argomenti["avanzamento"](len(loader))
            scrivi(f"epoca {epoca}: stato di fine addestramento ripristinato, passi non rifatti")
            return salvato["risultato"]
        scrivi(
            f"epoca {epoca}: stato di fine addestramento non di questa traiettoria, "
            "si rifanno i passi"
        )

    # L'impronta che una ripresa trovera' e' quella dell'ultimo snapshot scritto: alla partenza, o
    # quella dei pesi a ogni snapshot di questa esecuzione.
    partenza = {"impronta": impronta_ingresso}
    parziale = argomenti["parziale"]
    if parziale is not None:

        def parziale_seguito(passi: int, perdite: list[list[float]], nomi: list[str]) -> None:
            parziale(passi, perdite, nomi)
            partenza["impronta"] = impronta(rete)

        argomenti = {**argomenti, "parziale": parziale_seguito}

    risultato = _ORIGINALE(**argomenti)

    xpu = dispositivo is not None and dispositivo.type == "xpu"
    try:
        scrivi_atomico(
            file,
            {
                "epoca": epoca,
                "passi": len(loader),
                "impronta_partenza": partenza["impronta"],
                "rete": su_cpu(rete.state_dict()),
                "ottimizzatore": su_cpu(ottimizzatore.state_dict()),
                "scheduler": scheduler.state_dict() if scheduler is not None else None,
                "media": (
                    {"ombra": su_cpu(media.ombra), "passi": media.passi}
                    if media is not None
                    else None
                ),
                "generatori": {
                    "torch": torch.get_rng_state(),
                    "numpy": np.random.get_state(),
                    "python": random.getstate(),
                    "xpu": torch.xpu.get_rng_state(dispositivo) if xpu else None,
                },
                "risultato": risultato,
            },
        )
        scrivi(f"epoca {epoca}: stato di fine addestramento salvato")
    except Exception as errore:  # come gli snapshot del progetto: non ferma mai la corsa
        scrivi(f"epoca {epoca}: stato di fine addestramento non salvato ({errore!r})")
    return risultato


# --- validazione lotto per lotto
# -------------------------------------------------------------------


def _precipitazione(*argomenti: Any, **nominali: Any) -> Any:
    totali = _ORIGINALI["precipitation_validation_totals"](*argomenti, **nominali)
    if _lotto_in_corso is not None:
        _lotto_in_corso["precipitazione"] = {
            nome: [somma, punti] for nome, (somma, punti) in totali.items()
        }
    return totali


def _errore_fine(*argomenti: Any, **nominali: Any) -> Any:
    errore, punti = _ORIGINALI["_errore_t2m_fine"](*argomenti, **nominali)
    if _lotto_in_corso is not None:
        _lotto_in_corso["fini"] = {"innesto_t2m_mae": [errore, punti]}
    return errore, punti


def _leggibili(*argomenti: Any, **nominali: Any) -> Any:
    metriche = _ORIGINALI["readable_validation_metrics"](*argomenti, **nominali)
    if _lotto_in_corso is not None:
        _lotto_in_corso["leggibili"] = dict(metriche)
    return metriche


class _Osservato:
    """Il criterio o la perdita dell'innesto veri; annota i nomi delle componenti che restituiscono
    (sotto `chiave`), nell'ordine in cui `run_epoch` le unisce."""

    def __init__(self, vero: Any, chiave: str) -> None:
        self._vero = vero
        self._chiave = chiave

    def __call__(self, *argomenti: Any, **nominali: Any) -> Any:
        risultato = self._vero(*argomenti, **nominali)
        if _lotto_in_corso is not None:
            # Il criterio restituisce una LossBreakdown, l'innesto (perdita, termini).
            termini = risultato.components if self._chiave == "nomi_criterio" else risultato[1]
            _lotto_in_corso[self._chiave] = list(termini)
        return risultato

    def __getattr__(self, nome: str) -> Any:
        return getattr(self._vero, nome)


class _UnLotto:
    """Un solo lotto, senza tenerne un riferimento mentre `run_epoch` lo usa."""

    def __init__(self, lotto: Any) -> None:
        self._lotto = [lotto]

    def __iter__(self) -> Iterator[Any]:
        yield self._lotto.pop()


def _lotti_restanti(loader: Any, fatti: int) -> Iterator[Any]:
    campionatore = getattr(loader, "batch_sampler", None)
    if fatti and hasattr(campionatore, "salta_lotti"):
        campionatore.salta_lotti(fatti)  # i lotti gia' fatti non si leggono nemmeno
        yield from loader
        return
    for indice, lotto in enumerate(loader):
        if indice >= fatti:
            yield lotto


def leggi_contributi(file: Path) -> list[dict[str, Any]]:
    if not file.exists():
        return []
    contributi = []
    for riga in file.read_text(encoding="utf-8").splitlines():
        try:
            contributi.append(json.loads(riga))
        except json.JSONDecodeError:
            break  # ultima riga troncata da una caduta durante la scrittura
    return contributi


def ricomponi(contributi: list[dict[str, Any]]) -> tuple[float, dict[str, float]]:
    """Come la coda di `run_epoch`: stesse somme in doppia precisione, nello stesso ordine."""
    conteggio = len(contributi)
    somma = 0.0
    componenti: dict[str, float] = {}
    metriche_leggibili: dict[str, float] = {}
    totali_precipitazione: dict[str, tuple[float, int]] = {}
    totali_fini: dict[str, tuple[float, int]] = {}
    for contributo in contributi:
        somma += contributo["perdita"]
        for nome, valore in contributo["componenti"].items():
            componenti[nome] = componenti.get(nome, 0.0) + valore
        for nome, valore in contributo["leggibili"].items():
            metriche_leggibili[nome] = metriche_leggibili.get(nome, 0.0) + valore
        for nome, (somma_errori, punti) in contributo["precipitazione"].items():
            precedente, numero = totali_precipitazione.get(nome, (0.0, 0))
            totali_precipitazione[nome] = (precedente + somma_errori, numero + punti)
        for nome, (somma_errori, punti) in contributo.get("fini", {}).items():
            precedente, numero = totali_fini.get(nome, (0.0, 0))
            totali_fini[nome] = (precedente + somma_errori, numero + punti)
    medie = {nome: valore / conteggio for nome, valore in componenti.items()}
    medie.update({nome: valore / conteggio for nome, valore in metriche_leggibili.items()})
    for nome, (somma_errori, punti) in totali_precipitazione.items():
        medie[f"{nome}_count"] = float(punti)
        if punti:
            medie[nome] = somma_errori / punti
    for nome, (somma_errori, punti) in totali_fini.items():
        if punti:
            medie[nome] = somma_errori / punti
    return somma / conteggio, medie


def _validazione(
    argomenti: dict[str, Any], epoca: int, fase: int
) -> tuple[float, dict[str, float]]:
    global _lotto_in_corso
    rete = argomenti["network"]
    loader = argomenti["loader"]
    avanzamento = argomenti["avanzamento"]
    CARTELLA.mkdir(parents=True, exist_ok=True)
    file = CARTELLA / f"validazione_e{epoca}_f{fase}_{impronta(rete)}.jsonl"
    contributi = leggi_contributi(file)[: len(loader)]
    if contributi:
        scrivi(f"epoca {epoca}, fase {fase}: ripresa della validazione dal lotto {len(contributi)}")
    osservati = {"criterion": _Osservato(argomenti["criterion"], "nomi_criterio")}
    if argomenti["innesto"] is not None:
        osservati["innesto"] = _Osservato(argomenti["innesto"], "nomi_innesto")
    with open(file, "a", encoding="utf-8") as registro:
        for lotto in _lotti_restanti(loader, len(contributi)):
            uno = _UnLotto(lotto)
            del lotto
            _lotto_in_corso = {}
            try:
                perdita, medie = _ORIGINALE(
                    **{**argomenti, **osservati, "loader": uno, "avanzamento": None}
                )
                raccolti = _lotto_in_corso
            finally:
                _lotto_in_corso = None
            leggibili = raccolti.get("leggibili", {})
            precipitazione = raccolti.get("precipitazione", {})
            fini = raccolti.get("fini", {})
            # Come `{**perdita.components, **termini_fini}` in run_epoch.
            nomi = list(dict.fromkeys(raccolti["nomi_criterio"] + raccolti.get("nomi_innesto", [])))
            altri = (
                set(leggibili)
                | set(precipitazione)
                | {f"{nome}_count" for nome in precipitazione}
                | set(fini)
            )
            if altri & set(nomi):
                raise RuntimeError(
                    "componenti e metriche con lo stesso nome: ricomposizione non esatta"
                )
            contributo = {
                "perdita": perdita,
                "componenti": {nome: medie[nome] for nome in nomi},
                "leggibili": leggibili,
                "precipitazione": precipitazione,
                "fini": fini,
            }
            registro.write(json.dumps(contributo) + "\n")
            registro.flush()
            os.fsync(registro.fileno())
            contributi.append(contributo)
            if avanzamento is not None:
                avanzamento(len(contributi))
    rete.train(False)
    if not contributi:
        return _ORIGINALE(**argomenti)  # nessun lotto: l'errore lo da' run_epoch come sempre
    return ricomponi(contributi)


def run_epoch(*posizionali: Any, **nominali: Any) -> tuple[float, dict[str, float]]:
    legati = _FIRMA.bind(*posizionali, **nominali)
    legati.apply_defaults()
    argomenti = dict(legati.arguments)
    trovato = contesto(argomenti["avanzamento"])
    if trovato is None:
        return _ORIGINALE(**argomenti)
    epoca, fase = trovato
    if argomenti["optimizer"] is not None:
        return _addestramento(argomenti, epoca)
    return _validazione(argomenti, epoca, fase)


def attiva() -> None:
    addestramento.run_epoch = run_epoch
    addestramento.precipitation_validation_totals = _precipitazione
    addestramento.readable_validation_metrics = _leggibili
    addestramento._errore_t2m_fine = _errore_fine
    scrivi(f"riprese fini attive in {CARTELLA}")
