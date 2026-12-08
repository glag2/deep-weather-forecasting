"""Orografia di IFS sui nodi delle corse IFS di D41: geopotenziale al suolo a 0,25 gradi, in metri.

Il rivale "IFS al punto" di `scripts/valuta_corse_ifs.py` porta la t2m IFS alla quota del punto
dalla quota a cui si riferisce sulla griglia, cioe' dall'orografia di IFS (decisione dell'autore
del 06/12/2026, prima del test unico; prima era la `z` statica di ERA5). ECMWF Open Data pubblica
a ogni corsa, allo step 0, il geopotenziale al suolo (`z`, levtype `sfc`, 896.851 byte a 0,25
gradi): dall'indice della corsa si scarica il solo messaggio con una richiesta HTTP Range, se ne
controlla lo SHA-256 e lo si ritaglia sui nodi del riquadro delle corse
(`datasets/ifs_corse_dolomiti`) come `scripts/verifica_p.decodifica_step`. Si salva la corsa
delle 00 UTC del primo T0 del test (15/04/2026, ciclo 49r1); quella dell'ultimo T0 (03/07/2026,
ciclo 50r1 dal 13/05/2026) deve dare lo stesso campo, valore per valore. Il file
`datasets/orografia_ifs_0p25_dolomiti.npz` ha latitudini e longitudini delle corse, `quota_m`
(z / 9,80665) e la provenienza (`PROVENIENZA`); si scrive sempre con gli stessi byte, e uno gia'
presente resta com'e' se uguale, si rifiuta se diverso (cambierebbe il rivale del test). Di
default dalla copia del Planetary Computer, come `scarica_storico_ifs.py`; `--fonte aws` usa il
mirror AWS, con gli stessi percorsi e gli stessi byte.

Uso:
    python -u scripts/scarica_orografia_ifs.py
"""

from __future__ import annotations

import argparse
import hashlib
import io
import sys
import tempfile
import warnings
import zipfile
from collections.abc import Mapping
from datetime import date, datetime
from pathlib import Path
from typing import NamedTuple
from urllib.request import Request

import numpy as np

from dwf.data.archivio_ifs import ConversioneIFSException, _indici_griglia, _ritaglia
from dwf.data.corse_ifs import CARTELLA_CORSE
from dwf.data.operational import (
    GRAVITY_M_S2,
    IndexEntry,
    OperationalRun,
    byte_range,
    find_entry,
    read_index,
)
from dwf.data.stazioni import salva_atomico
from dwf.registro import registra_esecuzione

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE))

from scripts.archivio_operativo import download_atomic, open_with_retry  # noqa: E402
from scripts.scarica_storico_ifs import FirmaPC, indirizzi  # noqa: E402

NOME_OROGRAFIA = "orografia_ifs_0p25_dolomiti.npz"
CARTELLA_CORSE_IFS = RADICE / "datasets" / CARTELLA_CORSE
# Corse delle 00 UTC del primo e dell'ultimo T0 del test D41, prima e dopo il ciclo 50r1.
CORSA = date(2026, 4, 15)
CORSA_DI_CONTROLLO = date(2026, 7, 3)
SHA256_DEI_MESSAGGI = {
    CORSA: "496975b7d2cd020144c8bb4a04f065e2e66e26165d7fb3247bbcde6b1f937e4f",
    CORSA_DI_CONTROLLO: "727ee300ec5741dec40a450cf79ea0b83b7b7dec5fbecce9ab68c8c2cd0dc3bb",
}
PASSO_GRADI = 0.25
# Provenienza nel file, accanto a latitudini, longitudini e quota_m.
PROVENIENZA = ("url", "corsa", "parametro", "sha256_messaggio", "controllo")
INTESTAZIONI = {"User-Agent": "deep-weather-forecasting/operational"}


class OrografiaError(RuntimeError):
    """Messaggio assente o diverso da quello atteso, orografia che cambia, file gia' diverso."""


class Orografia(NamedTuple):
    """La `z` al suolo di una corsa: campo intero, ritaglio sui nodi, voce dell'indice, SHA-256."""

    intero: np.ndarray
    riquadro: np.ndarray
    voce: IndexEntry
    sha256: str


def voce_dell_orografia(voci: tuple[IndexEntry, ...]) -> IndexEntry:
    """Il geopotenziale al suolo dello step 0 nell'indice della corsa."""
    voce = find_entry(voci, parameter="z", level_type="sfc", step_hours=0)
    if voce is None:
        raise OrografiaError("l'indice non ha il geopotenziale al suolo (z, sfc) allo step 0")
    return voce


def scarica_messaggio(url: str, voce: IndexEntry) -> bytes:
    """Il solo messaggio `voce` del GRIB in `url`, con una richiesta HTTP Range controllata."""
    inizio, fine = byte_range(voce)
    richiesta = Request(url, headers={**INTESTAZIONI, "Range": f"bytes={inizio}-{fine}"})
    with open_with_retry(richiesta) as risposta:
        intervallo = risposta.headers.get("Content-Range", "")
        if risposta.status != 206 or not intervallo.startswith(f"bytes {inizio}-{fine}/"):
            raise OrografiaError(
                f"il server non ha rispettato Range {inizio}-{fine}: HTTP {risposta.status}, "
                f"Content-Range {intervallo!r}"
            )
        messaggio = risposta.read()
    if len(messaggio) != voce.length or messaggio[:4] != b"GRIB" or messaggio[-4:] != b"7777":
        raise OrografiaError(f"messaggio GRIB incompleto: {len(messaggio)} byte su {voce.length}")
    return messaggio


def decodifica_orografia(
    file: Path, giorno: date, latitudini: np.ndarray, longitudini: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Geopotenziale al suolo (m2/s2) del GRIB `file`, intero e sui nodi `latitudini` x
    `longitudini`; errore se non e' la `z` al suolo dello step 0 della corsa delle 00 UTC di
    `giorno` su una griglia regolare a `PASSO_GRADI`."""
    import cfgrib

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning, module="cfgrib.xarray_store")
        gruppi = cfgrib.open_datasets(str(file), backend_kwargs={"indexpath": ""})
    try:
        if len(gruppi) != 1 or list(gruppi[0].data_vars) != ["z"]:
            raise OrografiaError(f"{file.name}: atteso il solo campo z")
        campo = gruppi[0]["z"]
        attese = {
            "GRIB_shortName": "z",
            "GRIB_typeOfLevel": "surface",
            "GRIB_gridType": "regular_ll",
            "GRIB_iDirectionIncrementInDegrees": PASSO_GRADI,
            "GRIB_jDirectionIncrementInDegrees": PASSO_GRADI,
        }
        diverse = {
            chiave: campo.attrs.get(chiave)
            for chiave, valore in attese.items()
            if campo.attrs.get(chiave) != valore
        }
        istante, passo = campo["time"].values, campo["step"].values
        attesa = np.datetime64(datetime(giorno.year, giorno.month, giorno.day), "ns")
        if diverse or istante != attesa or passo != np.timedelta64(0, "ns"):
            raise OrografiaError(
                f"{file.name}: non e' la z al suolo dello step 0 della corsa del {giorno} a "
                f"{PASSO_GRADI} gradi ({diverse}, istante {istante}, step {passo})"
            )
        indici = _indici_griglia(
            campo.latitude.values, campo.longitude.values, latitudini, longitudini
        )
        return np.asarray(campo.values, dtype=np.float32), _ritaglia(campo, *indici)
    finally:
        for gruppo in gruppi:
            gruppo.close()


def orografia_della_corsa(
    giorno: date, firma: FirmaPC | None, latitudini: np.ndarray, longitudini: np.ndarray
) -> Orografia:
    """La `z` al suolo della corsa delle 00 UTC di `giorno`, dalla copia del Planetary Computer
    (`firma`) o dal mirror AWS (None); errore se il messaggio non ha lo SHA-256 atteso."""
    corsa = OperationalRun(giorno, 0, 0)
    url_indice, url_grib = indirizzi(corsa, firma)
    with tempfile.TemporaryDirectory() as cartella:
        indice = Path(cartella) / f"{corsa.stem}.index"
        download_atomic(url_indice, indice)
        voce = voce_dell_orografia(read_index(indice))
        messaggio = scarica_messaggio(url_grib, voce)
        impronta = hashlib.sha256(messaggio).hexdigest()
        if impronta != SHA256_DEI_MESSAGGI[giorno]:
            raise OrografiaError(
                f"messaggio z/sfc del {giorno}: SHA-256 {impronta}, atteso "
                f"{SHA256_DEI_MESSAGGI[giorno]}"
            )
        grib = Path(cartella) / f"{corsa.stem}_z_sfc.grib2"
        grib.write_bytes(messaggio)
        intero, riquadro = decodifica_orografia(grib, giorno, latitudini, longitudini)
    return Orografia(intero, riquadro, voce, impronta)


def npz_riproducibile(array: Mapping[str, np.ndarray]) -> bytes:
    """Un `.npz` compresso con gli stessi byte a ogni esecuzione: data fissa nelle voci dello zip,
    dove `np.savez_compressed` scrive l'ora."""
    contenuto = io.BytesIO()
    with zipfile.ZipFile(contenuto, "w", zipfile.ZIP_DEFLATED) as archivio:
        for nome, valori in array.items():
            voce = zipfile.ZipInfo(f"{nome}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            voce.compress_type = zipfile.ZIP_DEFLATED
            with archivio.open(voce, "w") as file:
                np.lib.format.write_array(file, np.asanyarray(valori), allow_pickle=False)
    return contenuto.getvalue()


def contenuto_del_file(
    latitudini: np.ndarray, longitudini: np.ndarray, salvata: Orografia, controllo: Orografia
) -> bytes:
    """Il file dell'orografia: nodi delle corse, quota z / g e provenienza; errore se la corsa di
    controllo ha un altro campo."""
    if not np.array_equal(salvata.intero, controllo.intero):
        scarto = float(np.abs(salvata.intero.astype(np.float64) - controllo.intero).max())
        raise OrografiaError(
            f"l'orografia della corsa del {CORSA_DI_CONTROLLO} differisce da quella del {CORSA} "
            f"(fino a {scarto / GRAVITY_M_S2:.1f} m): non e' la stessa in tutto il test"
        )
    return npz_riproducibile(
        {
            "latitudini": latitudini,
            "longitudini": longitudini,
            "quota_m": salvata.riquadro.astype(np.float64) / GRAVITY_M_S2,
            "url": np.array(OperationalRun(CORSA, 0, 0).grib_url),
            "corsa": np.array(f"{CORSA:%Y-%m-%d} 00 UTC, step 0, oper, {PASSO_GRADI} gradi"),
            "parametro": np.array(
                f"z (levtype sfc): geopotenziale al suolo in m2/s2, diviso per {GRAVITY_M_S2} m/s2"
            ),
            "sha256_messaggio": np.array(salvata.sha256),
            "controllo": np.array(
                f"corsa del {CORSA_DI_CONTROLLO:%Y-%m-%d} 00 UTC: stesso campo, valore per valore "
                f"(messaggio SHA-256 {controllo.sha256})"
            ),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fonte", choices=("pc", "aws"), default="pc")
    parser.add_argument("--uscita", type=Path, default=RADICE / "datasets" / NOME_OROGRAFIA)
    args = parser.parse_args()
    firma = FirmaPC() if args.fonte == "pc" else None
    corse = sorted(CARTELLA_CORSE_IFS.glob("*_ifs_dolomiti.npz"))
    if not corse:
        raise OrografiaError(f"nessuna corsa IFS in {CARTELLA_CORSE_IFS}: servono i suoi nodi")
    # I nodi del primo file dell'archivio, come `dwf.data.corse_ifs.LettoreCorseIfs`.
    with np.load(corse[0]) as corsa:
        latitudini, longitudini = np.asarray(corsa["latitudini"]), np.asarray(corsa["longitudini"])
    salvata = orografia_della_corsa(CORSA, firma, latitudini, longitudini)
    controllo = orografia_della_corsa(CORSA_DI_CONTROLLO, firma, latitudini, longitudini)
    for giorno, orografia in ((CORSA, salvata), (CORSA_DI_CONTROLLO, controllo)):
        inizio, fine = byte_range(orografia.voce)
        print(
            f"corsa del {giorno} 00 UTC ({args.fonte}): z/sfc ai byte {inizio}-{fine}, "
            f"SHA-256 {orografia.sha256} come atteso",
            flush=True,
        )
    contenuto = contenuto_del_file(latitudini, longitudini, salvata, controllo)
    quota = salvata.riquadro.astype(np.float64) / GRAVITY_M_S2
    print(
        f"stesso campo nelle due corse; quota IFS sui {quota.size} nodi {latitudini[0]}.."
        f"{latitudini[-1]} N, {longitudini[0]}..{longitudini[-1]} E: da {quota.min():.1f} a "
        f"{quota.max():.1f} m, media {quota.mean():.1f} m"
    )
    if args.uscita.exists():
        if args.uscita.read_bytes() != contenuto:
            raise OrografiaError(
                f"{args.uscita} esiste con un altro contenuto: non lo sovrascrivo (cambierebbe il "
                "rivale IFS del test); toglierlo a mano solo se voluto"
            )
        print(f"{args.uscita} gia' presente e identico: non riscritto")
    else:
        salva_atomico(args.uscita, contenuto)
        print(f"scritto {args.uscita}")
    print(f"SHA-256 del file {hashlib.sha256(contenuto).hexdigest()}")


if __name__ == "__main__":
    with registra_esecuzione("scarica_orografia_ifs"):
        try:
            main()
        except (OrografiaError, ConversioneIFSException) as errore:
            raise SystemExit(f"orografia non salvata: {errore}") from errore
