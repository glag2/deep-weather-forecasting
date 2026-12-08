"""Costruisce `era5_slots_g_6h_quota.zarr`: lo store ERA5 a 6 ore piu' vento e umidita' in quota.

Nessun dato si copia. Ogni chunk degli array di `era5_slots_g_6h.zarr` diventa un hardlink (lo
stesso file sul disco), mentre i metadati (`.zgroup`, `.zattrs`, `.zarray`, `.zmetadata`) si
COPIANO: una scrittura successiva di metadati nello store nuovo crea cosi' un file suo e non puo'
toccare quelli dello storico, che non si scrive mai. Poi si aggiungono gli array vuoti
`u850 v850 q850 u700 v700` (stessa forma e chunk, float32, NaN di riempimento, filtro BitRound e
Blosc zstd con bitshuffle) e si consolidano i metadati; li riempie `scarica_quota_era5.py`.

Prima del primo hardlink si registrano byte, mtime e SHA-256 dei metadati dello storico in
`<store>_costruzione.json`; `verifica` li riconfronta, controlla che i chunk siano gli stessi file
e che lo store nuovo si apra con `xr.open_zarr(..., consolidated=True)`.

Uso (dalla radice del progetto, con `OPENBLAS_NUM_THREADS=1`):
    python scripts/costruisci_store_quota.py clona
    python scripts/costruisci_store_quota.py aggiungi --keepbits 9
    python scripts/costruisci_store_quota.py verifica
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dwf.variables import pressure_spec

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SORGENTE = PROJECT_ROOT / "datasets" / "era5_slots_g_6h.zarr"
DESTINAZIONE = PROJECT_ROOT / "datasets" / "era5_slots_g_6h_quota.zarr"
FILE_METADATI = frozenset({".zgroup", ".zattrs", ".zarray", ".zmetadata"})
# Nome nello store -> (variabile CDS, livello in hPa), nell'ordine dei canali delle config.
CAMPI_QUOTA: dict[str, tuple[str, int]] = {
    "u850": ("u_component_of_wind", 850),
    "v850": ("v_component_of_wind", 850),
    "q850": ("specific_humidity", 850),
    "u700": ("u_component_of_wind", 700),
    "v700": ("v_component_of_wind", 700),
}
ARRAY_FORMA = "q700"
CLEVEL_PREDEFINITO = 5
SLOT_CAMPIONE = 8

for _nome, (_variabile, _livello) in CAMPI_QUOTA.items():
    if pressure_spec(_variabile, _livello).short_name != _nome:  # pragma: no cover
        raise RuntimeError(f"{_nome}: nome diverso da quello del registro delle variabili")


def adesso_utc() -> str:
    return f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ}"


def con_ripetizioni[T](azione: Callable[[], T], descrizione: str) -> T:
    """Su Windows OneDrive o l'antivirus bloccano a volte un file appena scritto per un attimo."""
    for attesa_s in (1, 5, 15, 60, None):
        try:
            return azione()
        except PermissionError as errore:
            if attesa_s is None:
                raise
            print(f"  {descrizione}: {errore}; riprovo fra {attesa_s} s", flush=True)
            time.sleep(attesa_s)
    raise AssertionError("irraggiungibile")


def percorso_registro(destinazione: Path) -> Path:
    return destinazione.with_name(destinazione.stem + "_costruzione.json")


def scrivi_json(percorso: Path, contenuto: dict[str, Any]) -> None:
    temporaneo = percorso.with_name(percorso.name + ".part")
    temporaneo.write_text(json.dumps(contenuto, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    con_ripetizioni(lambda: temporaneo.replace(percorso), percorso.name)


def sha256_file(percorso: Path) -> str:
    impronta = hashlib.sha256()
    with percorso.open("rb") as file:
        while blocco := file.read(8 * 2**20):
            impronta.update(blocco)
    return impronta.hexdigest()


def controlla_distinti(sorgente: Path, destinazione: Path) -> tuple[Path, Path]:
    """I due store devono essere cartelle diverse e nessuna dentro l'altra."""
    sorgente, destinazione = sorgente.resolve(), destinazione.resolve()
    if not (sorgente / ".zmetadata").is_file():
        raise FileNotFoundError(f"Store sorgente senza metadati consolidati: {sorgente}")
    if sorgente == destinazione or sorgente in destinazione.parents or (
        destinazione in sorgente.parents
    ):
        raise ValueError(f"Store sovrapposti: {sorgente} e {destinazione}")
    return sorgente, destinazione


def impronta_metadati(store: Path) -> dict[str, dict[str, Any]]:
    """Byte, mtime e SHA-256 di ogni file di metadati dello store (sola lettura)."""
    impronta: dict[str, dict[str, Any]] = {}
    for cartella, _, nomi in os.walk(store):
        for nome in nomi:
            if nome in FILE_METADATI:
                percorso = Path(cartella) / nome
                stato = percorso.stat()
                impronta[percorso.relative_to(store).as_posix()] = {
                    "byte": stato.st_size,
                    "mtime_ns": stato.st_mtime_ns,
                    "sha256": sha256_file(percorso),
                }
    return impronta


def conta_file(store: Path) -> dict[str, int]:
    """File per cartella di primo livello ('.' per la radice)."""
    conteggi: dict[str, int] = {}
    for cartella, _, nomi in os.walk(store):
        relativa = Path(cartella).relative_to(store)
        chiave = relativa.parts[0] if relativa.parts else "."
        conteggi[chiave] = conteggi.get(chiave, 0) + len(nomi)
    return conteggi


def copia_metadato(origine: Path, arrivo: Path) -> None:
    """Copia su un file nuovo e lo sostituisce: anche un hardlink rimasto sull'arrivo si stacca."""
    temporaneo = arrivo.with_name(f"{arrivo.name}.{os.getpid()}.tmp")
    temporaneo.write_bytes(origine.read_bytes())
    shutil.copystat(origine, temporaneo)
    con_ripetizioni(lambda: os.replace(temporaneo, arrivo), arrivo.name)


def clona_con_hardlink(sorgente: Path, destinazione: Path) -> dict[str, int]:
    """Ricrea l'albero di `sorgente` in `destinazione`: hardlink per i chunk, copie per i metadati.

    Ripartibile: un chunk gia' collegato si salta, un file diverso nello stesso posto ferma tutto.
    """
    sorgente, destinazione = controlla_distinti(sorgente, destinazione)
    gia_aggiunti = [nome for nome in CAMPI_QUOTA if (destinazione / nome).exists()]
    if gia_aggiunti:
        # Ricopiare i metadati della radice toglierebbe dal consolidato gli array in quota.
        raise RuntimeError(f"Store nuovo gia' esteso con {gia_aggiunti}: non si riclona")
    conteggi = {"hardlink": 0, "gia_collegati": 0, "metadati_copiati": 0}
    for cartella, _, nomi in os.walk(sorgente):
        relativa = Path(cartella).relative_to(sorgente)
        (destinazione / relativa).mkdir(parents=True, exist_ok=True)
        for nome in nomi:
            origine = Path(cartella) / nome
            arrivo = destinazione / relativa / nome
            if nome in FILE_METADATI:
                copia_metadato(origine, arrivo)
                conteggi["metadati_copiati"] += 1
            elif arrivo.exists():
                if not os.path.samefile(origine, arrivo):
                    raise RuntimeError(f"{arrivo} esiste e non e' un hardlink di {origine}")
                conteggi["gia_collegati"] += 1
            else:
                os.link(origine, arrivo)
                conteggi["hardlink"] += 1
    return conteggi


def controlla_clone(sorgente: Path, destinazione: Path) -> dict[str, int]:
    """Ogni chunk dello storico e' lo stesso file nello store nuovo; ogni metadato una copia.

    I metadati della radice cambiano quando si aggiungono gli array in quota: di quelli si
    controlla solo che siano file distinti.
    """
    esito = {"chunk_stesso_file": 0, "metadati_copia_distinta": 0}
    for cartella, _, nomi in os.walk(sorgente):
        relativa = Path(cartella).relative_to(sorgente)
        for nome in nomi:
            origine = Path(cartella) / nome
            arrivo = destinazione / relativa / nome
            if not arrivo.exists():
                raise RuntimeError(f"Manca nello store nuovo: {arrivo}")
            stesso = os.path.samefile(origine, arrivo)
            if nome in FILE_METADATI:
                if stesso:
                    raise RuntimeError(f"Metadato collegato invece che copiato: {arrivo}")
                if relativa.parts and arrivo.read_bytes() != origine.read_bytes():
                    raise RuntimeError(f"Metadato diverso dallo storico: {arrivo}")
                esito["metadati_copia_distinta"] += 1
            else:
                if not stesso:
                    raise RuntimeError(f"Chunk non collegato: {arrivo}")
                esito["chunk_stesso_file"] += 1
    return esito


def codec_quota(keepbits: int, clevel: int = CLEVEL_PREDEFINITO) -> tuple[Any, Any]:
    """Filtro BitRound e compressore Blosc zstd con bitshuffle degli array in quota."""
    from numcodecs import BitRound, Blosc

    return BitRound(keepbits=keepbits), Blosc(cname="zstd", clevel=clevel, shuffle=Blosc.BITSHUFFLE)


def aggiungi_array_quota(
    destinazione: Path, keepbits: int, clevel: int = CLEVEL_PREDEFINITO
) -> list[str]:
    """Crea gli array in quota vuoti con forma e chunk di `q700`, poi consolida i metadati."""
    import numpy as np
    import zarr

    if not 0 < keepbits < 23:
        raise ValueError(f"keepbits fuori da 1..22: {keepbits}")
    modello = json.loads((destinazione / ARRAY_FORMA / ".zarray").read_text(encoding="utf-8"))
    attributi = json.loads((destinazione / ARRAY_FORMA / ".zattrs").read_text(encoding="utf-8"))
    filtro, compressore = codec_quota(keepbits, clevel)
    creati = []
    for nome, (variabile, livello) in CAMPI_QUOTA.items():
        if (destinazione / nome).exists():
            raise FileExistsError(f"{nome} esiste gia' in {destinazione}: non si ricrea")
        spec = pressure_spec(variabile, livello)
        zarr.create_array(
            store=str(destinazione),
            name=nome,
            shape=tuple(modello["shape"]),
            chunks=tuple(modello["chunks"]),
            dtype="float32",
            fill_value=np.float32(np.nan),
            filters=[filtro],
            compressors=compressore,
            zarr_format=2,
            chunk_key_encoding={"name": "v2", "separator": modello["dimension_separator"]},
            attributes={
                **attributi,
                "units": spec.units,
                "long_name": spec.description,
                "fonte": "ERA5 reanalysis-era5-pressure-levels (CDS), slot come q700",
                "bitround_keepbits": keepbits,
            },
            overwrite=False,
        )
        creati.append(nome)
    gruppo = zarr.open_group(str(destinazione), mode="r+", zarr_format=2)
    gruppo.attrs["campi_in_quota"] = (
        f"{' '.join(CAMPI_QUOTA)}: ERA5 su livelli di pressione, BitRound {keepbits} bit di "
        f"mantissa + zstd {clevel} con bitshuffle; gli altri array sono hardlink a {SORGENTE.name}"
    )
    zarr.consolidate_metadata(str(destinazione), zarr_format=2)
    return creati


def confronta_campione(
    sorgente: Path, destinazione: Path, n_slot: int, seme: int
) -> dict[str, Any]:
    """Stessi slot casuali dai due store: le variabili storiche devono coincidere al bit."""
    import numpy as np
    import xarray as xr

    vecchio = xr.open_zarr(sorgente, consolidated=True, chunks=None)
    nuovo = xr.open_zarr(destinazione, consolidated=True, chunks=None)
    slot = sorted(random.Random(seme).sample(range(vecchio.sizes["slot"]), n_slot))
    diverse = [
        nome for nome in vecchio.data_vars
        if not np.array_equal(
            np.asarray(vecchio[nome].isel(slot=slot).values),
            np.asarray(nuovo[nome].isel(slot=slot).values), equal_nan=True,
        )
    ]
    coordinate_uguali = all(
        np.array_equal(vecchio[nome].values, nuovo[nome].values)
        for nome in ("valid_time", "latitude", "longitude", "slot")
    )
    return {
        "variabili_vecchie": len(vecchio.data_vars),
        "variabili_nuove": len(nuovo.data_vars),
        "in_piu": sorted(set(nuovo.data_vars) - set(vecchio.data_vars)),
        "slot_confrontati": slot,
        "variabili_diverse": diverse,
        "coordinate_uguali": coordinate_uguali,
    }


def controlla_array_quota(destinazione: Path) -> dict[str, Any]:
    """Metadati degli array in quota coerenti con quelli storici e presenti nel consolidato."""
    consolidato = json.loads((destinazione / ".zmetadata").read_text(encoding="utf-8"))["metadata"]
    modello = consolidato[f"{ARRAY_FORMA}/.zarray"]
    esito: dict[str, Any] = {}
    for nome in CAMPI_QUOTA:
        meta = consolidato.get(f"{nome}/.zarray")
        if meta is None:
            raise RuntimeError(f"{nome} manca da .zmetadata")
        filtri = meta.get("filters") or []
        compressore = meta.get("compressor") or {}
        if meta["shape"] != modello["shape"] or meta["chunks"] != modello["chunks"]:
            raise RuntimeError(f"{nome}: forma o chunk diversi da {ARRAY_FORMA}")
        if meta["dtype"] != "<f4" or str(meta["fill_value"]).lower() != "nan":
            raise RuntimeError(f"{nome}: dtype {meta['dtype']} fill {meta['fill_value']}")
        if [f.get("id") for f in filtri] != ["bitround"] or compressore.get("cname") != "zstd" or (
            compressore.get("shuffle") != 2
        ):
            raise RuntimeError(f"{nome}: codifica inattesa {filtri} {compressore}")
        esito[nome] = {"keepbits": filtri[0]["keepbits"], "clevel": compressore["clevel"]}
    return esito


def esegui_clona(sorgente: Path, destinazione: Path) -> int:
    sorgente, destinazione = controlla_distinti(sorgente, destinazione)
    registro_path = percorso_registro(destinazione)
    registro = (
        json.loads(registro_path.read_text(encoding="utf-8")) if registro_path.exists() else {}
    )
    if "metadati_storico_prima" not in registro:
        print(f"[{adesso_utc()}] impronta dei metadati di {sorgente.name} (prima)", flush=True)
        registro = {
            "sorgente": str(sorgente),
            "destinazione": str(destinazione),
            "metadati_storico_prima": impronta_metadati(sorgente),
            "file_storico_prima": conta_file(sorgente),
            "inizio_clone_utc": adesso_utc(),
        }
        scrivi_json(registro_path, registro)
    avvio = time.monotonic()
    conteggi = clona_con_hardlink(sorgente, destinazione)
    durata = time.monotonic() - avvio
    print(f"[{adesso_utc()}] clone in {durata:.0f} s: {conteggi}", flush=True)
    controllo = controlla_clone(sorgente, destinazione)
    print(f"[{adesso_utc()}] controllo clone: {controllo}", flush=True)
    registro.update(clone=conteggi, controllo_clone=controllo, fine_clone_utc=adesso_utc(),
                    secondi_clone=round(durata, 1))
    scrivi_json(registro_path, registro)
    return 0


def esegui_aggiungi(destinazione: Path, keepbits: int, clevel: int) -> int:
    registro_path = percorso_registro(destinazione)
    registro = json.loads(registro_path.read_text(encoding="utf-8"))
    if "controllo_clone" not in registro:
        raise SystemExit("Prima `clona`: lo store nuovo non risulta clonato e controllato")
    creati = aggiungi_array_quota(destinazione, keepbits, clevel)
    print(f"[{adesso_utc()}] creati {creati} (keepbits {keepbits}, zstd {clevel}), consolidato",
          flush=True)
    registro.update(array_quota=creati, keepbits=keepbits, clevel=clevel, aggiunti_utc=adesso_utc())
    scrivi_json(registro_path, registro)
    return 0


def esegui_verifica(sorgente: Path, destinazione: Path) -> int:
    sorgente, destinazione = controlla_distinti(sorgente, destinazione)
    registro_path = percorso_registro(destinazione)
    registro = json.loads(registro_path.read_text(encoding="utf-8"))
    prima = registro["metadati_storico_prima"]
    dopo = impronta_metadati(sorgente)
    file_dopo = conta_file(sorgente)
    esito: dict[str, Any] = {
        "metadati_storico_invariati": dopo == prima,
        "metadati_confrontati": len(prima),
        "file_storico_invariati": file_dopo == registro["file_storico_prima"],
        "clone": controlla_clone(sorgente, destinazione),
        "array_quota": controlla_array_quota(destinazione),
        "campione": confronta_campione(sorgente, destinazione, SLOT_CAMPIONE, seme=20261103),
        "verificato_utc": adesso_utc(),
    }
    if dopo != prima:
        esito["metadati_cambiati"] = sorted(
            chiave for chiave in set(prima) | set(dopo) if prima.get(chiave) != dopo.get(chiave)
        )
    campione = esito["campione"]
    corretto = (
        esito["metadati_storico_invariati"] and esito["file_storico_invariati"]
        and not campione["variabili_diverse"] and campione["coordinate_uguali"]
        and campione["variabili_nuove"] == campione["variabili_vecchie"] + len(CAMPI_QUOTA)
        and campione["in_piu"] == sorted(CAMPI_QUOTA)
    )
    esito["corretto"] = corretto
    print(json.dumps(esito, indent=1, sort_keys=True), flush=True)
    registro.setdefault("verifiche", []).append(esito)
    scrivi_json(registro_path, registro)
    return 0 if corretto else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("passo", choices=("clona", "aggiungi", "verifica"))
    parser.add_argument("--sorgente", type=Path, default=SORGENTE)
    parser.add_argument("--destinazione", type=Path, default=DESTINAZIONE)
    parser.add_argument("--keepbits", type=int, help="bit di mantissa tenuti da BitRound")
    parser.add_argument("--clevel", type=int, default=CLEVEL_PREDEFINITO)
    argomenti = parser.parse_args(argv)
    if argomenti.passo == "clona":
        return esegui_clona(argomenti.sorgente, argomenti.destinazione)
    if argomenti.passo == "aggiungi":
        if argomenti.keepbits is None:
            parser.error("aggiungi richiede --keepbits")
        return esegui_aggiungi(argomenti.destinazione, argomenti.keepbits, argomenti.clevel)
    return esegui_verifica(argomenti.sorgente, argomenti.destinazione)


if __name__ == "__main__":
    raise SystemExit(main())
