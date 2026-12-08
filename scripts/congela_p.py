"""Impronte del congelamento di P: le scrive in configs/congelamento_p.json o le verifica.

Registrano cio' che decide l'uscita della giornata di P: codice (src/dwf e script della giornata),
per i due modelli config, pesi, metadati, statistiche e MAE di validazione del testo `limiti`,
correzioni IFS, statici, DEM del punto, elenco delle stazioni d'ingresso e pacchetti
dell'ambiente. Senza --scrivi verifica: esce con 1 se un'impronta registrata e' cambiata o
sparita; i file di codice nuovi si elencano soltanto.

Uso:
    python scripts/congela_p.py --scrivi    # una volta, al congelamento, ad albero git pulito
    python scripts/congela_p.py             # verifica (la fa giornata_p.ps1 ogni giorno)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import numpy as np
import xarray as xr

from dwf.config import Config
from dwf.data.ingressi_ifs import campi_quota_della_config, correzione_ifs_per_variabili
from dwf.provenienza import impronta_configurazione
from dwf.valutazione_quota import metriche_da_somme

RADICE = Path(__file__).resolve().parents[1]
MANIFESTO = RADICE / "configs" / "congelamento_p.json"
MODELLI = ("configs/h_6h_5g_finale.yaml", "configs/h_6h_5g_base40.yaml")
FOLD = 94
FILE_DEL_MODELLO = ("weights.npz", "metadata.json", "norm_stats.parquet")
# Somme di validazione da cui previsione_operativa.py scrive il testo `limiti` di P: conta il MAE
# che ne stampa (2 decimali), non i byte, che valuta_per_quota.py riscrive a ogni chiave nuova.
SOMME_DEI_LIMITI = ("valutazione_quota_val.npz", "valutazione_quota_val_ifs.npz")
GRUPPO_DEI_LIMITI = "dolomiti/tutte"
# Script della giornata, di cio' che ne prepara gli ingressi, degli script locali che questi
# importano o lanciano e di quelli che i moduli di src/dwf caricano da file (lo controlla
# tests/test_congela_p.py); con loro tutti i moduli di src/dwf.
SCRIPT_DI_P = (
    "scripts/giornata_p.ps1",
    "scripts/previsione_operativa.py",
    "scripts/controlla_archivi.py",
    "scripts/aggiorna_nuvole_meteosat.py",
    "scripts/scarica_neve_satellite.py",
    "scripts/scarica_campi_quota_ifs.py",
    "scripts/aggiorna_stazioni_ingresso.py",
    "scripts/scarica_arpav_tempo_reale.py",
    "scripts/scarica_imerg.py",
    "scripts/raccogli_operativo.py",
    "scripts/archivio_operativo.py",
    "scripts/download_meteosat_cloud_masks_direct.py",
    "scripts/costruisci_maschere_griglia.py",
    "scripts/congela_p.py",
)
PACCHETTI = ("torch", "numpy", "xarray", "zarr", "pandas", "polars", "pydantic")
ASSENTE = "assente"


def sha256(percorso: Path) -> str:
    impronta = hashlib.sha256()
    with Path(percorso).open("rb") as file:
        for blocco in iter(lambda: file.read(1 << 20), b""):
            impronta.update(blocco)
    return impronta.hexdigest()


def sha256_cartella(cartella: Path) -> str:
    impronta = hashlib.sha256()
    for file in sorted(voce for voce in Path(cartella).rglob("*") if voce.is_file()):
        impronta.update(file.relative_to(cartella).as_posix().encode("utf-8"))
        impronta.update(sha256(file).encode("ascii"))
    return impronta.hexdigest()


def sha256_stazioni(store: Path) -> str:
    # Lo store storico non si legge in P: conta l'elenco delle stazioni, che il recente ripete.
    with xr.open_zarr(store, consolidated=True) as dati:
        return hashlib.sha256(str(dati.attrs["stazioni"]).encode("utf-8")).hexdigest()


def mae_dei_limiti(somme: Path) -> str:
    """Il MAE di t2m sulle Dolomiti che `limiti` stampa da queste somme, come
    previsione_operativa.mae_dolomiti_in_validazione."""
    with np.load(somme, allow_pickle=False) as salvate:
        gruppi = [str(gruppo) for gruppo in salvate["gruppi"]]
        metriche = metriche_da_somme(salvate["somme"].sum(axis=(0, 1)))
    return f"{float(metriche['t2m_mae_c'][gruppi.index(GRUPPO_DEI_LIMITI)]):.2f}"


def oppure_assente(funzione: Callable[[Path], str], percorso: Path) -> str:
    try:
        return funzione(percorso)
    except (FileNotFoundError, KeyError):
        return ASSENTE


def relativo(percorso: Path) -> str:
    return Path(percorso).resolve().relative_to(RADICE).as_posix()


def correzione_letta(config: Config) -> Path | None:
    """La correzione IFS che previsione_operativa.py legge per il modello di `config`: la mensile
    accanto agli ingressi grezzi con `features.correzione_ifs_canali`, altrimenti lo scarto medio
    (`_quota` accanto con campi in quota) o nessuna."""
    if config.features.correzione_ifs_canali:
        return config.correzione_ifs_mensile_path
    return correzione_ifs_per_variabili(
        config.ifs_correction_path, campi_quota_della_config(config)
    )


def git(*argomenti: str) -> str:
    return subprocess.run(
        ["git", *argomenti], cwd=RADICE, capture_output=True, text=True, check=True
    ).stdout.strip()


def impronte() -> dict[str, str]:
    voci: dict[str, str] = {}
    moduli = [riga for riga in git("ls-files", "src/dwf").splitlines() if riga.endswith(".py")]
    for nome in sorted({*moduli, *SCRIPT_DI_P}):
        voci[f"codice/{nome}"] = oppure_assente(sha256, RADICE / nome)
    statici: set[Path] = set()
    stazioni: set[Path] = set()
    for percorso in MODELLI:
        config = Config.load(RADICE / percorso, project_root=RADICE)
        modello = config.paths.models_subdir
        voci[f"{modello}/config"] = oppure_assente(sha256, RADICE / percorso)
        voci[f"{modello}/impronta_configurazione"] = impronta_configurazione(config)
        for nome in FILE_DEL_MODELLO:
            voci[f"{modello}/{nome}"] = oppure_assente(sha256, config.fold_dir(FOLD) / nome)
        for nome in SOMME_DEI_LIMITI:
            voci[f"{modello}/{nome}:limiti"] = oppure_assente(
                mae_dei_limiti, config.fold_dir(FOLD) / nome
            )
        correzione = correzione_letta(config)
        voci[f"{modello}/correzione_ifs"] = relativo(correzione) if correzione else "nessuna"
        if correzione:
            voci[f"dati/{relativo(correzione)}"] = oppure_assente(sha256, correzione)
        statici.add(config.static_path)
        if config.features.include_stazioni_puntuali:
            stazioni.add(config.stazioni_punti_path)
    for percorso in sorted(statici):
        voci[f"dati/{relativo(percorso)}"] = oppure_assente(sha256_cartella, percorso)
    for percorso in sorted(stazioni):
        voci[f"dati/{relativo(percorso)}:stazioni"] = oppure_assente(sha256_stazioni, percorso)
    for dem in sorted((RADICE / "datasets" / "dem").glob("*.tif")):
        voci[f"dati/{relativo(dem)}"] = sha256(dem)
    voci["ambiente/python"] = sys.version.split()[0]
    for pacchetto in PACCHETTI:
        voci[f"ambiente/{pacchetto}"] = metadata.version(pacchetto)
    installati = sorted(
        f"{distribuzione.metadata.get('Name', '?')}=={distribuzione.version}"
        for distribuzione in metadata.distributions()
    )
    voci["ambiente/pacchetti"] = hashlib.sha256("\n".join(installati).encode("utf-8")).hexdigest()
    return voci


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scrivi", action="store_true", help="scrive il manifesto, una volta sola")
    parser.add_argument("--manifesto", type=Path, default=MANIFESTO)
    args = parser.parse_args()
    attuali = impronte()
    if args.scrivi:
        if args.manifesto.exists():
            raise SystemExit(f"{args.manifesto} esiste gia': il congelamento si scrive una volta")
        if git("status", "--porcelain"):
            raise SystemExit("albero git con modifiche: committare prima il codice da congelare")
        commit = git("rev-parse", "HEAD")
        contenuto = {
            "congelato_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "commit": commit,
            "fold": FOLD,
            "impronte": attuali,
        }
        args.manifesto.write_text(
            json.dumps(contenuto, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"{len(attuali)} impronte scritte in {args.manifesto} (commit {commit[:12]})")
        return 0
    if not args.manifesto.exists():
        raise SystemExit(f"manca {args.manifesto}: il congelamento non e' ancora stato scritto")
    registrate = json.loads(args.manifesto.read_text(encoding="utf-8"))["impronte"]
    cambiate = sorted(
        chiave for chiave in registrate if attuali.get(chiave, ASSENTE) != registrate[chiave]
    )
    nuove = sorted(chiave for chiave in attuali if chiave not in registrate)
    for chiave in cambiate:
        ora = attuali.get(chiave, ASSENTE)
        print(f"CAMBIATA {chiave}: registrata {registrate[chiave][:16]}, ora {ora[:16]}")
    for chiave in nuove:
        print(f"nuova, non registrata: {chiave}")
    if cambiate:
        print(f"impronte del congelamento: {len(cambiate)} cambiate su {len(registrate)}")
        return 1
    print(f"impronte del congelamento: {len(registrate)} invariate")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
