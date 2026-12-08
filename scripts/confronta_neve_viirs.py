"""Confronta VNP10C1 (SNPP) e VJ110C1 (NOAA-20) negli stessi giorni, con il codice dello store.

SNPP non consegna piu' dati dal 02/11/2026 e lo store operativo della neve passa a VJ110C1
(`scarica_neve_satellite.py --incrementale`). Per ogni giorno di `--giorni` i granuli dei
`--prodotti` (il primo e' il riferimento) si scaricano una volta in `--cache` e passano per lo
stesso codice dello store: `scarica_neve_satellite.campi_su_h` e la codifica in centesimi, letta
come la legge il dataset. Il valore confrontato e' il canale di neve di un solo giorno,
`ultimo_sereno`: neve della terra serena, dove la terra e' almeno 0,1 della cella e la terra serena
almeno la meta'. Sulle celle viste in entrambi i prodotti: differenza media assoluta, scarto
medio (prodotto meno riferimento) e quota di celle con |differenza| > 0,2, per giorno e su tutti
i giorni insieme, sul dominio e sulle Dolomiti (`valutazione_quota.cerchio_di_focus`: 1,5 gradi
attorno a Vigo di Cadore, la regione delle valutazioni). Scrive `<uscita>.json` e `<uscita>.md`.
Credenziali Earthdata da `.env`, mai stampate.

Uso (dalla radice del progetto, con le radici del proxy in REQUESTS_CA_BUNDLE se serve):
    python scripts/confronta_neve_viirs.py --uscita agent/research/2026-11-02_confronto_neve_viirs
"""

from __future__ import annotations

import argparse
import json
import os
import re
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr
from scarica_neve_satellite import ASSENTE, FONTI, blocchi_di_giorni, campi_su_h, in_centesimi

from dwf.config import Config
from dwf.credentials import load_env_file
from dwf.data.features import LAND_SEA_VARIABLE
from dwf.data.neve_satellite import ClienteNsidc, elenca_granuli, ultimo_sereno
from dwf.valutazione_quota import cerchio_di_focus
from dwf.weighting import VIGO_LATITUDE, VIGO_LONGITUDE

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG = PROJECT_ROOT / "configs" / "h_6h_5g_sat40.yaml"
CACHE = PROJECT_ROOT / "datasets" / "raw_neve_viirs_confronto"
# Inverno e primavera 2024-2026 con entrambi i prodotti nel catalogo (CMR, 02/11/2026) e gli
# ultimi giorni di SNPP.
GIORNI = (
    "2024-01-16", "2024-02-21", "2024-03-27", "2024-12-11", "2025-01-22", "2025-02-19",
    "2025-03-19", "2025-04-16", "2026-01-21", "2026-02-25", "2026-10-26", "2026-10-27",
)
SOGLIA_DIFFERENZA = 0.2
NOME_GRANULO = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\.(h5|hdf)")


def decodifica(frazione: np.ndarray) -> np.ndarray:
    """La frazione come la legge il dataset dallo store: centesimi, 255 = NaN, poi / 100."""
    centesimi = in_centesimi(frazione)
    valori = np.where(centesimi == ASSENTE, np.nan, centesimi.astype(np.float32))
    return valori.astype(np.float32) / 100.0


def canale_del_giorno(neve: np.ndarray, sereno: np.ndarray, terra: np.ndarray) -> np.ndarray:
    """Neve della terra serena di un solo giorno (`ultimo_sereno`); NaN dove non vista."""
    canali = ultimo_sereno(
        decodifica(neve)[np.newaxis], decodifica(sereno)[np.newaxis], terra, ritardo=0
    )
    return np.where(canali[1] < 1.0, canali[0], np.nan).astype(np.float32)


def metriche(riferimento: np.ndarray, prodotto: np.ndarray) -> dict[str, Any]:
    """Differenze prodotto - riferimento su valori appaiati gia' scelti."""
    differenza = prodotto.astype(np.float64) - riferimento.astype(np.float64)
    if not differenza.size:
        return {
            "celle": 0, "mae": None, "scarto": None, "quota_oltre_soglia": None,
            "media_riferimento": None, "media_prodotto": None,
        }
    return {
        "celle": int(differenza.size),
        "mae": float(np.abs(differenza).mean()),
        "scarto": float(differenza.mean()),
        "quota_oltre_soglia": float((np.abs(differenza) > SOGLIA_DIFFERENZA).mean()),
        "media_riferimento": float(riferimento.mean()),
        "media_prodotto": float(prodotto.mean()),
    }


def confronta(
    riferimento: np.ndarray, prodotto: np.ndarray, maschera: np.ndarray
) -> dict[str, Any]:
    """Metriche sulle celle della `maschera` viste in entrambi i canali, e quante ne vede ognuno."""
    viste = maschera & np.isfinite(riferimento) & np.isfinite(prodotto)
    return {
        **metriche(riferimento[viste], prodotto[viste]),
        "viste_riferimento": int((maschera & np.isfinite(riferimento)).sum()),
        "viste_prodotto": int((maschera & np.isfinite(prodotto)).sum()),
    }


def percorso_in_cache(cache: Path, prodotto: str, url: str) -> Path:
    """Dove tenere il granulo; il nome viene dal catalogo, quindi si controlla."""
    nome = url.rsplit("/", 1)[-1]
    if not NOME_GRANULO.fullmatch(nome) or ".." in nome:
        raise ValueError(f"Nome di granulo non ammesso: {nome!r}")
    percorso = (cache / prodotto / nome).resolve()
    if not percorso.is_relative_to(cache.resolve()):
        raise ValueError(f"Granulo fuori dalla cache: {nome!r}")
    return percorso


def contenuto_granulo(cliente: ClienteNsidc, cache: Path, prodotto: str, url: str) -> bytes:
    """Il granulo dalla cache, oppure scaricato e salvato (scrittura atomica)."""
    percorso = percorso_in_cache(cache, prodotto, url)
    if percorso.is_file() and percorso.stat().st_size > 0:
        return percorso.read_bytes()
    contenuto = cliente.scarica(url)
    percorso.parent.mkdir(parents=True, exist_ok=True)
    temporaneo = percorso.with_name(percorso.name + ".part")
    temporaneo.write_bytes(contenuto)
    temporaneo.replace(percorso)
    return contenuto


def _numero(valore: float | None, cifre: int = 3) -> str:
    return "-" if valore is None else f"{valore:.{cifre}f}"


def riassunto_markdown(risultato: dict[str, Any]) -> str:
    """Tabella per giorno e righe complessive, in breve."""
    riferimento = risultato["riferimento"]
    righe = [
        f"# Confronto {riferimento} - {', '.join(risultato['prodotti'])} sui giorni comuni",
        "",
        f"Generato da `scripts/confronta_neve_viirs.py` il {risultato['creato_utc']} "
        f"(config `{risultato['config']}`). {risultato['definizione']}",
        f"Regioni: dominio intero; {risultato['regioni']['dolomiti']}.",
        "",
        "| giorno | prodotto | regione | celle | MAE | scarto | quota abs > 0,2 "
        "| media rif. | media prod. |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for giorno, voce in risultato["giorni"].items():
        for prodotto in risultato["prodotti"]:
            for regione, valori in voce.get(prodotto, {}).items():
                righe.append(
                    f"| {giorno} | {prodotto} | {regione} | {valori['celle']} "
                    f"| {_numero(valori['mae'])} | {_numero(valori['scarto'])} "
                    f"| {_numero(valori['quota_oltre_soglia'])} "
                    f"| {_numero(valori['media_riferimento'])} "
                    f"| {_numero(valori['media_prodotto'])} |"
                )
    righe += ["", "Tutti i giorni insieme (celle-giorno viste in entrambi):", ""]
    for prodotto, regioni in risultato["complessivo"].items():
        for regione, valori in regioni.items():
            righe.append(
                f"- {prodotto}, {regione}: MAE {_numero(valori['mae'])}, scarto "
                f"{_numero(valori['scarto'])}, quota abs > 0,2 "
                f"{_numero(valori['quota_oltre_soglia'])} su {valori['celle']} celle-giorno "
                f"(medie {_numero(valori['media_riferimento'])} contro "
                f"{_numero(valori['media_prodotto'])})"
            )
    if risultato["giorni_saltati"]:
        saltati = ", ".join(f"{g} ({m})" for g, m in risultato["giorni_saltati"].items())
        righe += ["", f"Giorni saltati: {saltati}."]
    return "\n".join(righe) + "\n"


def leggi_argomenti(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument(
        "--giorni",
        nargs="+",
        type=date.fromisoformat,
        default=[date.fromisoformat(giorno) for giorno in GIORNI],
    )
    parser.add_argument("--prodotti", nargs="+", default=["VNP10C1", "VJ110C1"])
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument(
        "--uscita", type=Path, required=True, help="percorso senza estensione: .json e .md"
    )
    parser.add_argument("--env-file", type=Path, default=PROJECT_ROOT / ".env")
    argomenti = parser.parse_args(argv)
    sconosciuti = sorted(set(argomenti.prodotti) - set(FONTI))
    if sconosciuti or len(set(argomenti.prodotti)) != len(argomenti.prodotti):
        parser.error(f"--prodotti fra {sorted(FONTI)}, senza ripetizioni (errati {sconosciuti})")
    if len(argomenti.prodotti) < 2:
        parser.error("--prodotti: il riferimento e almeno un prodotto da confrontare")
    return argomenti


def main(argv: list[str] | None = None) -> int:
    argomenti = leggi_argomenti(argv)
    load_env_file(argomenti.env_file)
    utente, parola = os.environ.get("EARTHDATA_USERNAME"), os.environ.get("EARTHDATA_PASSWORD")
    if not utente or not parola:
        raise SystemExit("Mancano EARTHDATA_USERNAME e EARTHDATA_PASSWORD (file .env)")
    uscita = argomenti.uscita if argomenti.uscita.is_absolute() else PROJECT_ROOT / argomenti.uscita
    config = Config.load(argomenti.config, project_root=PROJECT_ROOT)
    latitudini, longitudini = config.region.latitudes, config.region.longitudes
    with xr.open_zarr(config.static_path, consolidated=True, chunks=None) as statico:
        terra = np.asarray(statico[LAND_SEA_VARIABLE].values, dtype=np.float32)
    regioni = {
        "dominio": np.ones(terra.shape, dtype=bool),
        "dolomiti": cerchio_di_focus(latitudini, longitudini),
    }
    riferimento, altri = argomenti.prodotti[0], argomenti.prodotti[1:]
    giorni = sorted(set(argomenti.giorni))
    catalogo: dict[str, dict[date, str]] = {}
    for prodotto in argomenti.prodotti:
        catalogo[prodotto] = {}
        for primo, ultimo in blocchi_di_giorni(giorni):
            catalogo[prodotto].update(elenca_granuli(prodotto, primo, ultimo))
    cliente = ClienteNsidc(utente, parola)
    appaiati: dict[str, dict[str, list[tuple[np.ndarray, np.ndarray]]]] = {
        prodotto: {regione: [] for regione in regioni} for prodotto in altri
    }
    per_giorno: dict[str, dict[str, Any]] = {}
    saltati: dict[str, str] = {}
    for giorno in giorni:
        presenti = [prodotto for prodotto in argomenti.prodotti if giorno in catalogo[prodotto]]
        if riferimento not in presenti or len(presenti) < 2:
            assenti = [prodotto for prodotto in argomenti.prodotti if prodotto not in presenti]
            saltati[giorno.isoformat()] = f"assenti nel catalogo: {', '.join(assenti)}"
            print(f"{giorno}: saltato ({saltati[giorno.isoformat()]})", flush=True)
            continue
        canali = {}
        granuli = {}
        for prodotto in presenti:
            url = catalogo[prodotto][giorno]
            contenuto = contenuto_granulo(cliente, argomenti.cache, prodotto, url)
            neve, sereno = campi_su_h(contenuto, prodotto, latitudini, longitudini)
            canali[prodotto] = canale_del_giorno(neve, sereno, terra)
            granuli[prodotto] = url.rsplit("/", 1)[-1]
        voce: dict[str, Any] = {"granuli": granuli}
        for prodotto in presenti[1:]:
            voce[prodotto] = {}
            for regione, maschera in regioni.items():
                voce[prodotto][regione] = confronta(canali[riferimento], canali[prodotto], maschera)
                viste = maschera & np.isfinite(canali[riferimento]) & np.isfinite(canali[prodotto])
                appaiati[prodotto][regione].append(
                    (canali[riferimento][viste], canali[prodotto][viste])
                )
            dominio, dolomiti = voce[prodotto]["dominio"], voce[prodotto]["dolomiti"]
            print(
                f"{giorno} {prodotto}: dominio {dominio['celle']} celle MAE "
                f"{_numero(dominio['mae'])} scarto {_numero(dominio['scarto'])}; Dolomiti "
                f"{dolomiti['celle']} celle MAE {_numero(dolomiti['mae'])} scarto "
                f"{_numero(dolomiti['scarto'])}",
                flush=True,
            )
        per_giorno[giorno.isoformat()] = voce
    complessivo = {
        prodotto: {
            regione: metriche(
                np.concatenate([coppia[0] for coppia in coppie] or [np.empty(0)]),
                np.concatenate([coppia[1] for coppia in coppie] or [np.empty(0)]),
            )
            for regione, coppie in regioni_appaiate.items()
        }
        for prodotto, regioni_appaiate in appaiati.items()
    }
    celle_dolomiti = int(regioni["dolomiti"].sum())
    config_usata = Path(argomenti.config).resolve()
    if config_usata.is_relative_to(PROJECT_ROOT):
        config_usata = config_usata.relative_to(PROJECT_ROOT)
    risultato = {
        "creato_utc": f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ}",
        "config": config_usata.as_posix(),
        "riferimento": riferimento,
        "prodotti": altri,
        "definizione": (
            "Valore confrontato: canale di neve di un giorno (`ultimo_sereno` sui campi dello "
            "store, terra >= 0,1, terra serena >= 0,5); differenze prodotto meno riferimento "
            f"sulle celle viste in entrambi, soglia {SOGLIA_DIFFERENZA}."
        ),
        "regioni": {
            "dominio": f"{terra.size} celle",
            "dolomiti": (
                f"Dolomiti = cerchio di 1,5 gradi attorno a Vigo di Cadore ({VIGO_LATITUDE} N, "
                f"{VIGO_LONGITUDE} E), {celle_dolomiti} celle (`valutazione_quota`)"
            ),
        },
        "giorni": per_giorno,
        "complessivo": complessivo,
        "giorni_saltati": saltati,
    }
    uscita.parent.mkdir(parents=True, exist_ok=True)
    uscita.with_name(uscita.name + ".json").write_text(
        json.dumps(risultato, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    uscita.with_name(uscita.name + ".md").write_text(
        riassunto_markdown(risultato), encoding="utf-8"
    )
    for prodotto, regioni_valori in complessivo.items():
        for regione, valori in regioni_valori.items():
            print(
                f"complessivo {prodotto} {regione}: {valori['celle']} celle-giorno MAE "
                f"{_numero(valori['mae'])} scarto {_numero(valori['scarto'])} quota > "
                f"{SOGLIA_DIFFERENZA} {_numero(valori['quota_oltre_soglia'])}",
                flush=True,
            )
    print(f"scritti {uscita.name}.json e .md ({len(per_giorno)} giorni confrontati)", flush=True)
    return 0 if per_giorno else 1


if __name__ == "__main__":
    raise SystemExit(main())
