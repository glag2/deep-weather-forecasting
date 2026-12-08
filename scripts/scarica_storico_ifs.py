"""Storico delle corse IFS delle 00 UTC sul riquadro delle Dolomiti, per la correzione locale.

Per ogni giorno salva `<emissione>_ifs_dolomiti.npz` nel formato della cache di
`scripts/verifica_p.py` (`campi_ifs`): t2m, tcc, u10, v10, tp e sf agli step +6...+120 h sulle celle
del riquadro dei file `_dolomiti.npz` di P, tp e sf cumulate dall'inizio della corsa. Prende gli
step gia' raccolti in `datasets/operational_forecast_steps` quando ci sono, altrimenti li chiede a
una copia di ECMWF Open Data (corse a 0,25 gradi dal 29/02/2024): di default quella del Microsoft
Planetary Computer, con il token SAS anonimo del suo servizio, perche' il mirror AWS di ECMWF
risponde 503 SlowDown alle GET; `--fonte aws` usa il mirror. Per ogni step l'indice e i soli
messaggi dei sei campi con richieste HTTP Range (tcc e sf sono pubblicati solo da fine novembre
2025: prima restano NaN), poi tiene il riquadro e cancella il GRIB. Va dal giorno piu'
recente indietro e riprende da dove si era fermato: un file che non si legge per intero (scrittura
interrotta) si rifa'. Annota in `mancanti.txt` i giorni che la copia non ha, con la copia: un
giorno assente da una si ritenta con l'altra (la copia del Planetary Computer non ha i GRIB del
26/01-09/02/2025, il mirror AWS si').

Uso:
    python -u scripts/scarica_storico_ifs.py                          # dal 29/02/2024 a ieri
    python -u scripts/scarica_storico_ifs.py --da 2025-01-01 --a 2025-01-31
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from http.client import HTTPException
from itertools import repeat
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request

import numpy as np

from dwf.config import Config
from dwf.data.archivio_ifs import ConversioneIFSException
from dwf.data.features import ritenta_se_bloccato
from dwf.data.operational import OperationalRun, analysis_entry, read_index
from dwf.registro import registra_esecuzione
from scripts.archivio_operativo import download_atomic, download_selected_atomic, open_with_retry
from scripts.verifica_p import (
    ARCHIVIO_STEP,
    CAMPI_STEP,
    CARTELLA_PREVISIONI,
    CONFIG_P,
    RADICE,
    campi_ifs,
    decodifica_step,
)

CARTELLA_STORICO = RADICE / "datasets" / "ifs_corse_dolomiti"
PRIMO_GIORNO_MIRROR = date(2024, 2, 29)
SCADENZE = 20
TENTATIVI_GIORNO = 5
ATTESA_RIPROVA_S = 60
# Fino a novembre 2025 gli step pubblicati non hanno tcc e sf: nel file restano NaN.
CAMPI_OBBLIGATORI = ("t2m", "u10", "v10", "tp")
COPIA_PC = "https://ai4edataeuwest.blob.core.windows.net/ecmwf"
TOKEN_PC = "https://planetarycomputer.microsoft.com/api/sas/v1/token/ai4edataeuwest/ecmwf"
ANTICIPO_TOKEN = timedelta(minutes=10)


class FirmaPC:
    """Token SAS anonimo della copia del Planetary Computer, chiesto di nuovo poco prima che
    scada."""

    def __init__(self) -> None:
        self._token = ""
        self._scadenza = datetime.min.replace(tzinfo=UTC)

    def __call__(self) -> str:
        if datetime.now(UTC) + ANTICIPO_TOKEN >= self._scadenza:
            richiesta = Request(
                TOKEN_PC, headers={"User-Agent": "deep-weather-forecasting/operational"}
            )
            with open_with_retry(richiesta) as risposta:
                dati = json.load(risposta)
            self._token = str(dati["token"])
            self._scadenza = datetime.fromisoformat(dati["msft:expiry"])
        return self._token


def indirizzi(corsa: OperationalRun, firma: FirmaPC | None) -> tuple[str, str]:
    """Indice e GRIB dello step: dal mirror AWS senza firma, altrimenti dalla copia del Planetary
    Computer, che ha gli stessi percorsi."""
    if firma is None:
        return corsa.index_url, corsa.grib_url
    radice, token = f"{COPIA_PC}/{corsa.directory_token}/{corsa.stem}", firma()
    return f"{radice}.index?{token}", f"{radice}.grib2?{token}"


def nome_corsa(giorno: date) -> str:
    return f"{giorno:%Y%m%d}00_ifs_dolomiti.npz"


def corsa_salvata(file: Path) -> bool:
    """Vero se il file della corsa c'e' e il suo zip si legge per intero (CRC di ogni membro): uno
    troncato da una scrittura interrotta vale come mancante."""
    try:
        with zipfile.ZipFile(file) as archivio:
            return archivio.testzip() is None
    except (OSError, EOFError, ValueError, zipfile.BadZipFile, zlib.error):
        return False


def leggi_mancanti(file: Path) -> dict[date, set[str]]:
    """Giorno -> copie che non l'hanno, da `mancanti.txt` (righe "giorno copia ..."). Le righe col
    solo giorno, scritte prima del 05/12/2026, non dicono la copia: il giorno si ritenta."""
    mancanti: dict[date, set[str]] = {}
    if file.exists():
        for riga in file.read_text(encoding="utf-8").splitlines():
            parti = riga.split()
            if parti:
                mancanti.setdefault(date.fromisoformat(parti[0]), set()).update(parti[1:])
    return mancanti


def scrivi_mancanti(file: Path, mancanti: dict[date, set[str]]) -> None:
    """`mancanti.txt` in ordine di giorno, scritto accanto e poi rinominato."""
    righe = [" ".join([str(giorno), *sorted(fonti)]) for giorno, fonti in sorted(mancanti.items())]
    parziale = file.with_name(f"{file.name}.parziale")
    parziale.write_text("".join(f"{riga}\n" for riga in righe), encoding="utf-8")
    ritenta_se_bloccato(parziale.replace)(file)


def giorni_da_fare(
    da: date, a: date, cartella: Path, mancanti: dict[date, set[str]], fonte: str
) -> list[date]:
    """I giorni senza una corsa salvata che si legga, dal piu' recente; si saltano solo quelli che
    la `fonte` in uso non ha (`mancanti`: giorno -> copie che non l'hanno)."""
    giorni = [a - timedelta(days=passo) for passo in range((a - da).days + 1)]
    return [
        giorno
        for giorno in giorni
        if fonte not in mancanti.get(giorno, set())
        and not corsa_salvata(cartella / nome_corsa(giorno))
    ]


def riquadro_delle_dolomiti(cartella_previsioni: Path) -> tuple[np.ndarray, np.ndarray]:
    """Latitudini e longitudini del riquadro dei file `_dolomiti.npz` della finale."""
    file = sorted(cartella_previsioni.glob("*_h_6h_5g_finale_dolomiti.npz"))
    if not file:
        raise SystemExit(f"Nessun file _dolomiti.npz della finale in {cartella_previsioni}")
    with np.load(file[-1]) as campi:
        return campi["latitudini"], campi["longitudini"]


def scarica_step(
    corsa: OperationalRun, url: tuple[str, str], temporanea: Path, assente: tuple[int, ...]
) -> tuple[Path, int, tuple[str, ...]] | None:
    """I campi di `CAMPI_STEP` che lo step ha, nella cartella temporanea, i byte scaricati e i
    loro nomi; None se manca lo step (indice o GRIB) o uno dei `CAMPI_OBBLIGATORI`."""
    indice = temporanea / f"{corsa.stem}.index"
    grib = temporanea / f"{corsa.stem}.grib2"
    try:
        download_atomic(url[0], indice)
        voci = read_index(indice)
    except HTTPError as errore:
        if errore.code in assente:
            return None
        raise
    except ValueError:
        return None
    presenti = tuple(
        nome for nome in CAMPI_STEP if analysis_entry(voci, nome, corsa.step_hours) is not None
    )
    if not set(CAMPI_OBBLIGATORI) <= set(presenti):
        return None
    try:
        scaricati = download_selected_atomic(url[1], voci, grib, corsa.step_hours, presenti)
    except HTTPError as errore:
        # La copia del Planetary Computer ha indici senza GRIB (26/01-09/02/2025): non torna.
        if errore.code in assente:
            return None
        raise
    indice.unlink()
    return grib, scaricati, presenti


def corsa_dal_mirror(
    giorno: date,
    latitudini: np.ndarray,
    longitudini: np.ndarray,
    temporanea: Path,
    paralleli: int,
    firma: FirmaPC | None = None,
) -> tuple[dict[str, np.ndarray], int] | None:
    """I sei campi della corsa delle 00 UTC dalla copia, cumulati per step, NaN quelli che non
    ha; None se manca.

    Scarica `paralleli` step alla volta e li decodifica in ordine in questo thread.
    """
    # S3 risponde 403 a un oggetto che non c'e'; per Azure 403 e' una firma scaduta, da riprovare.
    assente = (404,) if firma is not None else (403, 404)
    corse = [OperationalRun(giorno, 0, 6 * passo) for passo in range(1, SCADENZE + 1)]
    # Firma chiesta qui, una volta: vale ancora almeno ANTICIPO_TOKEN, piu' di una corsa.
    url = [indirizzi(corsa, firma) for corsa in corse]
    with ThreadPoolExecutor(max_workers=paralleli) as esecutore:
        step = list(esecutore.map(scarica_step, corse, url, repeat(temporanea), repeat(assente)))
    if any(esito is None for esito in step):
        return None
    passi = []
    for grib, _, presenti in step:
        try:
            campi = decodifica_step(grib, latitudini, longitudini, presenti)
        except ConversioneIFSException:
            return None
        vuoto = np.full_like(campi["t2m"], np.nan)
        passi.append({nome: campi.get(nome, vuoto) for nome in CAMPI_STEP})
        grib.unlink()
    cumulate = {nome: np.stack([passo[nome] for passo in passi]) for nome in CAMPI_STEP}
    return cumulate, sum(scaricati for _, scaricati, _ in step)


def salva_corsa(
    cartella: Path,
    giorno: date,
    latitudini: np.ndarray,
    longitudini: np.ndarray,
    cumulate: dict[str, np.ndarray],
) -> None:
    parziale = cartella / f"{nome_corsa(giorno)}.parziale.npz"
    np.savez_compressed(parziale, latitudini=latitudini, longitudini=longitudini, **cumulate)
    ritenta_se_bloccato(parziale.replace)(cartella / nome_corsa(giorno))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ieri = datetime.now(UTC).date() - timedelta(days=1)
    parser.add_argument("--da", type=date.fromisoformat, default=PRIMO_GIORNO_MIRROR)
    parser.add_argument("--a", type=date.fromisoformat, default=ieri)
    parser.add_argument("--cartella", type=Path, default=CARTELLA_STORICO)
    parser.add_argument("--min-free-gb", type=float, default=8.0)
    parser.add_argument("--paralleli", type=int, default=10, help="step scaricati insieme")
    parser.add_argument("--pausa", type=float, default=1.0, help="secondi fra due corse")
    parser.add_argument("--fonte", choices=("pc", "aws"), default="pc")
    args = parser.parse_args()
    if args.a < args.da:
        parser.error("--a viene prima di --da")
    if not 1 <= args.paralleli <= SCADENZE:
        parser.error(f"--paralleli fra 1 e {SCADENZE}")
    firma = FirmaPC() if args.fonte == "pc" else None

    config = Config.load(CONFIG_P, project_root=RADICE)
    soglia_tp = next(
        float(bersaglio.threshold) for bersaglio in config.targets if bersaglio.name == "tp"
    )
    latitudini, longitudini = riquadro_delle_dolomiti(CARTELLA_PREVISIONI)
    args.cartella.mkdir(parents=True, exist_ok=True)
    file_mancanti = args.cartella / "mancanti.txt"
    mancanti = leggi_mancanti(file_mancanti)
    giorni = giorni_da_fare(args.da, args.a, args.cartella, mancanti, args.fonte)
    print(
        f"{len(giorni)} corse da salvare dal {args.a} al {args.da}, riquadro "
        f"{latitudini.size}x{longitudini.size} celle, in {args.cartella}",
        flush=True,
    )
    inizio, megabyte, rinviati = time.monotonic(), 0.0, []
    for numero, giorno in enumerate(giorni, 1):
        libero = shutil.disk_usage(args.cartella).free / 1e9
        if libero < args.min_free_gb:
            print(f"fermo: {libero:.1f} GB liberi, meno di {args.min_free_gb}", flush=True)
            return 1
        emissione = datetime(giorno.year, giorno.month, giorno.day)
        if (
            campi_ifs(
                emissione,
                SCADENZE,
                latitudini,
                longitudini,
                soglia_tp,
                ARCHIVIO_STEP,
                args.cartella,
            )
            is not None
        ):
            fonte = "archivio"
        elif giorno < PRIMO_GIORNO_MIRROR:
            continue
        else:
            for tentativo in range(1, TENTATIVI_GIORNO + 1):
                try:
                    with tempfile.TemporaryDirectory(dir=args.cartella) as temporanea:
                        esito = corsa_dal_mirror(
                            giorno, latitudini, longitudini, Path(temporanea), args.paralleli, firma
                        )
                    break
                except (OSError, RuntimeError, HTTPException) as errore:
                    if tentativo == TENTATIVI_GIORNO:
                        esito = errore
                        break
                    time.sleep(ATTESA_RIPROVA_S * tentativo)
            if isinstance(esito, Exception):
                rinviati.append(giorno)
                print(f"{giorno}: rinviato ({type(esito).__name__}: {esito})", flush=True)
                continue
            if esito is None:
                mancanti.setdefault(giorno, set()).add(args.fonte)
                scrivi_mancanti(file_mancanti, mancanti)
                print(f"{giorno}: assente dalla copia ({args.fonte})", flush=True)
                continue
            cumulate, scaricati = esito
            salva_corsa(args.cartella, giorno, latitudini, longitudini, cumulate)
            megabyte += scaricati / 1e6
            fonte = args.fonte
            time.sleep(args.pausa)
        if mancanti.pop(giorno, None) is not None:
            scrivi_mancanti(file_mancanti, mancanti)
        trascorsi = time.monotonic() - inizio
        if numero % 10 == 0 or numero == len(giorni):
            restanti = trascorsi / numero * (len(giorni) - numero)
            print(
                f"{numero}/{len(giorni)} ({giorno}, {fonte}): {megabyte:.0f} MB scaricati in "
                f"{trascorsi / 60:.0f} min, mancano ~{restanti / 3600:.1f} h",
                flush=True,
            )
    occupati = sum(file.stat().st_size for file in args.cartella.glob("*.npz")) / 1e6
    print(
        f"fatto: {occupati:.0f} MB in {args.cartella}; assenti dalla copia {len(mancanti)}, "
        f"rinviati {len(rinviati)}",
        flush=True,
    )
    return 1 if rinviati else 0


if __name__ == "__main__":
    with registra_esecuzione("scarica_storico_ifs"):
        esito = main()
    raise SystemExit(esito)
