"""Aggiorna su richiesta le nuvole Meteosat (CLM MSG a 0 gradi) degli slot d'ingresso di P.

Per le finestre di `--slot-finestra` slot con emissione ogni 24 ore da `--fino-a` meno
`--giorni` giorni fino a `--fino-a`, elenca gli slot non osservati ne' nello store di
addestramento `msg_clm_griglia.zarr` ne' nello store operativo `msg_clm_recente.zarr`. Senza
`--scarica` non scarica e non scrive nulla. Con `--scarica` prende ogni slot mancante dal Data
Store EUMETSAT (API REST; token con `EUMETSAT_CONSUMER_KEY`/`EUMETSAT_CONSUMER_SECRET` da `.env`,
mai stampate) con la regola storica di `download_meteosat_cloud_masks_direct.py` (prodotto piu'
vicino entro 45 minuti, altrimenti l'ultimo delle 6 ore prima), lo converte con il codice storico
(`dwf.data.nuvole_operative`) e lo scrive nello store operativo, che si crea e si allunga da solo;
lo store di addestramento non si scrive mai. Gli slot piu' recenti di `--attesa-minuti` restano
fuori: il prodotto delle 00 esce verso le 00:14 e la scelta del piu' vicino guarda fino a +45
minuti. Ripetibile: salta gli slot osservati, riusa gli zip gia' scaricati e integri, registra
ogni slot nel manifest `msg_clm_recente_manifest.json`. Esce con 0 se non manca nulla (salvo gli
slot troppo recenti), con 1 altrimenti.

Uso (dalla radice del progetto):
    python scripts/aggiorna_nuvole_meteosat.py --fino-a 2026-12-01T00
    python scripts/aggiorna_nuvole_meteosat.py --fino-a 2026-12-01T00 --giorni 3 --scarica
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

from download_meteosat_cloud_masks_direct import COLLECTION, download_target, target_key

from dwf.credentials import load_env_file
from dwf.data.nuvole_operative import (
    GEOMETRIA_STORICA,
    ConvertitoreStorico,
    NuvoleError,
    controlla_slot,
    controlla_store_operativo,
    costruttore_storico,
    fonte_degli_istanti,
    leggi_stato,
    posizione_nello_store,
    prepara_store_operativo,
    scrivi_frazioni,
    segna_osservato,
    slot_richiesti,
)
from dwf.registro import registra_esecuzione

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS = PROJECT_ROOT / "datasets"
STORE_STORICO = DATASETS / "msg_clm_griglia.zarr"
STORE_OPERATIVO = DATASETS / "msg_clm_recente.zarr"
CARTELLA_ARCHIVI = DATASETS / "raw_meteosat_clm_recente"
# L'archivio da cui `costruisci_maschere_griglia.py` ha calcolato `indice_seviri.npz`: il primo
# del manifest di `raw_meteosat_clm_full`.
ARCHIVIO_RIFERIMENTO = (
    DATASETS / "raw_meteosat_clm_full" / "2009" / "01" / "clm_full_20090101T1800Z.zip"
)
INDICE_STORICO = DATASETS / "tables_g_4slot" / "indice_seviri.npz"
SLOT_FINESTRA = 21
# I default di `download_meteosat_cloud_masks_direct.py`, registrati nel manifest storico.
SCARTO_MASSIMO = timedelta(minutes=45)
RIEMPIMENTO_MASSIMO = timedelta(minutes=360)
URL_TOKEN = "https://api.eumetsat.int/token"
URL_RICERCA = "https://api.eumetsat.int/data/search-products/1.0.0/os"
DOMINIO_API = "eumetsat.int"
PRODOTTI_PER_PAGINA = 100
BLOCCO_SCADUTO = timedelta(hours=2)
VARIABILE_CHIAVE = "EUMETSAT_CONSUMER_KEY"
VARIABILE_SEGRETO = "EUMETSAT_CONSUMER_SECRET"


# --------------------------------------------------------------------------- #
# Data Store EUMETSAT via REST, con l'interfaccia di `eumdac` usata da `download_target`
# --------------------------------------------------------------------------- #


def controlla_url(url: str) -> str:
    """Solo HTTPS verso EUMETSAT: gli indirizzi dei prodotti arrivano dalle risposte del server."""
    parti = urlsplit(url)
    host = parti.hostname or ""
    if parti.scheme != "https" or not (host == DOMINIO_API or host.endswith("." + DOMINIO_API)):
        raise RuntimeError(f"Indirizzo non ammesso: {parti.scheme}://{host}")
    return url


def _iso(istante: datetime) -> str:
    if istante.tzinfo is not None:
        istante = istante.astimezone(UTC)
    return istante.strftime("%Y-%m-%dT%H:%M:%SZ")


class SessioneDataStore:
    """Token del Data Store (client credentials) e richieste GET autenticate."""

    def __init__(self, chiave: str, segreto: str, timeout_s: float = 120.0) -> None:
        import requests

        self._http = requests.Session()
        self._credenziali = (chiave, segreto)
        self._timeout_s = timeout_s
        self._token: str | None = None

    def rinnova_token(self) -> int:
        """Chiede un token nuovo; restituisce la sua durata in secondi."""
        risposta = self._http.post(
            URL_TOKEN,
            data={"grant_type": "client_credentials"},
            auth=self._credenziali,
            timeout=self._timeout_s,
        )
        risposta.raise_for_status()
        contenuto = risposta.json()
        self._token = contenuto["access_token"]
        return int(contenuto.get("expires_in", 0))

    def get(self, url: str, **opzioni: Any):
        if self._token is None:
            self.rinnova_token()
        for tentativo in (1, 2):
            risposta = self._http.get(
                controlla_url(url),
                headers={"Authorization": f"Bearer {self._token}"},
                timeout=self._timeout_s,
                **opzioni,
            )
            if risposta.status_code == 401 and tentativo == 1:
                # Token scaduto durante un aggiornamento lungo.
                risposta.close()
                self.rinnova_token()
                continue
            risposta.raise_for_status()
            controlla_url(risposta.url)
            return risposta
        raise AssertionError("irraggiungibile")


class _Flusso:
    """`read()` a pezzi sul corpo di una risposta, come il flusso di `eumdac`."""

    def __init__(self, risposta: Any) -> None:
        self._pezzi = risposta.iter_content(chunk_size=1024 * 1024)

    def read(self, _dimensione: int = -1) -> bytes:
        return next(self._pezzi, b"")


class ProdottoDataStore:
    """Un prodotto della ricerca: identificativo, indirizzo e pubblicazione; `open()` lo scarica."""

    def __init__(
        self, sessione: SessioneDataStore, identificativo: str, url: str, pubblicato: str | None
    ) -> None:
        self.id = identificativo
        self.url = controlla_url(url)
        self.pubblicato = pubblicato
        self._sessione = sessione

    def __str__(self) -> str:
        return self.id

    @contextmanager
    def open(self) -> Iterator[_Flusso]:
        risposta = self._sessione.get(self.url, stream=True)
        try:
            yield _Flusso(risposta)
        finally:
            risposta.close()


class CollezioneDataStore:
    """Ricerca per intervallo di sensing in una collezione, come `eumdac` `Collection.search`."""

    def __init__(self, sessione: SessioneDataStore, nome: str) -> None:
        self._sessione = sessione
        self.nome = nome

    def search(self, dtstart: datetime, dtend: datetime) -> list[ProdottoDataStore]:
        prodotti: list[ProdottoDataStore] = []
        while True:
            pagina = self._sessione.get(
                URL_RICERCA,
                params={
                    "format": "json",
                    "pi": self.nome,
                    "dtstart": _iso(dtstart),
                    "dtend": _iso(dtend),
                    "si": len(prodotti),
                    "c": PRODOTTI_PER_PAGINA,
                },
            ).json()
            elementi = pagina.get("features") or []
            prodotti.extend(self._prodotto(elemento) for elemento in elementi)
            # `totalResults` arriva anche in notazione esponenziale (1.629638E6).
            if not elementi or len(prodotti) >= int(float(pagina.get("totalResults", 0))):
                return prodotti

    def _prodotto(self, elemento: dict[str, Any]) -> ProdottoDataStore:
        proprieta = elemento.get("properties") or {}
        identificativo = str(proprieta.get("identifier") or elemento["id"])
        dati = (proprieta.get("links") or {}).get("data") or []
        url = dati[0]["href"] if dati else (
            f"https://api.{DOMINIO_API}/data/download/1.0.0/collections/"
            f"{quote(self.nome, safe='')}/products/{quote(identificativo, safe='')}"
        )
        return ProdottoDataStore(self._sessione, identificativo, url, proprieta.get("updated"))


# --------------------------------------------------------------------------- #
# Manifest e blocco
# --------------------------------------------------------------------------- #


def leggi_manifest(percorso: Path) -> dict[str, dict[str, Any]]:
    return json.loads(percorso.read_text(encoding="utf-8")) if percorso.exists() else {}


def scrivi_manifest(percorso: Path, manifest: dict[str, dict[str, Any]]) -> None:
    """Sostituzione atomica, ritentata: su Windows un lettore esterno blocca il file un attimo."""
    temporaneo = percorso.with_name(percorso.name + ".part")
    temporaneo.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    for attesa_s in (0.5, 2.0, 5.0, 15.0, None):
        try:
            temporaneo.replace(percorso)
            return
        except PermissionError:
            if attesa_s is None:
                raise
            time.sleep(attesa_s)


@contextmanager
def blocco_esclusivo(percorso: Path) -> Iterator[None]:
    """Un solo aggiornamento alla volta; un blocco piu' vecchio di 2 ore e' di un processo morto."""
    try:
        descrittore = os.open(percorso, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        if time.time() - percorso.stat().st_mtime < BLOCCO_SCADUTO.total_seconds():
            raise SystemExit(f"Aggiornamento delle nuvole gia' in corso ({percorso})") from None
        percorso.unlink()
        descrittore = os.open(percorso, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        os.write(descrittore, f"{os.getpid()} {datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ}\n".encode())
    finally:
        os.close(descrittore)
    try:
        yield
    finally:
        percorso.unlink(missing_ok=True)


def zip_integro(record: dict[str, Any] | None) -> bool:
    """Lo zip del record scaricato esiste e ha lo SHA-256 registrato."""
    if not record or record.get("status") != "downloaded":
        return False
    percorso = Path(str(record.get("path", "")))
    return percorso.is_file() and (
        hashlib.sha256(percorso.read_bytes()).hexdigest() == record.get("sha256")
    )


# --------------------------------------------------------------------------- #
# Aggiornamento
# --------------------------------------------------------------------------- #


def istante_slot(testo: str) -> datetime:
    try:
        return controlla_slot(datetime.strptime(testo, "%Y-%m-%dT%H"))
    except (ValueError, NuvoleError) as errore:
        raise argparse.ArgumentTypeError(
            f"atteso AAAA-MM-GGTHH UTC con ora 00, 06, 12 o 18, non {testo!r}"
        ) from errore


def ultimo_slot_pubblicato(adesso: datetime, attesa: timedelta) -> datetime:
    limite = adesso - attesa
    return limite.replace(hour=limite.hour - limite.hour % 6, minute=0, second=0, microsecond=0)


def _ora(istante: datetime) -> str:
    return f"{istante:%Y-%m-%d %H} UTC"


def scarica_e_scrivi(
    da_scaricare: list[datetime],
    argomenti: argparse.Namespace,
    manifest: dict[str, dict[str, Any]],
    percorso_manifest: Path,
) -> None:
    """Scarica, converte e scrive gli slot; `osservato` dopo il manifest, uno slot alla volta."""
    load_env_file(argomenti.env_file)
    chiave, segreto = os.environ.get(VARIABILE_CHIAVE), os.environ.get(VARIABILE_SEGRETO)
    if not chiave or not segreto:
        raise SystemExit(f"Mancano {VARIABILE_CHIAVE} e {VARIABILE_SEGRETO} (file .env)")
    radici = Path(os.environ.get("TEMP", "")) / "dwf_bench" / "windows_roots.pem"
    if radici.is_file():
        # Proxy che ricifra il TLS, come negli altri script di download.
        os.environ.setdefault("REQUESTS_CA_BUNDLE", str(radici))
    eta_minuti = costruttore_storico().eta_minuti

    with blocco_esclusivo(argomenti.store.with_name(argomenti.store.name + ".lock")):
        stato = prepara_store_operativo(argomenti.store, argomenti.storico, max(da_scaricare))
        collezione = CollezioneDataStore(SessioneDataStore(chiave, segreto), COLLECTION)
        convertitore = ConvertitoreStorico(
            argomenti.riferimento, argomenti.indice, argomenti.archivi / "indici"
        )
        for istante in da_scaricare:
            obiettivo = istante.replace(tzinfo=UTC)
            chiave_slot = target_key(obiettivo)
            adesso = f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ}"
            record = manifest.get(chiave_slot)
            try:
                if not zip_integro(record):
                    record = download_target(
                        collezione, obiettivo, argomenti.archivi, argomenti.tentativi,
                        SCARTO_MASSIMO, RIEMPIMENTO_MASSIMO,
                    )
                if record["status"] != "downloaded":
                    manifest[chiave_slot] = {**record, "controllato_utc": adesso}
                    print(f"  {_ora(istante)}  nessun prodotto da -6 h a +45 min", flush=True)
                    continue
                frazioni, geometria = convertitore.frazioni(Path(record["path"]))
                posizione = posizione_nello_store(stato, istante)
                scrivi_frazioni(argomenti.store, posizione, frazioni, eta_minuti(record))
                manifest[chiave_slot] = {
                    **record,
                    "slot": int(stato.slot[posizione]),
                    "geometria": geometria,
                    "scritto_utc": adesso,
                }
                scrivi_manifest(percorso_manifest, manifest)
                segna_osservato(argomenti.store, posizione)
                avviso = "" if geometria == GEOMETRIA_STORICA else (
                    f"  ATTENZIONE geometria {geometria}, diversa dalla storica: mappa propria"
                )
                print(
                    f"  {_ora(istante)}  scritto {record['product_id']} "
                    f"(eta' {eta_minuti(record)} min){avviso}",
                    flush=True,
                )
            except Exception as errore:  # uno slot fallito non ferma gli altri
                manifest[chiave_slot] = {
                    "status": "failed",
                    "target_utc": chiave_slot,
                    "error": str(errore)[:300],
                    "controllato_utc": adesso,
                }
                print(f"  {_ora(istante)}  fallito: {str(errore)[:300]}", flush=True)
            finally:
                scrivi_manifest(percorso_manifest, manifest)


def esegui(argomenti: argparse.Namespace) -> int:
    adesso = datetime.now(UTC).replace(tzinfo=None)
    attesa = timedelta(minutes=argomenti.attesa_minuti)
    pubblicati_fino = adesso - attesa
    fino_a = argomenti.fino_a or ultimo_slot_pubblicato(adesso, attesa)
    if argomenti.store.resolve() == argomenti.storico.resolve():
        raise SystemExit("--store deve essere diverso dallo store storico, che non si scrive")
    storico = leggi_stato(argomenti.storico)
    if storico is None:
        raise SystemExit(f"Store storico assente: {argomenti.storico}")
    richiesti = slot_richiesti(fino_a, argomenti.giorni, argomenti.slot_finestra)
    percorso_manifest = argomenti.store.with_name(argomenti.store.stem + "_manifest.json")
    manifest = leggi_manifest(percorso_manifest)

    def mancanti() -> tuple[list[int | None], list[datetime]]:
        operativo = (
            controlla_store_operativo(argomenti.store, argomenti.storico)
            if argomenti.store.exists()
            else None
        )
        fonti = fonte_degli_istanti(richiesti, [storico, operativo])
        return fonti, [ist for ist, fonte in zip(richiesti, fonti, strict=True) if fonte is None]

    fonti, assenti = mancanti()
    fine_storico = storico.ultimo_istante
    dentro_storico = [istante for istante in assenti if istante <= fine_storico]
    recenti = [istante for istante in assenti if istante > pubblicati_fino]
    da_scaricare = [ist for ist in assenti if fine_storico < ist <= pubblicati_fino]
    print(
        f"nuvole Meteosat: {len(richiesti)} slot {_ora(richiesti[0])} -> {_ora(richiesti[-1])} "
        f"(finestre di {argomenti.slot_finestra} slot, emissioni "
        f"{_ora(fino_a - timedelta(days=argomenti.giorni))} -> {_ora(fino_a)})\n"
        f"  nello storico (asse fino al {_ora(fine_storico)}): {fonti.count(0)}\n"
        f"  nello store operativo {argomenti.store.name}: {fonti.count(1)}\n"
        f"  mancanti: {len(assenti)} ({len(da_scaricare)} da scaricare, {len(recenti)} troppo "
        f"recenti, {len(dentro_storico)} dentro l'asse storico, non scrivibili)",
        flush=True,
    )
    for istante in assenti:
        voce = manifest.get(target_key(istante.replace(tzinfo=UTC))) or {}
        ultimo = (
            f" (ultimo tentativo: {voce['status']}, {voce.get('controllato_utc', '?')})"
            if voce.get("status") in ("unavailable", "failed")
            else ""
        )
        print(f"    {_ora(istante)}{ultimo}", flush=True)
    if not argomenti.scarica:
        if da_scaricare:
            print("dry-run: nulla scaricato (--scarica per scaricare e scrivere)", flush=True)
        return 1 if da_scaricare or dentro_storico else 0
    if da_scaricare:
        scarica_e_scrivi(da_scaricare, argomenti, manifest, percorso_manifest)
        _, assenti = mancanti()
    rimasti = [istante for istante in assenti if istante <= pubblicati_fino]
    print(f"mancanti dopo l'aggiornamento (esclusi i troppo recenti): {len(rimasti)}", flush=True)
    return 1 if rimasti else 0


def leggi_argomenti(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--fino-a",
        type=istante_slot,
        help="AAAA-MM-GGTHH UTC: ultima emissione (default: ultimo slot gia' pubblicato)",
    )
    parser.add_argument("--giorni", type=int, default=0, help="emissioni precedenti, una al giorno")
    parser.add_argument("--slot-finestra", type=int, default=SLOT_FINESTRA)
    parser.add_argument("--scarica", action="store_true", help="scarica e scrive i mancanti")
    parser.add_argument("--attesa-minuti", type=int, default=75)
    parser.add_argument("--storico", type=Path, default=STORE_STORICO)
    parser.add_argument("--store", type=Path, default=STORE_OPERATIVO)
    parser.add_argument("--archivi", type=Path, default=CARTELLA_ARCHIVI)
    parser.add_argument("--riferimento", type=Path, default=ARCHIVIO_RIFERIMENTO)
    parser.add_argument("--indice", type=Path, default=INDICE_STORICO)
    parser.add_argument("--tentativi", type=int, default=3)
    parser.add_argument("--env-file", type=Path, default=PROJECT_ROOT / ".env")
    argomenti = parser.parse_args(argv)
    if argomenti.giorni < 0 or argomenti.slot_finestra < 1 or argomenti.attesa_minuti < 0:
        parser.error("--giorni e --attesa-minuti non negativi, --slot-finestra almeno 1")
    if argomenti.tentativi < 1:
        parser.error("--tentativi almeno 1")
    return argomenti


def main(argv: list[str] | None = None) -> int:
    argomenti = leggi_argomenti(argv)
    if not argomenti.scarica:
        return esegui(argomenti)
    with registra_esecuzione("aggiorna_nuvole_meteosat"):
        return esegui(argomenti)


if __name__ == "__main__":
    raise SystemExit(main())
