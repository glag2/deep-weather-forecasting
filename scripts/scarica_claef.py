"""Archivia ogni giorno la corsa delle 00 UTC di C-LAEF AlpeAdria a 1 km sul riquadro di Vigo.

C-LAEF AlpeAdria (GeoSphere Austria, Data Hub `nwp-v2-1h-1km`, CC BY 4.0) e' l'unico modello a 1 km
aperto che copre il riquadro con pioggia e neve separate, ma il Data Hub tiene solo le ultime 6
corse (una ogni 3 ore): senza un archivio non diventera' mai dato d'addestramento (DECISIONS D42).
Per ogni corsa si salvano sul riquadro 45,75-47,47 N 10,9-14,0 E (191 x 230 celle da 0,0135 x
0,009 gradi) gli istantanei alle scadenze 0, 6, ..., 60 h (temperatura e umidita' relativa a 2 m,
vento a 10 m, nuvolosita', limite della neve) e le somme di 6 ore (t-6 h, t] di pioggia, neve e
precipitazione totale, in int16 con la scala di `SCALE`: un file `<AAAAMMGGHH>.npz` per corsa.

Uso:
    python scripts/scarica_claef.py                     # corsa delle 00 UTC di oggi
    python scripts/scarica_claef.py --corsa 2026120400
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import h5py
import numpy as np
import requests

RADICE = Path(__file__).resolve().parents[1]
CARTELLA = RADICE / "datasets" / "claef_vigo"
URL = "https://dataset.api.hub.geosphere.at/v1/grid/forecast/nwp-v2-1h-1km"
# Sud, ovest, nord, est: contiene tutto il riquadro INCA attorno a Vigo.
RIQUADRO = "45.75,10.9,47.47,14.0"
ORE = 60
PASSO = 6
ISTANTANEI = ("2t", "2r", "10u", "10v", "tcc", "snowlmt")
# Quantita' cadute nell'ora che finisce alla scadenza: si sommano a 6 ore.
CUMULATI = ("rain", "sf", "tp")
SCALE = {
    "2t": 0.01,
    "2r": 0.1,
    "10u": 0.01,
    "10v": 0.01,
    "tcc": 0.1,
    "snowlmt": 1.0,
    "rain": 0.01,
    "sf": 0.01,
    "tp": 0.01,
}
MANCANTE = -32768


class CorsaSpostata(RuntimeError):
    """Il Data Hub ha pubblicato una corsa nuova fra i metadati e lo scaricamento."""


def corse_disponibili(sessione: requests.Session) -> list[datetime]:
    """Emissioni tenute dal Data Hub, dalla piu' recente: l'indice e' il `forecast_offset`."""
    risposta = sessione.get(f"{URL}/metadata", timeout=60)
    risposta.raise_for_status()
    corse = risposta.json()["available_forecast_reftimes"]
    return sorted((datetime.fromisoformat(corsa) for corsa in corse), reverse=True)


def scarica(
    sessione: requests.Session, parametro: str, corsa: datetime, scarto: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Valori orari (scadenza, lat, lon) in unita' fisiche, scadenze in ore, lat e lon."""
    parametri = {
        "parameters": parametro,
        "bbox": RIQUADRO,
        "start": corsa.strftime("%Y-%m-%dT%H:%M"),
        "end": (corsa + timedelta(hours=ORE)).strftime("%Y-%m-%dT%H:%M"),
        "forecast_offset": scarto,
        "output_format": "netcdf",
    }
    risposta = sessione.get(URL, params=parametri, timeout=300)
    risposta.raise_for_status()
    with h5py.File(io.BytesIO(risposta.content), "r") as file:
        dati = file[parametro]
        grezzi = dati[:]
        scala = float(np.ravel(dati.attrs.get("scale_factor", 1.0))[0])
        spostamento = float(np.ravel(dati.attrs.get("add_offset", 0.0))[0])
        valori = grezzi.astype(np.float64) * scala + spostamento
        if "_FillValue" in dati.attrs:
            valori[grezzi == np.ravel(dati.attrs["_FillValue"])[0]] = np.nan
        scadenze = file["leadtime"][:]
        unita = file["time"].attrs["units"]
        unita = unita.decode() if isinstance(unita, bytes) else str(unita)
        origine = datetime.strptime(unita.split("since ")[1][:19], "%Y-%m-%d %H:%M:%S")
        emissione = origine.replace(tzinfo=UTC) + timedelta(
            hours=float(file["time"][0]) - float(scadenze[0])
        )
        lat = file["lat"][:]
        lon = file["lon"][:]
    if emissione != corsa:
        raise CorsaSpostata(f"{parametro}: chiesta la corsa {corsa:%Y%m%d%H}, arrivata {emissione}")
    if valori.shape != (scadenze.size, lat.size, lon.size):
        raise ValueError(f"{parametro}: forma {valori.shape} inattesa")
    return valori, scadenze, lat, lon


def a_sei_ore(parametro: str, valori: np.ndarray, scadenze: np.ndarray) -> np.ndarray:
    """Istantanei alle scadenze 0, 6, ..., 60 h o somme di 6 ore (t-6 h, t] per t = 6, ..., 60."""
    posizione = {round(float(ora)): indice for indice, ora in enumerate(scadenze)}
    vuoto = np.full(valori.shape[1:], np.nan)
    if parametro not in CUMULATI:
        return np.stack(
            [
                valori[posizione[ora]] if ora in posizione else vuoto
                for ora in range(0, ORE + 1, PASSO)
            ]
        )
    somme = []
    for fine in range(PASSO, ORE + 1, PASSO):
        ore = [posizione.get(ora) for ora in range(fine - PASSO + 1, fine + 1)]
        somme.append(vuoto if None in ore else valori[ore].sum(axis=0))
    return np.stack(somme)


def quantizza(parametro: str, valori: np.ndarray) -> np.ndarray:
    interi = np.round(valori / SCALE[parametro])
    interi = np.where(np.isfinite(interi), np.clip(interi, -32767, 32767), MANCANTE)
    return interi.astype(np.int16)


def salva(destinazione: Path, campi: dict[str, np.ndarray], lat, lon, corsa: datetime) -> None:
    """Scrive in un file temporaneo e lo rinomina, cosi' un file a meta' non resta mai."""
    temporaneo = destinazione.with_suffix(".parziale")
    descrizione = {
        "corsa_utc": corsa.isoformat(),
        "fonte": "GeoSphere Austria, C-LAEF AlpeAdria 1 km (nwp-v2-1h-1km), CC BY 4.0",
        "riquadro_sud_ovest_nord_est": RIQUADRO,
        "scala": SCALE,
        "mancante": MANCANTE,
        "istantanei": list(ISTANTANEI),
        "cumulati_6h": list(CUMULATI),
        "scaricato_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    with temporaneo.open("wb") as file:
        np.savez_compressed(
            file,
            lat=lat,
            lon=lon,
            scadenze_istantanei=np.arange(0, ORE + 1, PASSO),
            fine_cumulati=np.arange(PASSO, ORE + 1, PASSO),
            descrizione=np.array(json.dumps(descrizione)),
            **campi,
        )
    for tentativo in range(5):
        try:
            temporaneo.replace(destinazione)
            return
        except PermissionError:
            if tentativo == 4:
                raise
            time.sleep(2.0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corsa", help="emissione AAAAMMGGHH (predefinita: oggi alle 00 UTC)")
    parser.add_argument("--cartella", type=Path, default=CARTELLA)
    parser.add_argument("--min-free-gb", type=float, default=3.0)
    argomenti = parser.parse_args()
    if argomenti.corsa:
        corsa = datetime.strptime(argomenti.corsa, "%Y%m%d%H").replace(tzinfo=UTC)
    else:
        corsa = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    argomenti.cartella.mkdir(parents=True, exist_ok=True)
    destinazione = argomenti.cartella / f"{corsa:%Y%m%d%H}.npz"
    if destinazione.exists():
        print(f"{destinazione.name}: gia' archiviata")
        return 0
    libero = shutil.disk_usage(argomenti.cartella).free / 1e9
    if libero < argomenti.min_free_gb:
        print(f"solo {libero:.1f} GB liberi (minimo {argomenti.min_free_gb:g}): non scarico")
        return 1
    sessione = requests.Session()
    for _ in range(3):
        corse = corse_disponibili(sessione)
        if corsa not in corse:
            if corsa > corse[0]:
                print(f"corsa {corsa:%Y%m%d%H} non ancora pubblicata (ultima {corse[0]:%Y%m%d%H})")
                return 0
            print(
                f"corsa {corsa:%Y%m%d%H} non piu' sul Data Hub (piu' vecchia {corse[-1]:%Y%m%d%H})"
            )
            return 1
        try:
            campi = {}
            for parametro in ISTANTANEI + CUMULATI:
                valori, scadenze, lat, lon = scarica(sessione, parametro, corsa, corse.index(corsa))
                campi[parametro] = quantizza(parametro, a_sei_ore(parametro, valori, scadenze))
            break
        except CorsaSpostata as errore:
            print(f"{errore}: riprovo con i metadati nuovi")
    else:
        print("le corse si sono spostate tre volte di fila: riprovo alla prossima ora")
        return 1
    salva(destinazione, campi, lat, lon, corsa)
    riga = int(np.abs(lat - 46.53).argmin())
    colonna = int(np.abs(lon - 12.47).argmin())
    temperatura = campi["2t"][4, riga, colonna] * SCALE["2t"]
    pioggia = campi["rain"][:, riga, colonna].sum() * SCALE["rain"]
    neve = campi["sf"][:, riga, colonna].sum() * SCALE["sf"]
    print(
        f"{destinazione.name}: {len(campi)} campi, {destinazione.stat().st_size / 1e6:.1f} MB; "
        f"Vigo +24 h {temperatura:.1f} C, 0-60 h pioggia {pioggia:.1f} mm, neve {neve:.1f} kg/m2"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
