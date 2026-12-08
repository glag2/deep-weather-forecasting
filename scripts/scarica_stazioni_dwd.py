"""Scarica le stazioni del Deutscher Wetterdienst (CDC open data, CC BY 4.0) attorno a un punto.

Prodotti: giornalieri `kl` (temperature, precipitazione, altezza neve, vento) e `more_precip`
(precipitazione, altezza neve e neve fresca della rete pluviometrica), orari `air_temperature`
e `precipitation`. Per ogni stazione con dati dopo il 2002 si salvano gli zip come pubblicati,
storici (`historical`, solo quelli che finiscono dopo il 2002) e recenti (`recent`, ~500
giorni, riscaricati solo con `--aggiorna`). Entro `--raggio-completo-km` da Vigo tutti i
prodotti; oltre, fino a `--raggio-km` (di norma tutta la Germania), solo gli orari, ingressi di H.

Uso:
    python scripts/scarica_stazioni_dwd.py [--raggio-km 2000] [--raggio-completo-km 250]
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import certifi
import requests

from dwf.data.stazioni import distanza_km, salva_atomico, scrivi_anagrafica
from dwf.punto import VIGO_DI_CADORE

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE = "https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/"
PRODOTTI = ("daily/kl", "daily/more_precip", "hourly/air_temperature", "hourly/precipitation")
PRODOTTI_INGRESSI = ("hourly/air_temperature", "hourly/precipitation")
INIZIO = "20020101"
TIMEOUT_S = 300
# opendata.dwd.de non passa dal proxy di rete: il bundle Windows non ha la sua radice pubblica.
CERTIFICATI = certifi.where()
_LINK = re.compile(r'href="([^"?/][^"]*)"')
_STORICO = re.compile(r"_(\d{5})_(\d{8})_(\d{8})_hist\.zip$")
_RECENTE = re.compile(r"_(\d{5})_akt\.zip$")


def elenco(sessione: requests.Session, url: str) -> list[str]:
    risposta = sessione.get(url, timeout=TIMEOUT_S, verify=CERTIFICATI)
    risposta.raise_for_status()
    return _LINK.findall(risposta.text)


def stazioni_vicine(testo: str, lat: float, lon: float, raggio_km: float) -> list[dict]:
    """Righe di `*_Beschreibung_Stationen.txt` nel raggio, con dati dopo il 2002."""
    scelte = []
    for riga in testo.splitlines()[2:]:
        parti = riga.split()
        if len(parti) < 9 or not parti[0].isdigit():
            continue
        lat_s, lon_s = float(parti[4]), float(parti[5])
        km = distanza_km(lat, lon, lat_s, lon_s)
        if km <= raggio_km and parti[2] >= INIZIO:
            scelte.append(
                {
                    "id": parti[0].zfill(5),
                    "nome": " ".join(parti[6:-2]),
                    "lat": lat_s,
                    "lon": lon_s,
                    "quota_m": float(parti[3]),
                    "dati_dal": parti[1],
                    "dati_al": parti[2],
                    "distanza_km": round(km, 1),
                }
            )
    return sorted(scelte, key=lambda stazione: stazione["distanza_km"])


def file_da_scaricare(nomi_storici: list[str], nomi_recenti: list[str], ids: set[str]) -> list[str]:
    scelti = []
    for nome in nomi_storici:
        corrispondenza = _STORICO.search(nome)
        if corrispondenza and corrispondenza.group(1) in ids and corrispondenza.group(3) >= INIZIO:
            scelti.append("historical/" + nome)
    for nome in nomi_recenti:
        corrispondenza = _RECENTE.search(nome)
        if corrispondenza and corrispondenza.group(1) in ids:
            scelti.append("recent/" + nome)
    return scelti


def raggio_del_prodotto(prodotto: str, raggio_km: float, raggio_completo_km: float) -> float:
    """Gli orari (ingressi di H) fino a `raggio_km`, i giornalieri solo vicino a Vigo."""
    return raggio_km if prodotto in PRODOTTI_INGRESSI else min(raggio_km, raggio_completo_km)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lat", type=float, default=VIGO_DI_CADORE[0])
    parser.add_argument("--lon", type=float, default=VIGO_DI_CADORE[1])
    parser.add_argument("--raggio-km", type=float, default=2000.0)
    parser.add_argument("--raggio-completo-km", type=float, default=250.0)
    parser.add_argument(
        "--destinazione", type=Path, default=PROJECT_ROOT / "datasets" / "stazioni" / "dwd"
    )
    parser.add_argument("--aggiorna", action="store_true", help="Riscarica anche i file presenti")
    args = parser.parse_args()
    sessione = requests.Session()
    for prodotto in PRODOTTI:
        cartella = args.destinazione / prodotto.replace("/", "_")
        storici = elenco(sessione, f"{BASE}{prodotto}/historical/")
        recenti = elenco(sessione, f"{BASE}{prodotto}/recent/")
        descrizione = next(nome for nome in storici if nome.endswith("Beschreibung_Stationen.txt"))
        risposta = sessione.get(
            f"{BASE}{prodotto}/historical/{descrizione}", timeout=TIMEOUT_S, verify=CERTIFICATI
        )
        risposta.raise_for_status()
        salva_atomico(cartella / descrizione, risposta.content)
        raggio = raggio_del_prodotto(prodotto, args.raggio_km, args.raggio_completo_km)
        stazioni = stazioni_vicine(risposta.content.decode("latin-1"), args.lat, args.lon, raggio)
        scaricati = 0
        for relativo in file_da_scaricare(storici, recenti, {s["id"] for s in stazioni}):
            percorso = cartella / relativo
            if percorso.exists() and not (args.aggiorna and relativo.startswith("recent/")):
                continue
            file = sessione.get(
                f"{BASE}{prodotto}/{relativo}", timeout=TIMEOUT_S, verify=CERTIFICATI
            )
            file.raise_for_status()
            salva_atomico(percorso, file.content)
            scaricati += 1
            time.sleep(0.2)
        print(f"{prodotto}: {len(stazioni)} stazioni, {scaricati} file scaricati", flush=True)
        scrivi_anagrafica(
            cartella,
            fonte=f"Deutscher Wetterdienst, Climate Data Center, {prodotto}",
            licenza="CC BY 4.0 (https://opendata.dwd.de/climate_environment/CDC/Terms_of_use.txt)",
            punto=(args.lat, args.lon),
            raggio_km=raggio,
            stazioni=stazioni,
            note="Tempi e significato delle colonne nei file Metadaten_* dentro ogni zip.",
        )


if __name__ == "__main__":
    main()
