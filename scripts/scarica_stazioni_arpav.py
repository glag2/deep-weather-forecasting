"""Scarica i dati orari delle stazioni ARPAV Veneto (CC BY 4.0) attorno a un punto, dal 2010.

Per ogni anno il catalogo ARPAV elenca le stazioni con i loro sensori; per ogni stazione nel
raggio si scarica il CSV annuale esportato dal visualizzatore pubblico (tutti i sensori della
stazione: temperatura, precipitazione, umidita', radiazione, vento, pressione dove presenti).
Gli orari sono in ora solare (UTC+1) e `>>` indica il dato mancante, come da ARPAV. Gli anni
gia' scaricati non si riscaricano, salvo l'anno in corso con `--aggiorna`. Un'esportazione
annuale richiede ~35 s al server: `--paralleli` ne fa piu' d'una insieme, una sessione ciascuna.

Uso:
    python scripts/scarica_stazioni_arpav.py [--raggio-km 2000] [--paralleli 4] [--aggiorna]
"""

from __future__ import annotations

import argparse
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import requests

from dwf.data.stazioni import distanza_km, salva_atomico, scrivi_anagrafica
from dwf.punto import PDI_CENTRO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE = "https://www.ambienteveneto.it/datiorari/"
SENSORI_CATALOGO = ("TEMPMIN", "PREC")
PRIMO_ANNO = 2010
# Dal 14/11/2026 le stazioni ARPAV sono anche ingressi di H: tutta la rete (Veneto).
RAGGIO_KM = 2000.0
TIMEOUT_S = 600
TENTATIVI = 3
PAUSA_RITENTO_S = 15.0
INTESTAZIONE = "IDSTAZIONE;GIORNO;MESE;ANNO;ORA;"
_PER_THREAD = threading.local()


def _sessione_del_thread() -> requests.Session:
    """Il periodo esportato sta nella sessione del server: ogni thread ha la sua."""
    if not hasattr(_PER_THREAD, "sessione"):
        _PER_THREAD.sessione = requests.Session()
    return _PER_THREAD.sessione


def _scarica_e_salva(lavoro: tuple[str, int, Path]) -> bool:
    sensore, anno, percorso = lavoro
    # Il server chiude ogni tanto la connessione a meta' esportazione: si ritenta, poi si salta
    # (il file manca e il prossimo giro lo riscarica).
    for tentativo in range(TENTATIVI):
        try:
            contenuto = scarica_anno(_sessione_del_thread(), sensore, anno)
            break
        except requests.RequestException as errore:
            print(f"sensore {sensore} anno {anno}: {type(errore).__name__}", flush=True)
            time.sleep(PAUSA_RITENTO_S * (tentativo + 1))
    else:
        return False
    time.sleep(1.0)
    if contenuto is None:
        print(f"sensore {sensore} anno {anno}: vuoto, riprovato al prossimo giro", flush=True)
        return False
    salva_atomico(percorso, contenuto)
    return True


def stazioni_del_catalogo(xml: bytes, lat: float, lon: float, raggio_km: float) -> list[dict]:
    """Stazioni nel raggio con il codice di un loro sensore (serve all'esportazione)."""
    scelte = []
    for nodo in ET.fromstring(xml).iter("STAZIONE"):
        lat_s, lon_s = float(nodo.findtext("Y")), float(nodo.findtext("X"))
        km = distanza_km(lat, lon, lat_s, lon_s)
        sensore = nodo.find("SENSORE")
        if km > raggio_km or sensore is None:
            continue
        scelte.append(
            {
                "id": nodo.findtext("IDSTAZ"),
                "nome": nodo.findtext("NOME"),
                "lat": lat_s,
                "lon": lon_s,
                "quota_m": float(nodo.findtext("QUOTA")),
                "comune": nodo.findtext("COMUNE"),
                "sensore": sensore.findtext("ID"),
                "distanza_km": round(km, 1),
            }
        )
    return scelte


def scarica_anno(sessione: requests.Session, sensore: str, anno: int) -> bytes | None:
    """Il CSV esporta il periodo impostato nella sessione dal modulo della pagina; una risposta
    vuota vuol dire nessun dato nell'anno (es. Oderzo, sensore 1481, nel 2024)."""
    pagina = f"{BASE}datiSensOrari.php?cd={sensore}&an={anno}"
    fine = min(date(anno, 12, 31), date.today())
    sessione.post(
        pagina,
        data={"dinizio": f"01/01/{anno}", "dfine": fine.strftime("%d/%m/%Y")},
        timeout=TIMEOUT_S,
    ).raise_for_status()
    risposta = sessione.get(
        f"{BASE}getXmlSensore.php?cd={sensore}&an={anno}&csv", timeout=TIMEOUT_S
    )
    risposta.raise_for_status()
    if not risposta.content.strip():
        return None
    if not risposta.text.startswith(INTESTAZIONE):
        raise RuntimeError(f"sensore {sensore} anno {anno}: CSV inatteso")
    return risposta.content


def scarica_catalogo(
    sessione: requests.Session, anno: int, tipo: str, dormi=time.sleep
) -> bytes:
    """XML del catalogo stazioni; una connessione chiusa dal server si ritenta come i CSV,
    altrimenti un solo errore fermava l'intero giro prima di scrivere l'anagrafica."""
    for tentativo in range(TENTATIVI):
        try:
            catalogo = sessione.get(
                f"{BASE}getXmlStazioniOrari.php",
                params={"anno": anno, "sensore": tipo},
                timeout=TIMEOUT_S,
            )
            catalogo.raise_for_status()
            return catalogo.content
        except requests.RequestException as errore:
            if tentativo == TENTATIVI - 1:
                raise
            print(f"catalogo {tipo} anno {anno}: {type(errore).__name__}", flush=True)
            dormi(PAUSA_RITENTO_S * (tentativo + 1))
    raise AssertionError("non raggiungibile")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lat", type=float, default=PDI_CENTRO[0])
    parser.add_argument("--lon", type=float, default=PDI_CENTRO[1])
    parser.add_argument("--raggio-km", type=float, default=RAGGIO_KM)
    parser.add_argument(
        "--destinazione", type=Path, default=PROJECT_ROOT / "datasets" / "stazioni" / "arpav"
    )
    parser.add_argument("--aggiorna", action="store_true", help="Riscarica l'anno in corso")
    parser.add_argument(
        "--paralleli", type=int, default=4, help="esportazioni annuali contemporanee"
    )
    args = parser.parse_args()
    sessione = requests.Session()
    anagrafica: dict[str, dict] = {}
    # Dal piu' recente: la validazione e il tempo reale servono prima dello storico lontano.
    for anno in range(date.today().year, PRIMO_ANNO - 1, -1):
        stazioni: dict[str, dict] = {}
        for tipo in SENSORI_CATALOGO:
            catalogo = scarica_catalogo(sessione, anno, tipo)
            for stazione in stazioni_del_catalogo(
                catalogo, args.lat, args.lon, args.raggio_km
            ):
                stazioni.setdefault(stazione["id"], stazione)
        lavori = []
        for stazione in stazioni.values():
            voce = anagrafica.setdefault(stazione["id"], {**stazione, "anni": []})
            voce["anni"].append(anno)
            percorso = args.destinazione / "orari" / f"{stazione['id']}_{anno}.csv"
            corrente = anno == date.today().year
            if percorso.exists() and not (args.aggiorna and corrente):
                continue
            lavori.append((stazione["sensore"], anno, percorso))
        with ThreadPoolExecutor(max_workers=max(1, args.paralleli)) as esecutore:
            salvati = sum(esecutore.map(_scarica_e_salva, lavori))
        print(f"{anno}: {len(stazioni)} stazioni, {salvati} file scaricati", flush=True)
    for voce in anagrafica.values():
        voce.pop("sensore")
    scrivi_anagrafica(
        args.destinazione,
        fonte="ARPAV - Dipartimento Regionale per la Sicurezza del Territorio, dati orari",
        licenza="CC BY 4.0 (dichiarata nel catalogo getXmlStazioniOrari)",
        punto=(args.lat, args.lon),
        raggio_km=args.raggio_km,
        stazioni=list(anagrafica.values()),
        note="Orari in ora solare (UTC+1); '>>' = dato mancante; dati non validati per l'anno "
        "in corso.",
    )


if __name__ == "__main__":
    main()
