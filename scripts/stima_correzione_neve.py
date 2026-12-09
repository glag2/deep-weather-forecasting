"""Stima la correzione ERA5 -> neve osservata sui campi neve, per fascia di quota (todo A10).

Legge le coppie campo-giorno di `scripts/confronta_neve_meteotrentino.py`, tiene solo i periodi di
adattamento (fuori da R e dalla validazione del fold 94), unisce le fasce di quota del campo con
meno giorni nevosi indipendenti del minimo e stima per fascia rapporto, quantili e soglie ERA5
equivalenti (`dwf.neve_osservata`). Scrive il JSON con stime, conteggi, periodi, confini e
SHA-256 delle coppie e stampa il riepilogo. La correzione si giudica poi sulla validazione con
`scripts/verifica_neve_campi.py`.

Uso:
    python scripts/stima_correzione_neve.py
    python scripts/stima_correzione_neve.py --confini-fasce 1000 1500 2000 --uscita ztemp/c.json
"""

from __future__ import annotations

import argparse
import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd

from dwf.neve_osservata import (
    CONFINI_FASCE_M,
    GIORNI_NEVOSI_MINIMI,
    PERIODI_ADATTAMENTO,
    CorrezioneNeve,
    coppie_di_adattamento,
    mappa_quantili,
    riepilogo_fasce,
    salva_correzione,
    stima_correzione,
)
from dwf.registro import registra_esecuzione

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CARTELLA = PROJECT_ROOT / "datasets" / "stazioni" / "meteotrentino"
# Valori ERA5 mostrati con la loro immagine nella mappatura dei quantili.
ERA5_MOSTRATI_MM = (1.0, 5.0, 10.0, 20.0)


def stampa_riepilogo(correzione: CorrezioneNeve, richieste: pd.DataFrame) -> None:
    confini = "/".join(f"{confine:g}" for confine in correzione.confini_richiesti_m) or "nessuno"
    print(f"\nfasce richieste (quota del campo, confini {confini} m), giorni indipendenti con "
          "evento osservato:")
    print(richieste.to_string(index=False))
    print(f"fasce usate: {', '.join(fascia.nome for fascia in correzione.fasce)} (unite quelle "
          f"con meno di {correzione.giorni_nevosi_minimi} giorni nevosi indipendenti)")

    mostrati = "/".join(f"{valore:g}" for valore in ERA5_MOSTRATI_MM)
    print("\ncorrezione per fascia; giorni bagnati = osservato o ERA5 >= 1 mm")
    print(f"{'fascia':<10} {'campi':>5} {'coppie':>7} {'g_nevosi':>8} {'bagnate':>7} "
          f"{'oss_mm':>7} {'era5_mm':>7} {'rapporto':>8}  quantili: ERA5 {mostrati} mm -> oss")
    for fascia in correzione.fasce:
        immagini = "/".join(
            f"{valore:.1f}" for valore in mappa_quantili(np.array(ERA5_MOSTRATI_MM), fascia)
        )
        print(f"{fascia.nome:<10} {len(fascia.campi):>5} {fascia.coppie:>7} "
              f"{fascia.giorni_nevosi:>8} {fascia.coppie_bagnate:>7} "
              f"{fascia.media_osservata_mm:>7.2f} {fascia.media_era5_mm:>7.2f} "
              f"{fascia.rapporto:>8.3f}  {immagini}")

    print("\nsoglie equivalenti T: ERA5 >= T con la stessa frequenza di osservato >= X")
    print(f"{'fascia':<10} {'X_mm':>5} {'freq_oss':>9} {'eventi_oss':>10} {'eventi_era5':>11} "
          f"{'bias_era5':>9} {'giorni_ev':>9} {'T_era5_mm':>9}  nota")
    for fascia in correzione.fasce:
        for voce in fascia.soglie:
            bias = voce.eventi_era5 / voce.eventi_osservati if voce.eventi_osservati else np.nan
            nota = "descrittiva" if voce.giorni_evento < correzione.giorni_nevosi_minimi else ""
            print(f"{fascia.nome:<10} {voce.soglia_mm:>5g} "
                  f"{voce.eventi_osservati / fascia.coppie:>9.5f} {voce.eventi_osservati:>10} "
                  f"{voce.eventi_era5:>11} {bias:>9.2f} {voce.giorni_evento:>9} "
                  f"{voce.soglia_era5_mm:>9.2f}  {nota}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--coppie", type=Path, default=CARTELLA / "neve_era5_coppie.csv")
    parser.add_argument("--uscita", type=Path, default=CARTELLA / "correzione_neve.json")
    parser.add_argument(
        "--confini-fasce", type=float, nargs="*", default=list(CONFINI_FASCE_M), metavar="M",
        help="confini interni delle fasce di quota del campo, in m",
    )
    parser.add_argument(
        "--giorni-minimi", type=int, default=GIORNI_NEVOSI_MINIMI,
        help="giorni nevosi indipendenti minimi per fascia; le fasce scarse si uniscono",
    )
    args = parser.parse_args()
    if args.giorni_minimi < 1:
        parser.error("--giorni-minimi deve essere almeno 1")

    # L'impronta e la tabella vengono dagli stessi byte.
    contenuto = args.coppie.read_bytes()
    impronta = hashlib.sha256(contenuto).hexdigest()
    coppie = pd.read_csv(io.BytesIO(contenuto), dtype={"campo": str})
    adattamento = coppie_di_adattamento(coppie, PERIODI_ADATTAMENTO)
    periodi = ", ".join(f"{inizio}..{fine}" for inizio, fine in PERIODI_ADATTAMENTO)
    print(f"{len(coppie)} coppie in {args.coppie} (sha256 {impronta}); {len(adattamento)} nei "
          f"periodi di adattamento {periodi}: {adattamento['campo'].nunique()} campi, date "
          f"{adattamento['data'].min().date()} - {adattamento['data'].max().date()}, quote "
          f"{adattamento['quota_campo'].min():.0f}-{adattamento['quota_campo'].max():.0f} m")

    richieste = riepilogo_fasce(adattamento, args.confini_fasce)
    correzione = stima_correzione(
        coppie,
        confini_m=args.confini_fasce,
        giorni_minimi=args.giorni_minimi,
        sha256_coppie=impronta,
    )
    salva_correzione(correzione, args.uscita)
    stampa_riepilogo(correzione, richieste)
    print(f"\ncorrezione salvata in {args.uscita}")


if __name__ == "__main__":
    with registra_esecuzione("stima_correzione_neve"):
        main()
