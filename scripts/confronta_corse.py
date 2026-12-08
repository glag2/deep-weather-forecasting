"""Confronta due corse sulla validazione e dice se la novita' va tenuta.

Legge `history.json` di ciascuna corsa, prende l'epoca con la validazione migliore e
confronta le metriche fisiche. La decisione usa solo la validazione: il test resta intatto
fino al modello finale. La soglia di default e' il rumore fra semi misurato in passato
sull'errore della temperatura (`agent/DECISIONS.md`, D5).

Uso:
    python scripts/confronta_corse.py h_lungo h_2_mixer_temporale
    python scripts/confronta_corse.py h_2_mixer_temporale h_3_rumore_ingresso --soglia 0.06
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dwf.registro import registra_esecuzione

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Metriche fisiche della validazione, tutte "piu' basso e' meglio".
METRICHE = (
    ("t2m_mae_celsius", "MAE t2m (C)"),
    ("tcc_mae_percentage_points", "MAE nuvole (pp)"),
    ("wind_speed_mae_m_s", "MAE vento (m/s)"),
    ("u10_mae_m_s", "MAE u10 (m/s)"),
    ("v10_mae_m_s", "MAE v10 (m/s)"),
)


def migliore_epoca(cartella: str, fold: int) -> dict:
    percorso = PROJECT_ROOT / "models" / cartella / f"fold_{fold}" / "history.json"
    parziale = not percorso.exists()
    if parziale:
        percorso = percorso.parent / "latest" / "training_state.json"
    if not percorso.exists():
        raise SystemExit(f"Cronologia assente: {percorso}")
    dati = json.loads(percorso.read_text(encoding="utf-8"))
    cronologia = dati["history"] if parziale else dati
    if not cronologia:
        raise SystemExit(f"Cronologia vuota: {percorso}")
    if parziale and (
        dati["epoch"] != cronologia[-1]["epoch"]
        or dati["best_epoch"] != min(cronologia, key=lambda epoca: epoca["val_loss"])["epoch"]
    ):
        raise SystemExit(f"Snapshot e cronologia incoerenti: {percorso}")
    migliore = min(cronologia, key=lambda epoca: epoca["val_loss"])
    return {**migliore, "epoche_totali": len(cronologia), "parziale": parziale}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("riferimento", help="models_subdir della corsa migliore finora")
    parser.add_argument("candidata", help="models_subdir della corsa con la novita'")
    parser.add_argument("--fold", type=int, default=94)
    parser.add_argument("--soglia", type=float, default=0.06,
                        help="Guadagno minimo sul MAE di t2m, in gradi, per tenere la novita'.")
    args = parser.parse_args()

    riferimento = migliore_epoca(args.riferimento, args.fold)
    candidata = migliore_epoca(args.candidata, args.fold)

    if riferimento["parziale"] or candidata["parziale"]:
        print("Confronto provvisorio: almeno una corsa e' stata interrotta prima del termine.")

    print(f"{'':22}{args.riferimento:>24}{args.candidata:>24}{'differenza':>12}")
    for nome, valore_rif, valore_cand in (
        ("epoca migliore", riferimento["epoch"], candidata["epoch"]),
        ("epoche svolte", riferimento["epoche_totali"], candidata["epoche_totali"]),
    ):
        print(f"{nome:22}{valore_rif:>24}{valore_cand:>24}")
    print(f"{'val_loss':22}{riferimento['val_loss']:>24.4f}{candidata['val_loss']:>24.4f}"
          f"{candidata['val_loss'] - riferimento['val_loss']:>+12.4f}")
    for chiave, etichetta in METRICHE:
        a = riferimento["val_components"].get(chiave)
        b = candidata["val_components"].get(chiave)
        if a is None or b is None:
            continue
        print(f"{etichetta:22}{a:>24.3f}{b:>24.3f}{b - a:>+12.3f}")

    guadagno = (riferimento["val_components"]["t2m_mae_celsius"]
                - candidata["val_components"]["t2m_mae_celsius"])
    print()
    if candidata["epoche_totali"] < riferimento["epoche_totali"]:
        print("ATTENZIONE: la candidata ha meno epoche, il confronto non e' ancora alla pari.")
    if guadagno >= args.soglia:
        print(f"TENERE: MAE t2m migliore di {guadagno:.3f} C, oltre la soglia di {args.soglia} C.")
    elif guadagno <= -args.soglia:
        print(f"SCARTARE: MAE t2m peggiore di {-guadagno:.3f} C.")
    else:
        print(f"INCERTO: differenza di {guadagno:+.3f} C, dentro la soglia di {args.soglia} C. "
              "Valutare anche perdita, altre variabili e costo; un secondo seme solo se decisivo.")


if __name__ == "__main__":
    with registra_esecuzione("confronta_corse"):
        main()
