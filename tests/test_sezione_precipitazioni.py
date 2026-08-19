"""La pagina su pioggia e neve nasce dai numeri misurati, e dichiara anche gli esiti negativi.

Il rischio che questi test coprono non e' un errore di calcolo ma un errore di racconto: una
sezione che confronta il modello con l'avversario piu' comodo, o che scrive "meglio" dove il
modello e' peggio, produce un documento che rassicura invece di informare. Sulla neve, nei
dati reali, il modello **perde** su accuratezza, precisione, recupero e F1, e la pagina deve
dirlo.
"""

from __future__ import annotations

import polars as pl
import pytest

from dwf.documentation import categorical_lines, precipitation_section
from dwf.report import DOC_LINE_WIDTH, wrap_section

COLONNE = ("model", "split", "fold", "variable", "lead_slot", "month", "metric", "value")


def tabella(righe: list[tuple[str, str, float]]) -> pl.DataFrame:
    """Costruisce una tabella minima nella forma attesa: (modello, metrica, valore)."""
    return pl.DataFrame(
        [
            {
                "model": modello,
                "split": "test",
                "fold": 0,
                "variable": "tp",
                "lead_slot": -1,
                "month": -1,
                "metric": metrica,
                "value": valore,
            }
            for modello, metrica, valore in righe
        ]
    )


class TestVersoDelConfronto:
    """Per Brier e calibrazione il migliore e' il minimo: sbagliare verso falsa l'esito."""

    def test_su_brier_il_valore_piu_basso_vince(self) -> None:
        t = tabella([("dwf", "brier", 0.10), ("persistence", "brier", 0.30)])
        testo = " ".join(categorical_lines(t, variable="tp"))
        assert "Brier" in testo
        assert "PEGGIO" not in testo

    def test_su_brier_un_modello_peggiore_viene_dichiarato_peggiore(self) -> None:
        t = tabella([("dwf", "brier", 0.40), ("persistence", "brier", 0.30)])
        assert "PEGGIO" in " ".join(categorical_lines(t, variable="tp"))

    def test_su_f1_il_valore_piu_alto_vince(self) -> None:
        t = tabella([("dwf", "f1", 0.70), ("persistence", "f1", 0.50)])
        assert "PEGGIO" not in " ".join(categorical_lines(t, variable="tp"))

    def test_su_f1_un_modello_peggiore_viene_dichiarato_peggiore(self) -> None:
        t = tabella([("dwf", "f1", 0.40), ("persistence", "f1", 0.50)])
        assert "PEGGIO" in " ".join(categorical_lines(t, variable="tp"))


class TestAvversarioPiuForte:
    """Con due persistenze si confronta la migliore, non la piu' comoda."""

    def test_su_f1_si_confronta_la_persistenza_piu_alta(self) -> None:
        t = tabella([
            ("dwf", "f1", 0.60),
            ("persistence", "f1", 0.50),
            ("persistence_diurnal", "f1", 0.70),
        ])
        righe = [r for r in categorical_lines(t, variable="tp") if "F1" in r]
        assert "PEGGIO" in righe[0], "confrontato con l'avversario debole invece del migliore"
        assert "0.700" in righe[0]

    def test_su_brier_si_confronta_la_persistenza_piu_bassa(self) -> None:
        t = tabella([
            ("dwf", "brier", 0.20),
            ("persistence", "brier", 0.30),
            ("persistence_diurnal", "brier", 0.10),
        ])
        righe = [r for r in categorical_lines(t, variable="tp") if "Brier" in r]
        assert "PEGGIO" in righe[0]


class TestFrequenzaDellEvento:
    """Senza la frequenza di base l'accuratezza non e' interpretabile."""

    def test_la_frequenza_e_la_regola_banale_sono_dichiarate(self) -> None:
        t = tabella([
            ("dwf", "accuracy", 0.912),
            ("persistence", "accuracy", 0.925),
            ("dwf", "base_rate", 0.0908),
            ("persistence", "base_rate", 0.0908),
        ])
        testo = " ".join(categorical_lines(t, variable="tp"))
        assert "9.1%" in testo
        assert "90.9%" in testo, "manca l'accuratezza della regola 'sempre no'"


class TestRobustezza:
    def test_senza_metriche_lo_dichiara_invece_di_inventare(self) -> None:
        sezione = precipitation_section(None)
        assert "eseguire scripts/evaluate_model.py" in " ".join(sezione.body)

    def test_una_tabella_senza_persistenza_non_inventa_un_confronto(self) -> None:
        t = tabella([("dwf", "f1", 0.6)])
        assert "confronto impossibile" in categorical_lines(t, variable="tp")[0]

    def test_una_variabile_assente_viene_dichiarata(self) -> None:
        t = tabella([("dwf", "f1", 0.6), ("persistence", "f1", 0.5)])
        assert "nessuna metrica categorica" in categorical_lines(t, variable="sf")[0]

    def test_colonne_mancanti_fermano_tutto(self) -> None:
        with pytest.raises(ValueError, match="incompleta"):
            categorical_lines(pl.DataFrame({"model": ["dwf"]}), variable="tp")


class TestImpaginazione:
    def test_la_sezione_sta_nella_larghezza_della_pagina(self) -> None:
        """Una riga troppo larga viene tagliata nel PDF, e i numeri si perdono."""
        righe = [
            (modello, metrica, valore)
            for modello in ("dwf", "persistence")
            for metrica, valore in (
                ("accuracy", 0.76), ("precision", 0.62), ("recall", 0.78),
                ("f1", 0.69), ("brier", 0.15), ("calibration_error", 0.009),
                ("base_rate", 0.345), ("decision_threshold", 0.39),
            )
        ]
        t = tabella(righe)
        # La stessa tabella anche per la neve, cosi' la sezione e' completa.
        t = pl.concat([t, t.with_columns(pl.lit("sf").alias("variable"))])
        larghezze = [len(r) for r in wrap_section(precipitation_section(t))]
        assert max(larghezze) <= DOC_LINE_WIDTH


class TestSuiDatiReali:
    """Verifica di aderenza: sui dati della corsa migliore l'esito della neve e' negativo."""

    def test_sulla_neve_la_sezione_dichiara_gli_esiti_negativi(self, tmp_path) -> None:
        from pathlib import Path

        percorso = Path("models/notte_357/fold_00/metrics.parquet")
        if not percorso.exists():
            pytest.skip("checkpoint di riferimento non presente in questa copia")
        sezione = precipitation_section(pl.read_parquet(percorso))
        testo = "\n".join(wrap_section(sezione))
        assert "PEGGIO" in testo, "sulla neve il modello perde: la pagina deve dirlo"
        # E la mancanza della misura sulla quantita' va dichiarata, non lasciata intendere.
        assert "millimetri" in testo
