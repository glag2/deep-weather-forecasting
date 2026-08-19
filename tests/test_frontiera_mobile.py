"""`--extend-end` porta il periodo alla frontiera ERA5 senza rovinare la configurazione.

Il problema risolto: `time.end` e' una data fissa, quindi riaprendo il progetto dopo mesi
il refresh non cercava i giorni pubblicati nel frattempo e il modello restava senza le
ultime settimane di storico, cioe' senza gli ingressi necessari per prevedere.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from dwf.data.freshness import (
    Availability,
    FreshnessError,
    extend_end_date,
    sostituisci_data_finale,
)

ADESSO = datetime(2026, 8, 19, tzinfo=UTC)


def dichiarata(giorno: date) -> Availability:
    return Availability(giorno, "catalogue", ADESSO)


def stimata(giorno: date) -> Availability:
    return Availability(giorno, "estimated", ADESSO)


class TestSostituzioneTestuale:
    def test_i_commenti_e_il_resto_del_file_restano_intatti(self) -> None:
        testo = (
            "time:\n"
            "  # Estremi inclusivi: il commento spiega una misura e non va perso.\n"
            '  start: "2022-01-01"\n'
            '  end: "2026-08-11"\n'
            "  slot_hours: [6, 12, 18]\n"
        )
        atteso = testo.replace('end: "2026-08-11"', 'end: "2026-08-13"')
        assert sostituisci_data_finale(testo, date(2026, 8, 13)) == atteso

    def test_conserva_la_forma_senza_apici_e_il_commento_in_coda(self) -> None:
        testo = "  end: 2026-08-11  # frontiera del catalogo\n"
        risultato = sostituisci_data_finale(testo, date(2026, 8, 13))
        assert risultato == "  end: 2026-08-13  # frontiera del catalogo\n"

    def test_una_data_dentro_un_commento_non_viene_confusa(self) -> None:
        testo = (
            "time:\n"
            "  # esempio: end: 2020-01-01 andrebbe ignorato\n"
            '  end: "2026-08-11"\n'
        )
        risultato = sostituisci_data_finale(testo, date(2026, 8, 13))
        assert "2020-01-01" in risultato
        assert 'end: "2026-08-13"' in risultato

    def test_due_righe_candidate_fermano_tutto(self) -> None:
        testo = '  end: "2026-08-11"\n  end: "2026-08-12"\n'
        with pytest.raises(FreshnessError, match="trovate 2"):
            sostituisci_data_finale(testo, date(2026, 8, 13))


class TestAvanzamento:
    def scrivi(self, tmp_path, fine: str = "2026-08-11"):
        percorso = tmp_path / "c.yaml"
        percorso.write_text(
            f'time:\n  start: "2022-01-01"\n  end: "{fine}"\n', encoding="utf-8"
        )
        return percorso

    def test_la_frontiera_piu_avanti_viene_scritta(self, tmp_path) -> None:
        percorso = self.scrivi(tmp_path)
        scritta = extend_end_date(
            percorso, dichiarata(date(2026, 8, 13)), inizio=date(2022, 1, 1)
        )
        assert scritta == date(2026, 8, 13)
        assert 'end: "2026-08-13"' in percorso.read_text(encoding="utf-8")

    def test_una_frontiera_uguale_non_tocca_il_file(self, tmp_path) -> None:
        percorso = self.scrivi(tmp_path)
        prima = percorso.read_text(encoding="utf-8")
        assert extend_end_date(
            percorso, dichiarata(date(2026, 8, 11)), inizio=date(2022, 1, 1)
        ) is None
        assert percorso.read_text(encoding="utf-8") == prima

    def test_una_frontiera_arretrata_non_accorcia_il_periodo(self, tmp_path) -> None:
        """Se il catalogo tornasse indietro, accorciare il periodo cancellerebbe dei fold."""
        percorso = self.scrivi(tmp_path)
        prima = percorso.read_text(encoding="utf-8")
        assert extend_end_date(
            percorso, dichiarata(date(2026, 7, 1)), inizio=date(2022, 1, 1)
        ) is None
        assert percorso.read_text(encoding="utf-8") == prima

    def test_su_una_stima_non_si_riscrive_nulla(self, tmp_path) -> None:
        """Una stima prudente sbagliata di tre giorni non deve entrare nella configurazione."""
        percorso = self.scrivi(tmp_path)
        prima = percorso.read_text(encoding="utf-8")
        with pytest.raises(FreshnessError, match="stimata"):
            extend_end_date(percorso, stimata(date(2026, 8, 20)), inizio=date(2022, 1, 1))
        assert percorso.read_text(encoding="utf-8") == prima

    def test_una_frontiera_prima_dell_inizio_viene_rifiutata(self, tmp_path) -> None:
        percorso = self.scrivi(tmp_path)
        with pytest.raises(FreshnessError, match="non e' successiva all'inizio"):
            extend_end_date(percorso, dichiarata(date(2021, 1, 1)), inizio=date(2022, 1, 1))
