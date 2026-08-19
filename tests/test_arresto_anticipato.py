"""L'arresto anticipato deve fermarsi quando serve e non un'epoca prima.

Il difetto che questi test prevengono e' silenzioso in entrambe le direzioni: se la
pazienza vale un'epoca in piu' del dichiarato nessuna corsa fallisce, si spreca solo tempo;
se vale una in meno, la corsa si ferma su un peggioramento che era rumore e si perde il
checkpoint migliore. Il caso concreto e' la corsa del 18-19 agosto, il cui andamento e'
riprodotto qui sotto dai numeri reali.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from dwf.config import Config
from dwf.train import deve_fermarsi

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"

# Validazione misurata nella corsa a 357 canali, epoche da 0 a 19.
VALIDAZIONE_REALE = [
    3.1230, -0.4039, -1.0208, -1.7300, -2.2273, -2.5556, -2.7842, -2.9591,
    -3.0804, -3.1917, -3.2256, -3.2448, -3.2250, -3.1767, -3.1080, -3.0492,
    -2.9824, -2.9198, -2.8600, -2.8068,
]


def epoca_di_arresto(validazione: list[float], pazienza: int) -> tuple[int, int]:
    """Simula il ciclo di addestramento e restituisce (ultima epoca eseguita, migliore)."""
    migliore = float("inf")
    epoca_migliore = -1
    for epoca, perdita in enumerate(validazione):
        if perdita < migliore:
            migliore = perdita
            epoca_migliore = epoca
        if deve_fermarsi(epoca, epoca_migliore, pazienza):
            return epoca, epoca_migliore
    return len(validazione) - 1, epoca_migliore


class TestLaRegola:
    def test_senza_pazienza_non_si_ferma_mai(self) -> None:
        assert deve_fermarsi(epoca=100, epoca_migliore=0, pazienza=0) is False

    def test_una_pazienza_negativa_equivale_a_spenta(self) -> None:
        """La configurazione non la ammette, ma la funzione e' chiamabile da altrove."""
        assert deve_fermarsi(epoca=100, epoca_migliore=0, pazienza=-1) is False

    @pytest.mark.parametrize(
        ("distanza", "atteso"),
        [(0, False), (1, False), (2, False), (3, False), (4, True), (5, True)],
    )
    def test_la_pazienza_vale_esattamente_il_numero_dichiarato(
        self, distanza: int, atteso: bool
    ) -> None:
        assert deve_fermarsi(epoca=11 + distanza, epoca_migliore=11, pazienza=4) is atteso

    def test_non_si_ferma_nell_epoca_che_ha_appena_migliorato(self) -> None:
        assert deve_fermarsi(epoca=7, epoca_migliore=7, pazienza=1) is False


class TestSullaCorsaReale:
    """La corsa vera ha il minimo all'epoca 11 e poi peggiora in modo sistematico."""

    def test_il_checkpoint_scelto_non_cambia(self) -> None:
        """Il punto dell'arresto anticipato: risparmiare tempo senza cambiare il risultato."""
        for pazienza in (1, 2, 3, 4, 5):
            _, migliore = epoca_di_arresto(VALIDAZIONE_REALE, pazienza)
            assert migliore == 11

    def test_con_pazienza_quattro_si_sarebbe_fermata_all_epoca_quindici(self) -> None:
        ultima, _ = epoca_di_arresto(VALIDAZIONE_REALE, 4)
        assert ultima == 15
        # Quattro epoche risparmiate su venti, a circa 1300 s ciascuna.
        assert len(VALIDAZIONE_REALE) - 1 - ultima == 4

    def test_senza_arresto_arriva_in_fondo(self) -> None:
        ultima, migliore = epoca_di_arresto(VALIDAZIONE_REALE, 0)
        assert ultima == 19
        assert migliore == 11

    def test_una_pazienza_di_uno_non_avrebbe_perso_il_minimo(self) -> None:
        """Serve perche' la validazione, salendo, non ha risalite locali: se le avesse,
        una pazienza di uno sarebbe rischiosa."""
        ultima, migliore = epoca_di_arresto(VALIDAZIONE_REALE, 1)
        assert (ultima, migliore) == (12, 11)


class TestConfigurazione:
    def test_il_valore_predefinito_e_attivo(self) -> None:
        config = Config.load(CONFIG_PATH, project_root=Path("."))
        assert config.training.early_stopping_patience == 4

    def test_un_valore_negativo_e_rifiutato(self) -> None:
        from pydantic import ValidationError

        from dwf.config import TrainingConfig

        with pytest.raises(ValidationError):
            TrainingConfig(early_stopping_patience=-1)
