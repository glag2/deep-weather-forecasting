"""Le sezioni tecniche del report devono stare nella pagina e non divergere dal codice.

Il controllo che conta davvero e' l'ultimo: la sezione sull'ingresso dichiara la
composizione dei 357 canali, e quella composizione e' calcolata dal piano dei canali
della configurazione estesa. Se qualcuno aggiunge una variabile o un ritardo, il testo
diventa falso in silenzio, perche' un documento generato non ha nessuno che lo rilegge.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from dwf.config import Config
from dwf.data.features import (
    GROUP_LATITUDE,
    GROUP_STATE,
    GROUP_STATIC,
    GROUP_TENDENCY,
    GROUP_TIME,
    GROUP_TOPOGRAPHY,
    GROUP_WIND,
    InputLayout,
)
from dwf.documentation import INGRESSO, SEZIONI_TECNICHE
from dwf.report import DOC_LINE_WIDTH, wrap_section

CONFIG_ESTESO = Path(__file__).resolve().parents[1] / "configs" / "esteso.yaml"


@pytest.fixture(scope="module")
def layout_esteso() -> InputLayout:
    return InputLayout.from_config(Config.load(CONFIG_ESTESO))


class TestLarghezzaDellaPagina:
    def test_nessuna_riga_esce_dal_foglio(self) -> None:
        """Vale anche per i blocchi a larghezza fissa, che non vengono mandati a capo."""
        troppo_lunghe = [
            (sezione.title, riga)
            for sezione in SEZIONI_TECNICHE
            for riga in wrap_section(sezione)
            if len(riga) > DOC_LINE_WIDTH
        ]

        assert not troppo_lunghe

    def test_nessun_titolo_contiene_un_numero_di_capitolo(self) -> None:
        """La numerazione e' derivata dall'ordine: un numero scritto a mano si sfalsa."""
        numerati = [
            sezione.title
            for sezione in SEZIONI_TECNICHE
            if re.match(r"^\s*\d+[.)]?\s", sezione.title)
        ]

        assert not numerati


class TestCoerenzaConIlPianoDeiCanali:
    """I conteggi citati nel testo devono venire dal codice, non dalla memoria di chi scrive."""

    def test_il_totale_dichiarato_e_quello_calcolato(self, layout_esteso: InputLayout) -> None:
        righe = wrap_section(INGRESSO)

        assert f"totale            {layout_esteso.n_channels}" in righe

    @pytest.mark.parametrize(
        ("etichetta", "gruppo"),
        [
            ("stato", GROUP_STATE),
            ("tendenza", GROUP_TENDENCY),
            ("vento", GROUP_WIND),
            ("invarianti", GROUP_STATIC),
            ("topografia", GROUP_TOPOGRAPHY),
            ("latitudine", GROUP_LATITUDE),
            ("tempo", GROUP_TIME),
        ],
    )
    def test_ogni_gruppo_dichiara_il_conteggio_vero(
        self, layout_esteso: InputLayout, etichetta: str, gruppo: str
    ) -> None:
        atteso = len(layout_esteso.indices_of_group(gruppo))
        righe = [riga for riga in wrap_section(INGRESSO) if riga.startswith(etichetta)]

        assert len(righe) == 1, f"riga della tabella non trovata o duplicata: {etichetta}"
        numero = re.search(r"\s(\d+)\s", righe[0])
        assert numero is not None
        assert int(numero.group(1)) == atteso

    def test_la_finestra_dichiarata_e_quella_configurata(
        self, layout_esteso: InputLayout
    ) -> None:
        config = Config.load(CONFIG_ESTESO)
        testo = " ".join(INGRESSO.body)

        assert f"{layout_esteso.input_slots} slot osservati" in testo
        assert f"{config.windows.output_slots} da prevedere" in testo
