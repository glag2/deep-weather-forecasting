"""Test di `scripts/presentazione/grafici_decisioni.py`: variazione appaiata, controllo sulle
cifre dei rapporti e coerenza dei JSON delle figure delle diapositive 7 e 13."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE / "scripts" / "presentazione"))

import grafici_decisioni  # noqa: E402

from dwf.valutazione_quota import intervallo_variazione_relativa  # noqa: E402


def test_variazione_appaiata_usa_l_intervallo_condiviso() -> None:
    generatore = np.random.default_rng(0)
    riferimento = np.stack([generatore.uniform(1.0, 2.0, 40), np.full(40, 10.0)], axis=-1)
    candidata = riferimento.copy()
    candidata[:, 0] *= generatore.uniform(1.0, 1.1, 40)
    blocchi = np.repeat(np.arange(8), 5)
    stima, basso, alto = grafici_decisioni.variazione_appaiata(candidata, riferimento, blocchi)
    atteso_basso, atteso_alto = intervallo_variazione_relativa(candidata, riferimento, blocchi)
    assert stima == pytest.approx(100.0 * (candidata[:, 0].sum() / riferimento[:, 0].sum() - 1.0))
    assert (basso, alto) == pytest.approx((100.0 * atteso_basso, 100.0 * atteso_alto))
    assert basso < stima < alto


def test_controlla_si_ferma_se_la_cifra_del_rapporto_non_torna() -> None:
    grafici_decisioni.controlla("prova", np.array([-14.762, -8.042]), [-14.8, -8.0], 1)
    with pytest.raises(SystemExit, match="prova"):
        grafici_decisioni.controlla("prova", np.array([-14.762]), [-14.7], 1)


def test_json_delle_figure_coerenti() -> None:
    decisioni = json.loads(grafici_decisioni.DECISIONI.read_text(encoding="utf-8"))
    errore = json.loads(grafici_decisioni.ERRORE_PER_GIORNO.read_text(encoding="utf-8"))
    voci = [
        (voce["variazione_pct"], voce["intervallo_pct"], voce["esclude_zero"])
        for voce in decisioni["decisioni"]
    ]
    for voce in (errore, *errore["controlli"].values()):
        voci += zip(
            voce["variazione_pct"], voce["intervallo_pct"], voce["esclude_zero"], strict=True
        )
    for valore, (basso, alto), esclude in voci:
        assert basso <= valore <= alto
        if basso != 0 and alto != 0:
            assert esclude == (basso > 0 or alto < 0)
