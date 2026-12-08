"""Confronto VIIRS SNPP - NOAA-20: canale di un giorno come dallo store e metriche appaiate."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import confronta_neve_viirs as confronto


def test_il_canale_del_giorno_passa_per_i_centesimi_dello_store() -> None:
    terra = np.array([[1.0, 1.0, 0.05, 1.0]], dtype=np.float32)
    neve = np.array([[0.404, 0.1, 0.5, np.nan]], dtype=np.float32)
    sereno = np.array([[0.8, 0.3, 1.0, 0.9]], dtype=np.float32)
    canale = confronto.canale_del_giorno(neve, sereno, terra)
    # 0,404 diventa 40 centesimi: neve della terra serena 0,40 / 0,80.
    assert canale[0, 0] == pytest.approx(0.5)
    # Troppo poco sereno, troppo poca terra, nessun pixel di terra: non viste.
    assert np.isnan(canale[0, 1:]).all()


def test_metriche_sulle_celle_viste_in_entrambi() -> None:
    riferimento = np.array([[0.0, 0.5, np.nan], [1.0, 0.2, 0.3]], dtype=np.float32)
    prodotto = np.array([[0.1, 0.2, 0.4], [np.nan, 0.2, 0.6]], dtype=np.float32)
    risultato = confronto.confronta(riferimento, prodotto, np.ones((2, 3), dtype=bool))
    # Viste in entrambi: +0,1, -0,3, 0 e +0,3.
    assert risultato["celle"] == 4
    assert risultato["mae"] == pytest.approx(0.175, abs=1e-6)
    assert risultato["scarto"] == pytest.approx(0.025, abs=1e-6)
    assert risultato["quota_oltre_soglia"] == pytest.approx(0.5)
    assert (risultato["viste_riferimento"], risultato["viste_prodotto"]) == (5, 5)
    nessuna = confronto.confronta(riferimento, prodotto, np.zeros((2, 3), dtype=bool))
    assert nessuna["celle"] == 0 and nessuna["mae"] is None


def test_i_nomi_dei_granuli_restano_nella_cache(tmp_path: Path) -> None:
    url = "https://data.nsidc.earthdatacloud.nasa.gov/x/VJ110C1.A2026305.002.2026306090156.h5"
    percorso = confronto.percorso_in_cache(tmp_path, "VJ110C1", url)
    assert percorso == (tmp_path / "VJ110C1" / url.rsplit("/", 1)[-1]).resolve()
    for nome in ("..\\..\\fuori.h5", "..h5", "granulo.exe"):
        with pytest.raises(ValueError, match="non ammesso"):
            confronto.percorso_in_cache(tmp_path, "VJ110C1", f"https://host/{nome}")
