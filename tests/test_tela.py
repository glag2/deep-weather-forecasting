"""`scripts/presentazione/tela.py`: GIF riletta uguale, scale divise ai limiti."""

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE / "scripts" / "presentazione"))

from tela import CORALLO, Scala, ScrittoreGif, costruisci_tavolozza, rgb  # noqa: E402

FONDO, VUOTO = "#F8F7F4", "#FFFFFF"
MISURA = (120, 80)


def _fotogrammi() -> list[Image.Image]:
    """Fondo quasi bianco, vicino al primo colore della scala, e un riquadro che si sposta."""
    fotogrammi = []
    for passo in range(4):
        pixel = np.full((MISURA[1], MISURA[0], 3), rgb(FONDO), dtype=np.uint8)
        campo = np.arange(30 * 40).reshape(30, 40) / 1200 * len(CORALLO.colori)
        scala = CORALLO(*range(1, len(CORALLO.colori)))
        pixel[10 + 5 * passo : 40 + 5 * passo, 20 + 9 * passo : 60 + 9 * passo] = scala.dipingi(
            campo
        )
        fotogrammi.append(Image.fromarray(pixel))
    return fotogrammi


def test_gif_riletta_uguale(tmp_path: Path) -> None:
    fotogrammi = _fotogrammi()
    tavolozza = costruisci_tavolozza([FONDO, *CORALLO.colori], fotogrammi)
    percorso = tmp_path / "prova.gif"
    with ScrittoreGif(percorso, MISURA, tavolozza) as gif:
        for posto, fotogramma in enumerate(fotogrammi):
            gif.aggiungi(fotogramma, 400 + 10 * posto)
        # Un fotogramma ripetuto allunga il precedente.
        gif.aggiungi(fotogrammi[-1], 1000)
    durate = [400, 410, 420, 1430]
    assert (gif.fotogrammi, gif.millisecondi) == (len(durate), sum(durate))
    with Image.open(percorso) as letta:
        assert (letta.size, letta.n_frames, letta.info["loop"]) == (MISURA, len(durate), 0)
        for posto, (fotogramma, durata) in enumerate(zip(fotogrammi, durate, strict=True)):
            letta.seek(posto)
            assert letta.info["duration"] == durata
            assert np.array_equal(np.asarray(letta.convert("RGB")), np.asarray(fotogramma))


def test_scala_ai_limiti_e_senza_dato() -> None:
    scala = Scala((0.0, 1.0), ("#112233", "#445566", "#778899"))
    dipinto = scala.dipingi(np.array([-0.5, 0.0, 0.5, 1.0, np.nan]), VUOTO)
    attesi = ["#112233", "#445566", "#445566", "#778899", VUOTO]
    assert dipinto.tolist() == [list(rgb(colore)) for colore in attesi]
    with pytest.raises(ValueError, match="colori"):
        Scala((0.0, 1.0), ("#112233", "#445566"))
