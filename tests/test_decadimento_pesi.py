"""Il weight decay non deve toccare i bias ne' i pesi delle normalizzazioni.

Il difetto che questi test impediscono di ripetere: `build_optimizer` passava
`network.parameters()` in blocco ad AdamW, quindi il decadimento colpiva anche le norme e i
bias. A `weight_decay` 1e-5 non si vedeva; ai valori usati per i transformer di visione,
intorno a 0,05, comprime la scala delle attivazioni invece di limitare la complessita'.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from dwf.optim import build_optimizer, gruppi_di_decadimento


class ReteConNorme(nn.Module):
    """Una rete minima che contiene tutti i casi: matrice, bias, norma, convoluzione."""

    def __init__(self) -> None:
        super().__init__()
        self.lineare = nn.Linear(4, 4)  # peso a 2 dimensioni + bias a 1
        self.norma = nn.GroupNorm(1, 4)  # peso e bias a 1 dimensione
        self.conv = nn.Conv2d(4, 4, 3, bias=False)  # peso a 4 dimensioni

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover - non usato
        return self.conv(self.norma(self.lineare(x)))


class TestRipartizione:
    def test_le_matrici_decadono_e_le_scale_no(self) -> None:
        rete = ReteConNorme()
        gruppi = gruppi_di_decadimento(rete.parameters(), 0.05)

        assert len(gruppi) == 2
        decaduti, non_decaduti = gruppi
        assert decaduti["weight_decay"] == 0.05
        assert non_decaduti["weight_decay"] == 0.0
        assert all(p.ndim >= 2 for p in decaduti["params"])
        assert all(p.ndim < 2 for p in non_decaduti["params"])

    def test_nessun_parametro_viene_perso(self) -> None:
        rete = ReteConNorme()
        attesi = sum(p.numel() for p in rete.parameters())
        gruppi = gruppi_di_decadimento(rete.parameters(), 0.05)
        ripartiti = sum(p.numel() for g in gruppi for p in g["params"])
        assert ripartiti == attesi

    def test_i_parametri_congelati_restano_fuori(self) -> None:
        rete = ReteConNorme()
        rete.conv.weight.requires_grad_(False)
        gruppi = gruppi_di_decadimento(rete.parameters(), 0.05)
        presenti = {id(p) for g in gruppi for p in g["params"]}
        assert id(rete.conv.weight) not in presenti

    def test_un_gruppo_vuoto_non_viene_emesso(self) -> None:
        solo_matrice = nn.Conv2d(2, 2, 3, bias=False)
        gruppi = gruppi_di_decadimento(solo_matrice.parameters(), 0.05)
        assert len(gruppi) == 1
        assert gruppi[0]["weight_decay"] == 0.05

        solo_norma = nn.GroupNorm(1, 2)
        gruppi = gruppi_di_decadimento(solo_norma.parameters(), 0.05)
        assert len(gruppi) == 1
        assert gruppi[0]["weight_decay"] == 0.0


class TestEffettoSulPasso:
    """La verifica che conta: dopo un passo, una norma non deve essere stata ridotta."""

    @pytest.mark.parametrize("kind", ["adamw", "cmuon"])
    def test_la_norma_non_viene_decaduta(self, kind: str) -> None:
        rete = ReteConNorme()
        with torch.no_grad():
            rete.norma.weight.fill_(1.0)
        # Un gradiente nullo isola l'effetto del solo decadimento: qualunque variazione del
        # peso dopo il passo puo' venire soltanto da quello.
        for parametro in rete.parameters():
            parametro.grad = torch.zeros_like(parametro)

        ottimizzatore = build_optimizer(rete, kind=kind, lr=0.1, weight_decay=0.5)
        ottimizzatore.step()

        assert torch.allclose(rete.norma.weight, torch.ones(4)), (
            "il peso della normalizzazione e' stato decaduto"
        )

    def test_la_matrice_viene_decaduta(self) -> None:
        rete = ReteConNorme()
        with torch.no_grad():
            rete.conv.weight.fill_(1.0)
        for parametro in rete.parameters():
            parametro.grad = torch.zeros_like(parametro)

        ottimizzatore = build_optimizer(rete, kind="adamw", lr=0.1, weight_decay=0.5)
        ottimizzatore.step()

        # AdamW disaccoppiato: peso <- peso * (1 - lr * wd) = 1 * (1 - 0.05) = 0.95
        assert rete.conv.weight.flatten()[0].item() == pytest.approx(0.95)
