"""H6: la cache della geometria non cambia uscite ne' gradienti dei blocchi WindowGist."""

from __future__ import annotations

import pytest
import torch

from dwf.models.window_gist.attenzione import HybridAttentionBlock


def _imposta_cache(blocco: HybridAttentionBlock, attiva: bool) -> None:
    for ramo in (blocco.local_branch, blocco.global_branch):
        ramo.cache_geometry = attiva
        ramo._geometry_cache.clear()


def _passo(blocco: HybridAttentionBlock, ingresso: torch.Tensor) -> tuple[torch.Tensor, list]:
    blocco.zero_grad(set_to_none=True)
    dato = ingresso.clone().requires_grad_(True)
    uscita = blocco(dato)
    uscita.square().sum().backward()
    gradienti = [dato.grad] + [p.grad.clone() for p in blocco.parameters()]
    return uscita.detach(), gradienti


@pytest.mark.parametrize("shift", [0, 4])
@pytest.mark.parametrize("sink", [False, True])
def test_cache_geometria_identica_al_ricalcolo(shift: int, sink: bool) -> None:
    torch.manual_seed(0)
    blocco = HybridAttentionBlock(
        32, 4, shift=shift, window=8, compression=4, attention_sink=sink
    )
    # 19x27 non e' multiplo di 8 ne' di 4: copre padding, bordi parziali e maschere.
    ingresso = torch.randn(2, 19, 27, 32)

    _imposta_cache(blocco, False)
    riferimento, gradienti_riferimento = _passo(blocco, ingresso)

    _imposta_cache(blocco, True)
    for _ in range(2):
        uscita, gradienti = _passo(blocco, ingresso)
        assert torch.equal(uscita, riferimento)
        for ottenuto, atteso in zip(gradienti, gradienti_riferimento, strict=True):
            assert torch.equal(ottenuto, atteso)
    assert blocco.local_branch._geometry_cache
    assert blocco.global_branch._geometry_cache


def test_cache_separata_per_forma_e_assente_dallo_state_dict() -> None:
    blocco = HybridAttentionBlock(32, 4, shift=4)
    blocco(torch.randn(1, 19, 27, 32))
    blocco(torch.randn(1, 16, 16, 32))
    assert len(blocco.local_branch._geometry_cache) == 2
    assert not any("geometry" in nome for nome in blocco.state_dict())


def test_inference_mode_non_popola_la_cache() -> None:
    blocco = HybridAttentionBlock(32, 4, shift=4)
    with torch.inference_mode():
        blocco(torch.randn(1, 19, 27, 32))
    assert not blocco.local_branch._geometry_cache
    uscita = blocco(torch.randn(1, 19, 27, 32, requires_grad=True))
    uscita.sum().backward()
