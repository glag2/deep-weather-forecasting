import sys

import pytest
import torch

from dwf.ripiego_xpu import RipiegoConversioni, disattiva_foreach_xpu


class OperazioneRifiutata:
    """Come `aten.add.Tensor`, ma le prime `rifiuti` chiamate falliscono come il driver."""

    overloadpacket = "aten.add"
    _schema = torch.ops.aten.add.Tensor._schema

    def __init__(self, rifiuti: int, messaggio: str = "UR_RESULT_ERROR_INVALID_ARGUMENT") -> None:
        self.rifiuti = rifiuti
        self.messaggio = messaggio
        self.chiamate = 0

    def __call__(self, *args, **kwargs):
        self.chiamate += 1
        if self.chiamate <= self.rifiuti:
            raise RuntimeError(f"level_zero backend failed with error: 45 ({self.messaggio})")
        return torch.ops.aten.add.Tensor(*args, **kwargs)

    def __str__(self) -> str:
        return "aten.add.Tensor"


def test_operazione_rifiutata_si_rifa_e_la_firma_si_ricorda():
    modo = RipiegoConversioni()
    operazione = OperazioneRifiutata(rifiuti=1)
    primo = torch.tensor([1.0, 2.0])
    secondo = torch.tensor([3.0, 4.0])

    risultato = modo.__torch_dispatch__(operazione, (), (primo, secondo))
    assert torch.equal(risultato, torch.tensor([4.0, 6.0]))
    assert operazione.chiamate == 2

    # Stessa firma: niente secondo tentativo sul device, direttamente il ripiego.
    modo.__torch_dispatch__(operazione, (), (primo, secondo))
    assert operazione.chiamate == 3
    assert modo.ripieghi["aten.add.Tensor"] == 2


def test_errore_non_del_driver_non_si_nasconde():
    modo = RipiegoConversioni()
    operazione = OperazioneRifiutata(rifiuti=1, messaggio="forme incompatibili")
    with pytest.raises(RuntimeError, match="forme incompatibili"):
        modo.__torch_dispatch__(operazione, (), (torch.ones(2), torch.ones(2)))
    assert not modo.ripieghi


def test_errore_unknown_non_si_nasconde_nel_ripiego():
    modo = RipiegoConversioni()
    operazione = OperazioneRifiutata(rifiuti=1, messaggio="UR_RESULT_ERROR_UNKNOWN")
    with pytest.raises(RuntimeError, match="UR_RESULT_ERROR_UNKNOWN"):
        modo.__torch_dispatch__(operazione, (), (torch.ones(2), torch.ones(2)))
    assert not modo.ripieghi
    assert not modo.firme_fallite


def test_foreach_modificano_gli_originali_e_restano_sul_loro_device():
    primo, secondo = torch.tensor([1.0, 2.0]), torch.tensor([3.0])
    modo = RipiegoConversioni()
    with modo:
        torch._foreach_mul_([primo, secondo], 2.0)
        norme = torch._foreach_norm([primo, secondo])
    assert torch.equal(primo, torch.tensor([2.0, 4.0]))
    assert torch.equal(secondo, torch.tensor([6.0]))
    assert torch.allclose(torch.stack(norme), torch.tensor([20.0**0.5, 6.0]))
    assert all(norma.device.type == "cpu" for norma in norme)
    assert modo.ripieghi["aten._foreach_mul_.Scalar"] == 1


def test_disattiva_foreach_solo_per_la_xpu(monkeypatch):
    import torch.nn.utils.clip_grad as modulo_clip
    import torch.optim.optimizer as modulo_ottimizzatore
    import torch.utils._foreach_utils as utilita_foreach

    # La patch e' globale: monkeypatch rimette gli originali a fine test.
    for modulo, nome in (
        (utilita_foreach, "_device_has_foreach_support"),
        (modulo_clip, "_device_has_foreach_support"),
        (modulo_clip, "_has_foreach_support"),
        (modulo_ottimizzatore, "_default_to_fused_or_foreach"),
    ):
        monkeypatch.setattr(modulo, nome, getattr(modulo, nome))
    for nome in ("adam", "adamw", "sgd"):
        modulo = sys.modules.get(f"torch.optim.{nome}")
        if modulo is not None and hasattr(modulo, "_default_to_fused_or_foreach"):
            monkeypatch.setattr(
                modulo, "_default_to_fused_or_foreach", modulo._default_to_fused_or_foreach
            )
    parametro = torch.nn.Parameter(torch.ones(2))
    cpu_prima = utilita_foreach._device_has_foreach_support(torch.device("cpu"))
    scelta_cpu_prima = modulo_ottimizzatore._default_to_fused_or_foreach([parametro], False)

    disattiva_foreach_xpu()

    assert utilita_foreach._device_has_foreach_support(torch.device("xpu")) is False
    assert modulo_clip._device_has_foreach_support(torch.device("xpu")) is False
    assert modulo_clip._has_foreach_support([], torch.device("xpu")) is False
    assert utilita_foreach._device_has_foreach_support(torch.device("cpu")) == cpu_prima
    assert modulo_ottimizzatore._default_to_fused_or_foreach([parametro], False) == scelta_cpu_prima


@pytest.mark.skipif(
    not (hasattr(torch, "xpu") and torch.xpu.is_available()), reason="serve una XPU"
)
def test_passo_su_xpu_uguale_alla_cpu():
    torch.manual_seed(0)
    rete_cpu = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.GELU(), torch.nn.Linear(16, 4))
    rete_xpu = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.GELU(), torch.nn.Linear(16, 4))
    rete_xpu.load_state_dict(rete_cpu.state_dict())
    rete_xpu.to("xpu")
    ingresso = torch.randn(5, 8)
    disattiva_foreach_xpu()
    for rete, dispositivo, modo in (
        (rete_cpu, "cpu", None),
        (rete_xpu, "xpu", RipiegoConversioni()),
    ):
        ottimizzatore = torch.optim.AdamW(rete.parameters(), lr=1e-2)
        if modo is not None:
            modo.__enter__()
        perdita = rete(ingresso.to(dispositivo)).pow(2).mean()
        perdita.backward()
        torch.nn.utils.clip_grad_norm_(rete.parameters(), 1.0)
        ottimizzatore.step()
        if modo is not None:
            modo.__exit__(None, None, None)
    for peso_cpu, peso_xpu in zip(rete_cpu.parameters(), rete_xpu.parameters(), strict=True):
        assert torch.allclose(peso_cpu, peso_xpu.cpu(), atol=1e-5)
