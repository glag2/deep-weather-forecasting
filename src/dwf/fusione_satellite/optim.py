"""Ottimizzatori per il prototipo satellite: Muon con ortogonalizzazione
Newton-Schulz, AdamW sul resto.

Muon aggiorna le matrici lungo una direzione ortogonalizzata: la scala dell'aggiornamento
smette di dipendere dal condizionamento del gradiente. Sui pesi Q/K l'ortogonalizzazione
viene fatta testa per testa, perche' le teste sono blocchi indipendenti e trattarle come
un'unica matrice mescolerebbe sottospazi che non interagiscono.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch
from torch.optim import AdamW, Optimizer

PRIMARY_COEFFS = (3.4445, -4.7750, 2.0315)
REFINE_COEFFS = (2.0, -1.5, 0.5)


def newton_schulz(
    matrix: torch.Tensor, primary_steps: int = 8, refine_steps: int = 2
) -> torch.Tensor:
    """Ortogonalizzazione approssimata di una matrice 2D.

    Iterazioni aggressive per avvicinarsi in fretta, poi iterazioni conservative per
    ridurre l'errore residuo senza far esplodere i valori singolari.
    """
    x = matrix.float()
    x = x / (x.norm() + 1e-7)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    for (a, b, c), steps in ((PRIMARY_COEFFS, primary_steps), (REFINE_COEFFS, refine_steps)):
        for _ in range(steps):
            gram = x @ x.T
            x = a * x + (b * gram + c * (gram @ gram)) @ x
    if transposed:
        x = x.T
    return x.to(matrix.dtype)


class Muon(Optimizer):
    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.0,
        rms_target: float = 0.18,
        heads: int = 1,
    ) -> None:
        if lr <= 0.0:
            raise ValueError("lr deve essere positivo")
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            weight_decay=weight_decay,
            rms_target=rms_target,
            heads=heads,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            heads = group["heads"]
            for param in group["params"]:
                if param.grad is None:
                    continue
                if param.ndim != 2:
                    raise ValueError("Muon accetta solo parametri 2D; usa AdamW per gli altri")
                grad = param.grad
                state = self.state[param]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(param)
                buffer = state["momentum_buffer"]
                buffer.mul_(group["momentum"]).add_(grad)
                direction = (
                    grad.add(buffer, alpha=group["momentum"]) if group["nesterov"] else buffer
                )

                rows, cols = param.shape
                if heads > 1:
                    if rows % heads != 0:
                        raise ValueError(f"righe {rows} non divisibili per heads {heads}")
                    blocks = direction.view(heads, rows // heads, cols)
                    update = torch.stack([newton_schulz(block) for block in blocks]).view(
                        rows, cols
                    )
                    scale = group["rms_target"] * math.sqrt(max(rows // heads, cols))
                else:
                    update = newton_schulz(direction)
                    scale = group["rms_target"] * math.sqrt(max(rows, cols))

                if group["weight_decay"]:
                    param.mul_(1.0 - group["lr"] * group["weight_decay"])
                param.add_(update, alpha=-group["lr"] * scale)
        return loss


def build_optimizers(
    model: torch.nn.Module,
    lr_matrix: float = 0.02,
    lr_other: float = 3e-4,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
    use_muon: bool = True,
) -> list[Optimizer]:
    """Partiziona i parametri e restituisce gli ottimizzatori da usare insieme.

    Restano ad AdamW: norme, bias, parametri non matriciali, convoluzioni degli encoder e
    la testa di decodifica. Quest'ultima e' inizializzata a zero e beneficia di un passo
    adattivo piu' che di una direzione ortogonalizzata.
    """
    # La matrice qkv ha le righe ordinate come (q|k|v) x teste x head_dim: i blocchi
    # indipendenti sono quindi 3 * n_teste, non n_teste.
    headwise: dict[int, int] = {}
    for module in model.modules():
        if hasattr(module, "qkv") and hasattr(module, "heads"):
            headwise[id(module.qkv.weight)] = 3 * int(module.heads)

    muon_plain: list[torch.nn.Parameter] = []
    muon_heads: dict[int, list[torch.nn.Parameter]] = {}
    adam_decay: list[torch.nn.Parameter] = []
    adam_plain: list[torch.nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_matrix = param.ndim == 2
        excluded = name.startswith("head.") or "noise_mlp" in name
        if use_muon and is_matrix and not excluded:
            heads = headwise.get(id(param), 1)
            if heads > 1:
                muon_heads.setdefault(heads, []).append(param)
            else:
                muon_plain.append(param)
        elif param.ndim >= 2:
            adam_decay.append(param)
        else:
            adam_plain.append(param)

    optimizers: list[Optimizer] = []
    groups = []
    if muon_plain:
        groups.append({"params": muon_plain, "heads": 1})
    for heads, params in sorted(muon_heads.items()):
        groups.append({"params": params, "heads": heads})
    if groups:
        optimizers.append(Muon(groups, lr=lr_matrix, weight_decay=weight_decay))

    adam_groups = []
    if adam_decay:
        adam_groups.append({"params": adam_decay, "weight_decay": weight_decay})
    if adam_plain:
        adam_groups.append({"params": adam_plain, "weight_decay": 0.0})
    if adam_groups:
        optimizers.append(AdamW(adam_groups, lr=lr_other, betas=betas))
    return optimizers
