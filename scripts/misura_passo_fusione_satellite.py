"""Misura il costo di un passo di addestramento del prototipo satellite sulla griglia reale.

Serve a rispondere a una domanda sola: il caricamento dei dati e' il collo di bottiglia?
Finche' non si conosce il costo del passo di ottimizzazione, ottimizzare la lettura e'
lavoro alla cieca.

Si misurano separatamente avanti, indietro e aggiornamento, perche' dicono cose diverse:
l'avanti si puo' ridurre con l'architettura, l'indietro segue l'avanti, e l'aggiornamento
dipende dal numero di parametri e dall'ottimizzatore.

Uso:
    python scripts/misura_passo_fusione_satellite.py
    python scripts/misura_passo_fusione_satellite.py --taglie piccola media --ripetizioni 3
"""

from __future__ import annotations

import argparse
import time

import torch

from dwf.fusione_satellite.config import SatelliteFusionConfig
from dwf.fusione_satellite.losses import SatelliteFusionLoss
from dwf.fusione_satellite.model import SatelliteFusionModel
from dwf.fusione_satellite.optim import build_optimizers

TAGLIE = {
    "minima": dict(dim=96, depths=(2, 2, 2), heads=(3, 6, 12)),
    "piccola": dict(dim=128, depths=(3, 3, 3), heads=(4, 8, 16)),
    "media": dict(dim=192, depths=(4, 4, 4), heads=(3, 6, 12)),
    "grande": dict(dim=256, depths=(6, 6, 6), heads=(4, 8, 16)),
}


def costruisci(nome: str, slot_ingresso: int, slot_uscita: int) -> SatelliteFusionConfig:
    return SatelliteFusionConfig(
        grid_height=261,
        grid_width=401,
        input_slots=slot_ingresso,
        output_slots=slot_uscita,
        static_channels=4,
        satellite_slots=8,
        satellite_classes=4,
        patch_size=4,
        window=8,
        **TAGLIE[nome],
    )


def ingressi(config: SatelliteFusionConfig, lotto: int) -> dict[str, torch.Tensor]:
    altezza, larghezza = config.grid_height, config.grid_width
    frazioni = torch.rand(
        lotto, config.satellite_slots, config.satellite_classes, altezza, larghezza
    )
    return {
        "state": torch.randn(lotto, config.input_slots, config.n_variables, altezza, larghezza),
        "static": torch.randn(lotto, config.static_channels, altezza, larghezza),
        "satellite": frazioni / frazioni.sum(dim=2, keepdim=True),
        "satellite_available": torch.ones(lotto, config.satellite_slots),
        "satellite_age": torch.zeros(lotto, config.satellite_slots),
    }


def misura(
    nome: str,
    slot_ingresso: int,
    slot_uscita: int,
    lotto: int,
    ripetizioni: int,
    usa_muon: bool = True,
) -> None:
    config = costruisci(nome, slot_ingresso, slot_uscita)
    model = SatelliteFusionModel(config)
    torch.nn.init.normal_(model.head.weight, std=0.02)
    perdita = SatelliteFusionLoss(config)
    ottimizzatori = build_optimizers(model, use_muon=usa_muon)

    parametri = sum(p.numel() for p in model.parameters())
    token_alto = (
        -(-config.grid_height // config.patch_size),
        -(-config.grid_width // config.patch_size),
    )
    token_basso = (
        -(-token_alto[0] // 2 ** (config.n_levels - 1)),
        -(-token_alto[1] // 2 ** (config.n_levels - 1)),
    )
    print(
        f"\n[{nome}] dim {config.dim}, livelli {config.n_levels}, "
        f"parametri {parametri / 1e6:.2f} M, ottimizzatore "
            f"{'Muon+AdamW' if usa_muon else 'solo ''AdamW'}"
    )
    print(
        f"  token: {token_alto[0]}x{token_alto[1]} in cima, {token_basso[0]}x{token_basso[1]} al "
            f"fondo"
    )

    dati = ingressi(config, lotto)
    bersaglio = torch.randn(
        lotto, config.output_slots, config.n_variables, config.grid_height, config.grid_width
    )

    tempi = {"avanti": [], "indietro": [], "aggiornamento": []}
    for _ in range(ripetizioni):
        for ottimizzatore in ottimizzatori:
            ottimizzatore.zero_grad(set_to_none=True)

        avvio = time.perf_counter()
        previsione = model(**dati)
        valore = perdita(previsione, bersaglio)["total"]
        tempi["avanti"].append(time.perf_counter() - avvio)

        avvio = time.perf_counter()
        valore.backward()
        tempi["indietro"].append(time.perf_counter() - avvio)

        avvio = time.perf_counter()
        for ottimizzatore in ottimizzatori:
            ottimizzatore.step()
        tempi["aggiornamento"].append(time.perf_counter() - avvio)

    totale = 0.0
    for fase, valori in tempi.items():
        migliore = min(valori)
        totale += migliore
        print(f"  {fase:<14} {migliore * 1000:>8.0f} ms")
    print(
        f"  {'passo ''completo':<14} {totale * 1000:>8.0f} ms  ({totale / lotto * 1000:.0f} ms per "
            f"campione)"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--taglie", nargs="*", default=["minima", "piccola", "media"])
    parser.add_argument("--slot-ingresso", type=int, default=21)
    parser.add_argument("--slot-uscita", type=int, default=9)
    parser.add_argument("--lotto", type=int, default=1)
    parser.add_argument("--ripetizioni", type=int, default=2)
    parser.add_argument("--thread", type=int, default=0)
    parser.add_argument("--senza-muon", action="store_true")
    parser.add_argument("--confronta-ottimizzatori", action="store_true")
    argomenti = parser.parse_args()

    if argomenti.thread:
        torch.set_num_threads(argomenti.thread)
    print(f"Thread di torch: {torch.get_num_threads()}")
    print(
        f"Griglia 261x401, {argomenti.slot_ingresso} slot di ingresso, {argomenti.slot_uscita} di "
            f"uscita"
    )

    for nome in argomenti.taglie:
        if argomenti.confronta_ottimizzatori:
            for usa_muon in (True, False):
                misura(
                    nome,
                    argomenti.slot_ingresso,
                    argomenti.slot_uscita,
                    argomenti.lotto,
                    argomenti.ripetizioni,
                    usa_muon,
                )
        else:
            misura(
                nome,
                argomenti.slot_ingresso,
                argomenti.slot_uscita,
                argomenti.lotto,
                argomenti.ripetizioni,
                not argomenti.senza_muon,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
