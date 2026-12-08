"""WindowGist con INCA e le corse IFS all'ingresso a 1 km (D41 v1): partenza, congelamento, file.

La rete parte dall'epoca 52 della versione con INCA (`configs/h_6h_5g_innesto.yaml`, fold 94,
i pesi della media esponenziale scelti da quella corsa): la convoluzione d'ingresso della parte
a 1 km (`innesto.embed`) si allarga ai canali di `dwf.data.corse_ifs` con pesi nulli e lo
stesso bias, quindi al passo 0 la rete calcola quello che calcolava l'epoca 52. Si allena solo
la parte a 1 km, cioe' i parametri sotto `innesto` (ingresso, blocchi, i due scambi con la
griglia grossa, testa a 1 km), con la media esponenziale del progetto ristretta a loro
(`media_della_parte_inca`); il resto resta fermo. Il modello si salva intero (pesi di tutta
la rete e metadati JSON, `salva_rete_corse_ifs`) e si ricostruisce con `carica_rete_corse_ifs`.

Uso:
    rete, stats, ingressi, uscite, metadati = carica_sorgente(config_versione_inca, 94)
    allarga_ingresso_inca(rete)
    allenabili = congela_tranne_inca(rete)
    media = media_della_parte_inca(rete, config_versione_inca.training.ema_decay)
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from dwf.config import Config
from dwf.data.corse_ifs import CANALI_CORSE_IFS, nomi_canali
from dwf.data.features import InputLayout, NormStats
from dwf.models.heads import OutputLayout
from dwf.models.window_gist.innesto import Innesto
from dwf.models.window_gist.rete import WindowGistNet
from dwf.optim import MediaEsponenziale
from dwf.persistence import (
    METADATA_NAME,
    WEIGHTS_NAME,
    load_metadata,
    load_model,
    metadati_in_byte,
    pesi_in_byte,
    save_model,
)
from dwf.train import build_network, load_checkpoint, verifica_piano_dei_canali

EPOCA_SORGENTE = 52
# Nome del modulo della parte a 1 km dentro WindowGistNet (`dwf.models.window_gist.rete`).
PARTE_INCA = "innesto"
CHIAVE_CORSE_IFS = "corse_ifs"


class ReteCorseIfsError(RuntimeError):
    """Rete o checkpoint diversi da quelli attesi dalla rifinitura con le corse IFS."""


def _parte_inca(rete: nn.Module) -> Innesto:
    parte = getattr(rete, PARTE_INCA, None)
    if not isinstance(rete, WindowGistNet) or not isinstance(parte, Innesto):
        raise ReteCorseIfsError("Serve una WindowGistNet con la parte INCA a 1 km")
    return parte


def allarga_ingresso_inca(rete: nn.Module, canali_aggiunti: int = CANALI_CORSE_IFS) -> None:
    """Aggiunge `canali_aggiunti` canali in coda all'ingresso a 1 km, con pesi nulli e lo stesso
    bias: l'uscita non cambia, qualunque valore finito abbiano i canali nuovi."""
    parte = _parte_inca(rete)
    vecchia = parte.embed
    if vecchia.groups != 1 or vecchia.dilation != (1, 1) or vecchia.padding_mode != "zeros":
        raise ReteCorseIfsError("L'ingresso a 1 km non e' la Conv2d semplice attesa")
    nuova = nn.Conv2d(
        vecchia.in_channels + canali_aggiunti,
        vecchia.out_channels,
        kernel_size=vecchia.kernel_size,
        stride=vecchia.stride,
        padding=vecchia.padding,
        bias=vecchia.bias is not None,
        device=vecchia.weight.device,
        dtype=vecchia.weight.dtype,
    )
    with torch.no_grad():
        nuova.weight.zero_()
        nuova.weight[:, : vecchia.in_channels].copy_(vecchia.weight)
        if vecchia.bias is not None:
            nuova.bias.copy_(vecchia.bias)
    nuova.requires_grad_(vecchia.weight.requires_grad)
    parte.embed = nuova
    parte.spec = dataclasses.replace(parte.spec, in_channels=nuova.in_channels)


def congela_tranne_inca(rete: nn.Module) -> list[str]:
    """Lascia allenabili solo i parametri sotto `innesto` e ne restituisce i nomi."""
    _parte_inca(rete)
    allenabili = []
    for nome, parametro in rete.named_parameters():
        della_parte = PARTE_INCA in nome.split(".")
        parametro.requires_grad_(della_parte)
        if della_parte:
            allenabili.append(nome)
    return allenabili


def media_della_parte_inca(rete: nn.Module, decay: float) -> MediaEsponenziale:
    """La media esponenziale del progetto (`dwf.optim.MediaEsponenziale`, aggiornata da
    `dwf.train.run_epoch` dopo ogni passo) ristretta alle voci dello stato sotto `innesto`, come
    `congela_tranne_inca`: parte dai pesi correnti; il resto della rete, fermo, non si media."""
    _parte_inca(rete)
    media = MediaEsponenziale(rete, decay)
    media.ombra = {
        nome: valore for nome, valore in media.ombra.items() if PARTE_INCA in nome.split(".")
    }
    return media


def conta_parametri(rete: nn.Module) -> tuple[int, int, int]:
    """Parametri di tutta la rete, della parte INCA e allenabili."""
    totali = sum(parametro.numel() for parametro in rete.parameters())
    della_parte = sum(
        parametro.numel()
        for nome, parametro in rete.named_parameters()
        if PARTE_INCA in nome.split(".")
    )
    allenabili = sum(
        parametro.numel() for parametro in rete.parameters() if parametro.requires_grad
    )
    return totali, della_parte, allenabili


def carica_sorgente(
    config: Config, fold: int, epoca: int = EPOCA_SORGENTE
) -> tuple[WindowGistNet, NormStats, InputLayout, OutputLayout, dict[str, Any]]:
    """La versione con INCA del fold caricata in modo stretto (`dwf.train.load_checkpoint`), con
    statistiche, layout e metadati; errore se il checkpoint non e' dell'epoca `epoca`."""
    metadati = load_metadata(config.fold_dir(fold))
    if metadati.get("epoch") != epoca:
        raise ReteCorseIfsError(
            f"{config.fold_dir(fold)} e' l'epoca {metadati.get('epoch')}, la partenza e' la {epoca}"
        )
    rete, stats, ingressi, uscite = load_checkpoint(config, fold)
    _parte_inca(rete)
    return rete, stats, ingressi, uscite, metadati


def pesi_della_rete(rete: nn.Module) -> dict[str, np.ndarray]:
    """Copia di tutti i pesi della rete in array NumPy."""
    return {
        nome: valori.detach().clone().cpu().numpy() for nome, valori in rete.state_dict().items()
    }


def _controlla_blocco(metadati: dict[str, Any], dove: str) -> dict[str, Any]:
    blocco = metadati.get(CHIAVE_CORSE_IFS)
    if not isinstance(blocco, dict) or blocco.get("canali") != nomi_canali():
        raise ReteCorseIfsError(f"{dove}: canali IFS assenti o diversi da quelli di questo codice")
    return blocco


def salva_rete_corse_ifs(cartella: Path, rete: nn.Module, metadati: dict[str, Any]) -> Path:
    """Pesi di tutta la rete e metadati, che devono descrivere i canali IFS, in `cartella`."""
    _controlla_blocco(metadati, str(cartella))
    return save_model(cartella, pesi_della_rete(rete), metadati)


def contenuti_rete_corse_ifs(rete: nn.Module, metadati: dict[str, Any]) -> dict[str, bytes]:
    """I due file di `salva_rete_corse_ifs` in byte, da salvare in una generazione insieme allo
    stato della corsa (`dwf.persistence.salva_generazione`)."""
    _controlla_blocco(metadati, "metadati da salvare")
    return {
        WEIGHTS_NAME: pesi_in_byte(pesi_della_rete(rete)),
        METADATA_NAME: metadati_in_byte(metadati),
    }


def carica_rete_corse_ifs(cartella: Path, config: Config) -> tuple[WindowGistNet, dict[str, Any]]:
    """La rete salvata in `cartella`, ricostruita dalla configurazione della versione con INCA
    (o dalla sua copia `configs/h_6h_5g_innesto_corse_ifs.yaml`) e messa in valutazione."""
    pesi, metadati = load_model(cartella)
    blocco = _controlla_blocco(metadati, str(cartella))
    ingressi = InputLayout.from_config(config)
    uscite = OutputLayout.from_targets(config.targets, config.windows.output_slots)
    if metadati.get("in_channels") != ingressi.n_channels:
        raise ReteCorseIfsError(
            f"{cartella}: {metadati.get('in_channels')} canali grossi, la configurazione ne "
            f"produce {ingressi.n_channels}"
        )
    verifica_piano_dei_canali(metadati, ingressi)
    rete = build_network(config, uscite, ingressi.n_channels, input_layout=ingressi)
    parte = _parte_inca(rete)
    if parte.spec.in_channels != blocco.get("canali_inca"):
        raise ReteCorseIfsError(
            f"{cartella}: {blocco.get('canali_inca')} canali INCA, la configurazione ne produce "
            f"{parte.spec.in_channels}"
        )
    allarga_ingresso_inca(rete, len(blocco["canali"]))
    rete.load_state_dict({nome: torch.from_numpy(valori) for nome, valori in pesi.items()})
    rete.eval()
    return rete, metadati


__all__ = [
    "CHIAVE_CORSE_IFS",
    "EPOCA_SORGENTE",
    "PARTE_INCA",
    "ReteCorseIfsError",
    "allarga_ingresso_inca",
    "carica_rete_corse_ifs",
    "carica_sorgente",
    "congela_tranne_inca",
    "conta_parametri",
    "contenuti_rete_corse_ifs",
    "media_della_parte_inca",
    "pesi_della_rete",
    "salva_rete_corse_ifs",
]
