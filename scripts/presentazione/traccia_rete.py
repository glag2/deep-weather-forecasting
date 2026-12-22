"""Forward e backward reali di WindowGist su una finestra di validazione, per la GIF dell'architettura.

Carica la finale congelata (fold 94, epoca 45), legge con il codice dell'addestramento una
finestra della validazione (ingressi ERA5, come nella scelta dell'epoca), esegue il forward con
ganci sui moduli e il backward della loss composita come in `train.run_epoch`, senza passo
dell'ottimizzatore, e salva in un npz: canali d'ingresso, token (tre componenti principali),
pesi d'attenzione ricalcolati per il token di PDI, uscite, gradienti delle attivazioni e norme
dei gradienti dei parametri, piu' l'ortogonalizzazione di CMuon su un gradiente vero. Non
modifica pesi ne' file del modello.

Con la versione con INCA (`--config configs/h_6h_5g_innesto.yaml`, pesi della migliore) la rete
riceve anche l'ingresso a 1 km, la perdita somma il termine delle uscite a 1 km prima del backward
e il npz, scritto a parte (`traccia_rete_inca.npz` se manca `--uscita`), aggiunge le chiavi
`inca_*`: mappe d'ingresso, token INCA, aggiornamento riportato ai token della griglia da 28 km,
previsione a 1 km contro INCA, termini della perdita e gradienti; i parametri per componente
INCA restano in `parametri_*`.

Uso:
    python scripts/presentazione/traccia_rete.py --ultimo-ingresso 2026-02-18T06
    python scripts/presentazione/traccia_rete.py --config configs/h_6h_5g_innesto.yaml --uscita datasets/presentazione/traccia_rete_inca.npz
"""

# Testi ed etichette delle figure restano interi su una riga.
# ruff: noqa: E501
from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import xarray as xr
from torch.nn import functional as F

from dwf.config import Config
from dwf.data.dataset import (
    KEY_FEATURES,
    KEY_STAZIONI,
    WeatherWindowDataset,
    build_reader,
    chiama_rete,
    sample_starts,
    split_baselines,
)
from dwf.data.inca import KEY_INCA, QUOTA_RIFERIMENTO_M, chiave_inca, denormalizza_inca
from dwf.models.losses import CompositeLoss, LossBreakdown, PerditaInnesto
from dwf.models.window_gist.innesto import UsciteInnesto, blocco_innesto, uscita_grossa
from dwf.models.window_gist.layers import apply_rope, pad_to_window, window_partition
from dwf.optim import ortogonalizza
from dwf.train import frequenze_soglie, load_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parents[2]
USCITA_PREDEFINITA = PROJECT_ROOT / "datasets" / "presentazione" / "traccia_rete.npz"
USCITA_INCA = PROJECT_ROOT / "datasets" / "presentazione" / "traccia_rete_inca.npz"
PDI = (46.5, 12.5)
# Canali d'ingresso mostrati: (gruppo, variabile, ritardo); ritardo 0 = ultimo istante.
CANALI_MOSTRATI = [
    ("state", "t2m", 0),
    ("state", "msl", 0),
    ("state", "tcc", 0),
    ("state", "sd", 0),
    ("state", "z500", 0),
    ("state", "q850", 0),
    ("state", "u850", 0),
    ("state", "tcwv", 0),
    ("state", "t2m", 4),
    ("state", "t2m", 20),
    ("tendency", "t2m", 1),
    ("wind_speed", "wspd", 0),
    ("imerg", "tp_imerg", 3),
    ("nuvole_satellite", "nuvole_sat", 0),
    ("neve_satellite", "neve_sat", -1),
    ("static", "z", -1),
    ("static", "lsm", -1),
    ("solar", "solar_zenith_cos", 0),
]


def componenti_principali(token: torch.Tensor) -> np.ndarray:
    """(H, W, C) -> (H, W, 3) in 0-1: le tre direzioni di massima varianza dei token."""
    piatti = token.reshape(-1, token.shape[-1]).double()
    piatti = piatti - piatti.mean(0, keepdim=True)
    _, _, direzioni = torch.linalg.svd(piatti, full_matrices=False)
    proiezioni = (piatti @ direzioni[:3].T).float()
    minimi, massimi = proiezioni.quantile(0.01, 0), proiezioni.quantile(0.99, 0)
    return (
        ((proiezioni - minimi) / (massimi - minimi))
        .clamp(0, 1)
        .reshape(*token.shape[:2], 3)
        .numpy()
    )


def scegli_canale(layout, gruppo: str, variabile: str, ritardo: int) -> int | None:
    candidati = [
        indice
        for indice, canale in enumerate(layout.channels)
        if canale.group == gruppo and (not variabile or canale.source_variable == variabile)
    ]
    if not candidati:
        return None
    if ritardo < 0:
        return candidati[0]
    con_ritardo = [indice for indice in candidati if layout.channels[indice].lag == ritardo]
    return con_ritardo[0] if con_ritardo else candidati[0]


@torch.no_grad()
def pesi_locali(blocco, normalizzati: torch.Tensor, riga: int, colonna: int) -> np.ndarray:
    """Pesi (teste, 8, 8) della finestra locale per il token (riga, colonna), come nel forward."""
    locale = blocco.local_branch
    imbottiti, pad_h, pad_w = pad_to_window(normalizzati, locale.window)
    alto, largo = imbottiti.shape[1:3]
    spostamento = locale.shift if alto > locale.window and largo > locale.window else 0
    if spostamento:
        imbottiti = torch.roll(imbottiti, shifts=(-spostamento, -spostamento), dims=(1, 2))
    finestre = window_partition(imbottiti, locale.window)
    token_finestra = locale.window * locale.window
    qkv = locale.qkv(finestre).view(-1, token_finestra, 3, locale.heads, locale.head_dim)
    query, chiave, _ = qkv.permute(2, 0, 3, 1, 4)
    coseno, seno, maschera = locale._geometry(
        alto, largo, pad_h, pad_w, spostamento, normalizzati.device, normalizzati.dtype
    )
    coseno, seno = coseno.unsqueeze(1), seno.unsqueeze(1)
    query = apply_rope(locale.query_norm(query), coseno, seno)
    chiave = apply_rope(locale.key_norm(chiave), coseno, seno)
    riga_s, colonna_s = (riga - spostamento) % alto, (colonna - spostamento) % largo
    finestra = (riga_s // locale.window) * (largo // locale.window) + colonna_s // locale.window
    posizione = (riga_s % locale.window) * locale.window + colonna_s % locale.window
    logit = (
        query[finestra, :, posizione].unsqueeze(1) @ chiave[finestra].transpose(-1, -2)
    ).squeeze(1) / math.sqrt(locale.head_dim)
    if maschera is not None:
        logit = (
            logit + maschera[finestra, :, posizione]
            if maschera.ndim == 4
            else logit + maschera[finestra, posizione]
        )
    return logit.softmax(-1).reshape(locale.heads, locale.window, locale.window).numpy()


@torch.no_grad()
def pesi_globali(blocco, normalizzati: torch.Tensor, riga: int, colonna: int) -> np.ndarray:
    """Pesi (teste, h/4, w/4) dell'attenzione globale compressa per il token (riga, colonna)."""
    globale = blocco.global_branch
    batch, altezza, larghezza, canali = normalizzati.shape
    compressi = F.avg_pool2d(
        normalizzati.permute(0, 3, 1, 2),
        kernel_size=globale.compression,
        stride=globale.compression,
        ceil_mode=True,
    ).permute(0, 2, 3, 1)
    alto_c, largo_c = compressi.shape[1:3]
    indice = riga * larghezza + colonna
    query = globale.query(normalizzati.reshape(batch, -1, canali)[:, indice : indice + 1])
    query = query.view(batch, 1, globale.heads, globale.head_dim).permute(0, 2, 1, 3)
    chiave, _ = (
        globale.key_value(compressi.reshape(batch, -1, canali))
        .view(batch, -1, 2, globale.heads, globale.head_dim)
        .permute(2, 0, 3, 1, 4)
    )
    coseno_q, seno_q, coseno_k, seno_k = globale._geometry(
        altezza, larghezza, normalizzati.device, normalizzati.dtype
    )
    query = apply_rope(
        globale.query_norm(query),
        coseno_q[indice : indice + 1][None, None],
        seno_q[indice : indice + 1][None, None],
    )
    chiave = apply_rope(globale.key_norm(chiave), coseno_k[None, None], seno_k[None, None])
    logit = (query @ chiave.transpose(-1, -2))[0, :, 0] / math.sqrt(globale.head_dim)
    return logit.softmax(-1).reshape(globale.heads, alto_c, largo_c).numpy()


@torch.no_grad()
def pesi_stazioni(
    modulo, token: torch.Tensor, stazioni: torch.Tensor, riga: int, colonna: int
) -> np.ndarray:
    """Pesi (teste, stazioni + 1) del token (riga, colonna) sulle stazioni; l'ultimo e' la chiave nulla."""
    batch, _, _, canali = token.shape
    dimensione = canali // modulo.heads
    presenti = stazioni[..., modulo.disponibilita :].amax(dim=-1) > 0
    chiavi, _ = modulo.key_value(modulo.embed(stazioni[..., modulo.geometria :])).chunk(2, -1)
    query = modulo.query(F.rms_norm(token, (canali,)))[:, riga, colonna].view(
        batch, modulo.heads, dimensione
    )
    chiavi = chiavi.view(batch, -1, modulo.heads, dimensione)
    logit = torch.einsum("bhd,bnhd->bhn", query, chiavi) / dimensione**0.5
    centro = (modulo.patch - 1) / 2
    distanza2 = ((riga * modulo.patch + centro) - stazioni[:, :, 0]) ** 2 + (
        ((colonna * modulo.patch + centro) - stazioni[:, :, 1]) * stazioni[:, :, 2]
    ) ** 2
    scala2 = torch.exp(2.0 * modulo.log_scala).view(1, modulo.heads, 1)
    logit = (logit - distanza2[:, None] / (2.0 * scala2)).masked_fill(
        ~presenti[:, None], float("-inf")
    )
    nullo = modulo.logit_nullo.view(1, modulo.heads, 1).expand(batch, modulo.heads, 1)
    return torch.cat([logit, nullo], dim=-1).softmax(-1)[0].numpy()


def chiavi_inca(
    config: Config,
    stats,
    innesto,
    lotto: dict[str, torch.Tensor],
    uscite: dict[str, torch.Tensor],
    gradienti: dict[str, torch.Tensor],
    uscita_fine: torch.Tensor,
    scadenza: int,
) -> dict[str, np.ndarray]:
    """Chiavi `inca_*`: ingresso a 1 km, token INCA, scambi con la griglia da 28 km, previsione a
    1 km contro INCA alla `scadenza` e gradienti, dai ganci del forward e del backward."""
    salvati: dict[str, np.ndarray] = {}
    variabili = list(config.features.inca_variabili)
    passi = config.windows.input_slots
    ingresso = lotto[KEY_INCA].detach()[0]
    # Ordine di `ingresso_inca`: valori per variabile e passo, poi disponibilita', poi 2 statici.
    valore = variabili.index("t2m") * passi + passi - 1
    disponibile = ingresso[(len(variabili) + variabili.index("t2m")) * passi + passi - 1].numpy()
    salvati["inca_t2m_c"] = np.where(
        disponibile > 0, denormalizza_inca("t2m", ingresso[valore].numpy(), stats), np.nan
    ).astype(np.float32)
    salvati["inca_t2m_disponibile"] = disponibile.astype(np.float32)
    salvati["inca_disponibilita"] = np.array(
        float(ingresso[len(variabili) * passi : 2 * len(variabili) * passi].mean())
    )
    salvati["inca_quota_m"] = (ingresso[-2].numpy() * 1000.0 + QUOTA_RIFERIMENTO_M).astype(
        np.float32
    )
    salvati["inca_canali"] = np.array(ingresso.shape[0])
    salvati["inca_forma"] = np.array(ingresso.shape[1:])
    salvati["inca_variabili"] = np.array(variabili)
    salvati["inca_passi"] = np.array(passi)
    salvati["inca_gradiente_ingresso"] = lotto[KEY_INCA].grad[0].abs().sum(0).numpy()
    store = xr.open_zarr(config.inca_path, consolidated=None)
    lat, lon = store["lat"].values, store["lon"].values
    distanza2 = (lat - PDI[0]) ** 2 + ((lon - PDI[1]) * math.cos(math.radians(PDI[0]))) ** 2
    salvati["inca_pixel_pdi"] = np.array(np.unravel_index(int(np.argmin(distanza2)), lat.shape))

    token_y, token_x = innesto.griglia_token
    compressione = innesto.blocchi[0].global_branch.compression
    salvati["inca_token_forma"] = np.array((token_y, token_x))
    salvati["inca_token_canali"] = np.array(innesto.spec.channels)
    salvati["inca_patch"] = np.array(innesto.spec.patch)
    salvati["inca_teste"] = np.array(innesto.spec.heads)
    salvati["inca_finestra"] = np.array(innesto.spec.window)
    salvati["inca_chiavi_globali"] = np.array(
        math.ceil(token_y / compressione) * math.ceil(token_x / compressione)
    )
    salvati["inca_token_patch"] = componenti_principali(uscite["inca_embed"][0].permute(1, 2, 0))
    prima_riga, ultima_riga, prima_colonna, ultima_colonna = innesto.vicini
    salvati["inca_vicini"] = np.array(innesto.vicini)
    for numero in range(len(innesto.blocchi)):
        fini = uscite[f"inca_blocco{numero}"][0] + uscite[f"inca_dal_grosso{numero}"][0].reshape(
            token_y, token_x, -1
        )
        salvati[f"inca_token_blocco{numero}"] = componenti_principali(fini)
        # Quanto lo scambio cambia i token da 28 km attorno al riquadro, assoluto e relativo.
        aggiunta = (
            uscite[f"inca_al_grosso{numero}"][0]
            .reshape(ultima_riga - prima_riga, ultima_colonna - prima_colonna, -1)
            .norm(dim=-1)
        )
        grossi = uscite[f"blocco{numero}"][0, prima_riga:ultima_riga, prima_colonna:ultima_colonna]
        salvati[f"inca_al_grosso{numero}"] = aggiunta.numpy()
        salvati[f"inca_al_grosso_relativo{numero}"] = (aggiunta / grossi.norm(dim=-1)).numpy()
        if f"inca_blocco{numero}" in gradienti:
            salvati[f"inca_gradiente_blocco{numero}"] = (
                gradienti[f"inca_blocco{numero}"][0].norm(dim=-1).numpy()
            )
    for nome in ("embed", "testa"):
        if f"inca_{nome}" in gradienti:
            salvati[f"inca_gradiente_{nome}"] = gradienti[f"inca_{nome}"][0].norm(dim=0).numpy()

    bersagli = tuple(config.features.inca_bersagli)
    passi_uscita = config.windows.output_slots
    salvati["inca_bersagli"] = np.array(bersagli)
    salvati["inca_uscite_canali"] = np.array(uscita_fine.shape[1])
    salvati["inca_testa_canali"] = np.array(innesto.testa.out_channels)
    fine = uscita_fine.detach()
    ancora = lotto[chiave_inca("ancora", "t2m")][0, scadenza]
    media = blocco_innesto(fine, bersagli, passi_uscita, "t2m", "mean")[0, scadenza] + ancora
    presenti = lotto[chiave_inca("maschera", "t2m")][0, scadenza].numpy() > 0
    vero = lotto[chiave_inca("bersaglio", "t2m")][0, scadenza].numpy()
    salvati["inca_uscita_t2m_c"] = denormalizza_inca("t2m", media.numpy(), stats)
    salvati["inca_uscita_t2m_logvar"] = blocco_innesto(
        fine, bersagli, passi_uscita, "t2m", "log_var"
    )[0, scadenza].numpy()
    salvati["inca_ancora_t2m_c"] = denormalizza_inca("t2m", ancora.numpy(), stats)
    salvati["inca_vero_t2m_c"] = np.where(
        presenti, denormalizza_inca("t2m", vero, stats), np.nan
    ).astype(np.float32)
    for nome, campo in (
        ("inca_mae_t2m", "inca_uscita_t2m_c"),
        ("inca_mae_ancora_t2m", "inca_ancora_t2m_c"),
    ):
        salvati[nome] = np.array(
            float(np.abs(salvati[campo] - salvati["inca_vero_t2m_c"])[presenti].mean())
        )
    # Lo store INCA ha le righe da sud a nord: le mappe vanno salvate col nord in alto, come le
    # altre della traccia (i 5 x 5 token vicini sono gia' sulla griglia da 28 km).
    salvati["inca_nord_in_alto"] = np.array(True)
    if lat[0].mean() < lat[-1].mean():
        for chiave in list(salvati):
            if salvati[chiave].ndim >= 2 and not chiave.startswith("inca_al_grosso"):
                salvati[chiave] = np.ascontiguousarray(salvati[chiave][::-1])
        salvati["inca_pixel_pdi"][0] = lat.shape[0] - 1 - salvati["inca_pixel_pdi"][0]
    return salvati


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "h_6h_5g_finale.yaml"
    )
    parser.add_argument("--fold", type=int, default=94)
    parser.add_argument("--ultimo-ingresso", default="2026-02-18T06")
    parser.add_argument(
        "--uscita",
        type=Path,
        default=None,
        help="npz da scrivere (predefinito: traccia_rete.npz, traccia_rete_inca.npz con INCA)",
    )
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)

    config = Config.load(args.config, project_root=PROJECT_ROOT)
    destinazione = args.uscita or (
        USCITA_INCA if config.features.include_inca else USCITA_PREDEFINITA
    )
    if config.features.include_inca and destinazione.resolve() == USCITA_PREDEFINITA.resolve():
        raise SystemExit(
            "la traccia con INCA va scritta a parte, non sopra quella della rete congelata"
        )
    network, stats, input_layout, output_layout = load_checkpoint(config, args.fold)
    tempi = xr.open_zarr(config.zarr_path, consolidated=None)["valid_time"].values
    ultimo = int(np.flatnonzero(tempi == np.datetime64(args.ultimo_ingresso))[0])
    inizio = ultimo - config.windows.input_slots + 1
    if inizio not in set(sample_starts(config, args.fold, "val")):
        raise SystemExit(f"la finestra che parte allo slot {inizio} non e' della validazione")
    reader = build_reader(config, input_layout, cache_size=1)
    dataset = WeatherWindowDataset(
        config,
        input_layout,
        stats,
        [inizio],
        reader,
        crop_size=None,
        crops_per_window=1,
        seed=config.training.seed + 1000 + args.fold,
        deterministic_crops=True,
    )
    campione = dataset[0]
    lotto = {
        chiave: valore.unsqueeze(0)
        for chiave, valore in campione.items()
        if torch.is_tensor(valore)
    }
    caratteristiche = lotto[KEY_FEATURES].clone().requires_grad_(True)
    altri = (lotto[KEY_STAZIONI],) if KEY_STAZIONI in lotto else ()
    con_inca = KEY_INCA in lotto
    if con_inca:
        # Anche l'ingresso a 1 km riceve il gradiente: |dL/dx| per pixel INCA.
        lotto[KEY_INCA] = lotto[KEY_INCA].clone().requires_grad_(True)

    uscite: dict[str, torch.Tensor] = {}
    gradienti: dict[str, torch.Tensor] = {}
    entrate: dict[str, torch.Tensor] = {}

    def gancio(nome: str):
        def registra(_modulo, _ingressi, uscita):
            uscite[nome] = uscita.detach()
            if uscita.requires_grad:
                uscita.register_hook(
                    lambda gradiente: gradienti.__setitem__(nome, gradiente.detach())
                )

        return registra

    moduli = {
        "mixer": network.temporal_mixer,
        "patch": network.patch_embed,
        "stazioni": network.stazioni_puntuali,
        "norma_uscita": network.output_norm,
        "testa": network.head,
    }
    for numero, blocco in enumerate(network.blocks):
        moduli[f"blocco{numero}"] = blocco
        moduli[f"blocco{numero}_locale"] = blocco.local_branch
        moduli[f"blocco{numero}_globale"] = blocco.global_branch
        moduli[f"blocco{numero}_ffn"] = blocco.ffn
        # L'ingresso vero del blocco: con INCA e' l'uscita del precedente piu' lo scambio.
        blocco.register_forward_pre_hook(
            lambda _modulo, ingressi, nome=f"blocco{numero}": entrate.__setitem__(
                nome, ingressi[0].detach()
            )
        )
    innesto = network.innesto
    if innesto is not None:
        moduli["inca_embed"] = innesto.embed
        moduli["inca_testa"] = innesto.testa
        for numero in range(len(innesto.blocchi)):
            moduli[f"inca_blocco{numero}"] = innesto.blocchi[numero]
            moduli[f"inca_dal_grosso{numero}"] = innesto.dal_grosso[numero]
            moduli[f"inca_al_grosso{numero}"] = innesto.al_grosso[numero]
    for nome, modulo in moduli.items():
        if modulo is not None:
            modulo.register_forward_hook(gancio(nome))

    bersagli, riferimenti = split_baselines(lotto)
    criterio = CompositeLoss(
        output_layout,
        config.training.loss_weights,
        slot_hours=config.time.slot_hours,
        input_slots=config.windows.input_slots,
        frequenze_soglie=frequenze_soglie(config),
        soglie_solo_terra=config.training.soglie_neve_solo_terra,
        stats=stats,
    )
    perdita_inca = None
    if con_inca:
        if not config.features.inca_bersagli:
            raise SystemExit("la traccia con INCA richiede le uscite a 1 km")
        perdita_inca = PerditaInnesto(
            tuple(config.features.inca_bersagli),
            config.windows.output_slots,
            config.training.loss_weights.innesto,
            forma=config.training.loss_weights.gaussian_form,
            pesi=config.training.loss_weights.innesto_per_target,
        )
    uscita_rete = chiama_rete(network, lotto, caratteristiche=caratteristiche)
    previsione = output_layout.apply_anchor(uscita_grossa(uscita_rete), riferimenti)
    perdita = criterio(previsione, bersagli)
    perdite_inca: dict[str, np.ndarray] = {}
    if perdita_inca is not None:
        # Come in `train.run_epoch`: il termine delle uscite a 1 km entra nel totale prima del backward.
        if not isinstance(uscita_rete, UsciteInnesto):
            raise SystemExit("la rete con INCA non ha restituito le uscite a 1 km")
        termine_inca, termini_inca = perdita_inca(uscita_rete.fine, lotto)
        perdite_inca = {
            "perdita_grossa": np.array(float(perdita.total.detach())),
            "inca_perdita_termine": np.array(float(termine_inca.detach())),
            "inca_perdita_peso": np.array(perdita_inca.peso),
            "inca_perdita_nomi": np.array(list(termini_inca)),
            "inca_perdita_valori": np.array(
                [float(valore.detach()) for valore in termini_inca.values()]
            ),
        }
        perdita = LossBreakdown(
            total=perdita.total + termine_inca,
            components={**perdita.components, **termini_inca},
        )
    perdita.total.backward()

    latitudini = xr.open_zarr(config.static_path, consolidated=None)["latitude"].values
    longitudini = xr.open_zarr(config.static_path, consolidated=None)["longitude"].values
    cella = (
        int(np.argmin(np.abs(latitudini - PDI[0]))),
        int(np.argmin(np.abs(longitudini - PDI[1]))),
    )
    patch = config.model.patch
    token_pdi = (cella[0] // patch, cella[1] // patch)

    salvati: dict[str, np.ndarray] = {}
    salvati["perdita_totale"] = np.array(float(perdita.total.detach()))
    salvati["perdita_nomi"] = np.array(list(perdita.components))
    salvati["perdita_valori"] = np.array(
        [float(valore.detach()) for valore in perdita.components.values()]
    )
    gruppi: dict[str, int] = defaultdict(int)
    for canale in input_layout.channels:
        gruppi[canale.group] += 1
    variabili_per_gruppo: dict[str, set[str]] = defaultdict(set)
    for canale in input_layout.channels:
        variabili_per_gruppo[canale.group].add(canale.source_variable)
    for gruppo, numero in gruppi.items():
        print(f"  {gruppo}: {numero} canali, variabili {sorted(variabili_per_gruppo[gruppo])}")
    salvati["gruppi_nomi"] = np.array(list(gruppi))
    salvati["gruppi_canali"] = np.array(list(gruppi.values()))
    mappe, etichette = [], []
    for gruppo, variabile, ritardo in CANALI_MOSTRATI:
        indice = scegli_canale(input_layout, gruppo, variabile, ritardo)
        if indice is None:
            continue
        canale = input_layout.channels[indice]
        print(f"  mostrato: {canale.name} (gruppo {canale.group}, ritardo {canale.lag})")
        mappe.append(caratteristiche.detach()[0, indice, ::2, ::2].numpy().astype(np.float16))
        etichette.append(f"{canale.group}|{canale.source_variable}|{canale.lag}")
    salvati["ingressi"] = np.stack(mappe)
    salvati["ingressi_nomi"] = np.array(etichette)
    # Sensibilita' della loss agli ingressi, per gruppo di canali: |gradiente| medio.
    sensibilita = caratteristiche.grad[0].abs()
    nomi_gruppi = list(gruppi)
    salvati["sensibilita_gruppi"] = np.stack(
        [
            sensibilita[[i for i, c in enumerate(input_layout.channels) if c.group == g]]
            .mean(0)[::2, ::2]
            .numpy()
            for g in nomi_gruppi
        ]
    ).astype(np.float16)

    salvati["token_patch"] = componenti_principali(uscite["patch"][0].permute(1, 2, 0))
    salvati["token_stazioni"] = componenti_principali(uscite["stazioni"][0])
    salvati["stazioni_contributo"] = (
        (uscite["stazioni"][0] - uscite["patch"][0].permute(1, 2, 0)).norm(dim=-1).numpy()
    )
    for numero, blocco in enumerate(network.blocks):
        salvati[f"token_blocco{numero}"] = componenti_principali(uscite[f"blocco{numero}"][0])
        salvati[f"norma_locale{numero}"] = uscite[f"blocco{numero}_locale"][0].norm(dim=-1).numpy()
        salvati[f"norma_globale{numero}"] = (
            uscite[f"blocco{numero}_globale"][0].norm(dim=-1).numpy()
        )
        salvati[f"norma_ffn{numero}"] = uscite[f"blocco{numero}_ffn"][0].norm(dim=-1).numpy()
        with torch.no_grad():
            normalizzati = blocco.attention_norm(entrate[f"blocco{numero}"])
        salvati[f"attenzione_locale{numero}"] = pesi_locali(blocco, normalizzati, *token_pdi)
        salvati[f"attenzione_globale{numero}"] = pesi_globali(blocco, normalizzati, *token_pdi)
        if f"blocco{numero}" in gradienti:
            salvati[f"gradiente_blocco{numero}"] = (
                gradienti[f"blocco{numero}"][0].norm(dim=-1).numpy()
            )
    for nome in ("patch", "stazioni", "norma_uscita"):
        if nome in gradienti:
            gradiente = gradienti[nome][0]
            salvati[f"gradiente_{nome}"] = (
                gradiente.norm(dim=0) if nome == "patch" else gradiente.norm(dim=-1)
            ).numpy()
    if "testa" in gradienti:
        salvati["gradiente_testa"] = gradienti["testa"][0].norm(dim=0).numpy()
    salvati["gradiente_ingresso"] = sensibilita.sum(0)[::2, ::2].numpy()
    if altri:
        stazioni = altri[0].float()
        salvati["attenzione_stazioni"] = pesi_stazioni(
            network.stazioni_puntuali, uscite["patch"].permute(0, 2, 3, 1), stazioni, *token_pdi
        )
        salvati["stazioni_riga_colonna"] = stazioni[0, :, :2].numpy()
        salvati["stazioni_presenti"] = (
            stazioni[0, :, network.stazioni_puntuali.disponibilita :].amax(-1) > 0
        ).numpy()
        salvati["stazioni_caratteristiche"] = np.array(stazioni.shape[-1])

    scadenza = 5
    anticipata = previsione.detach()
    for variabile, componente, nome in (
        ("t2m", "mean", "t2m_media"),
        ("t2m", "log_var", "t2m_logvar"),
        ("tp", "occurrence_logit", "pioggia_logit"),
        ("tp", "amount", "pioggia_quantita"),
        ("sf", "fraction_logit", "neve_logit"),
        ("sf", "soglia_1", "soglia10_logit"),
        ("tcc", "mean", "nuvole_media"),
        ("u10", "mean", "u10_media"),
        ("v10", "mean", "v10_media"),
    ):
        salvati[f"uscita_{nome}"] = output_layout.select(anticipata, variabile, componente)[
            0, scadenza
        ].numpy()
    # La normalizzazione lavora nelle unita' di lavoro: la temperatura torna gia' in gradi Celsius.
    salvati["uscita_t2m_c"] = stats.denormalize("t2m", salvati["uscita_t2m_media"])
    salvati["vero_t2m_c"] = stats.denormalize("t2m", bersagli["target_t2m"][0, scadenza].numpy())
    salvati["vero_pioggia"] = bersagli["target_tp_occurrence"][0, scadenza].numpy()
    salvati["vero_neve_frazione"] = bersagli["target_sf_fraction"][0, scadenza].numpy()
    salvati["vero_soglia10"] = bersagli["target_sf_soglia_1"][0, scadenza].numpy()
    salvati["riferimento_t2m"] = riferimenti["t2m"][0, scadenza].numpy()
    salvati["scadenza_ore"] = np.array(6 * (scadenza + 1))
    salvati["ultimo_ingresso"] = np.array(args.ultimo_ingresso)
    salvati["cella_pdi"] = np.array(cella)
    salvati["token_pdi"] = np.array(token_pdi)
    if con_inca:
        salvati.update(perdite_inca)
        salvati.update(
            chiavi_inca(
                config, stats, innesto, lotto, uscite, gradienti, uscita_rete.fine, scadenza
            )
        )

    norme_parametri: dict[str, float] = defaultdict(float)
    conteggi_parametri: dict[str, int] = defaultdict(int)
    for nome, parametro in network.named_parameters():
        parti = nome.split(".")
        modulo = ".".join(parti[:3]) if parti[0] == "blocks" else parti[0]
        if parti[0] == "innesto":
            # Componenti INCA: embedding, ogni blocco e scambio, norma e testa a 1 km.
            modulo = ".".join(
                parti[:3] if parti[1] in ("blocchi", "dal_grosso", "al_grosso") else parti[:2]
            )
        conteggi_parametri[modulo] += parametro.numel()
        if parametro.grad is not None:
            norme_parametri[modulo] += float(parametro.grad.pow(2).sum())
    salvati["parametri_moduli"] = np.array(list(conteggi_parametri))
    salvati["parametri_conteggi"] = np.array(list(conteggi_parametri.values()))
    salvati["parametri_gradienti"] = np.array(
        [math.sqrt(norme_parametri[m]) for m in conteggi_parametri]
    )
    salvati["parametri_totali"] = np.array(sum(conteggi_parametri.values()))
    # CMuon: valori singolari del gradiente di una matrice vera prima e dopo Newton-Schulz.
    matrice = network.blocks[3].ffn.gate.weight.grad
    salvati["muon_prima"] = torch.linalg.svdvals(matrice / matrice.norm()).numpy()
    salvati["muon_dopo"] = torch.linalg.svdvals(ortogonalizza(matrice)).numpy()

    if con_inca:
        for modulo, numero in conteggi_parametri.items():
            if modulo.startswith("innesto"):
                print(
                    f"  {modulo}: {numero:,} parametri, |g| {math.sqrt(norme_parametri[modulo]):.3g}"
                )
        print(
            f"INCA: perdita a 1 km {float(salvati['inca_perdita_termine']):.4f} (grossa "
            f"{float(salvati['perdita_grossa']):.4f}), t2m a +{int(salvati['scadenza_ore'])} h "
            f"MAE {float(salvati['inca_mae_t2m']):.2f} C (ancora {float(salvati['inca_mae_ancora_t2m']):.2f} C)"
        )
    destinazione.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destinazione, **salvati)
    print(
        f"salvata {destinazione}: perdita {float(perdita.total.detach()):.4f}, componenti "
        f"{dict(zip(salvati['perdita_nomi'], np.round(salvati['perdita_valori'], 4), strict=True))}; "
        f"parametri {int(salvati['parametri_totali']):,}; token di PDI {token_pdi}"
    )


if __name__ == "__main__":
    main()
