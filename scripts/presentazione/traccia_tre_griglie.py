"""Forward e backward reali della rete a tre griglie, per la GIF tecnica dell'architettura.

Prende una finestra della validazione con gli stessi ingressi di `train.train_fold`, esegue il
forward e il backward della perdita composita senza passo dell'ottimizzatore, e salva in un npz
quello che passa davvero per ogni operazione: ingressi, token delle tre griglie, uscite dei rami
locale e globale e della SwiGLU, pesi d'attenzione del token di PDI, uscite, gradienti, forme e
parametri di ogni strato. Non modifica pesi ne' file del modello.

Uso:
    python scripts/presentazione/traccia_tre_griglie.py --config configs/h_6h_5g_globale_crps.yaml
"""

from __future__ import annotations

import argparse
import math
import time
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
from dwf.data.era5_globale import CAMPI_ERA5_GLOBALE, KEY_ERA5_GLOBALE, LettoreEra5Globale
from dwf.data.features import GROUP_STATE
from dwf.data.inca import KEY_INCA, chiave_inca, denormalizza_inca
from dwf.data.ingressi_ifs import CorrezioneMensileIfs, LettoreIngressiIfs
from dwf.models.losses import KEY_TERRA, CompositeLoss, PerditaInnesto
from dwf.models.window_gist import griglia_globale, rete
from dwf.models.window_gist.innesto import blocco_innesto, uscita_grossa
from dwf.models.window_gist.layers import apply_rope, pad_to_window, window_partition
from dwf.optim import ortogonalizza
from dwf.train import frequenze_soglie, load_checkpoint, terra_per_soglie

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PDI = (46.5, 12.5)
GRIGLIE = ("regionale", "inca", "globale")
SCADENZA = 5


def componenti_principali(token: torch.Tensor) -> np.ndarray:
    """(H, W, C) -> (H, W, 3) in 0-1: le tre direzioni di massima varianza dei token."""
    piatti = token.reshape(-1, token.shape[-1]).double()
    piatti = piatti - piatti.mean(0)
    direzioni = torch.linalg.eigh(piatti.T @ piatti).eigenvectors[:, -3:].flip(1)
    proiezioni = piatti @ direzioni
    basso, alto = proiezioni.quantile(0.02, 0), proiezioni.quantile(0.98, 0)
    colori = ((proiezioni - basso) / (alto - basso)).clamp(0, 1)
    return (0.14 + 0.8 * colori).reshape(*token.shape[:2], 3).float().numpy()


@torch.no_grad()
def finestra_locale(locale, norma: torch.Tensor, riga: int, colonna: int):
    """Pesi `(teste, 64, 64)` della finestra che contiene il token, e la sua riga nella finestra."""
    if locale.sink is not None:
        raise SystemExit("ramo locale con sink: pesi non ricostruibili da questo script")
    imbottiti, pad_h, pad_w = pad_to_window(norma, locale.window)
    alto, largo = imbottiti.shape[1:3]
    passo = locale.shift if alto > locale.window and largo > locale.window else 0
    if passo:
        imbottiti = torch.roll(imbottiti, shifts=(-passo, -passo), dims=(1, 2))
    finestre = window_partition(imbottiti, locale.window)
    lato = locale.window
    qkv = locale.qkv(finestre).view(-1, lato * lato, 3, locale.heads, locale.head_dim)
    query, chiave, valori = qkv.permute(2, 0, 3, 1, 4)
    coseno, seno, maschera = locale._geometry(
        alto, largo, pad_h, pad_w, passo, norma.device, norma.dtype
    )
    query = apply_rope(locale.query_norm(query), coseno.unsqueeze(1), seno.unsqueeze(1))
    chiave = apply_rope(locale.key_norm(chiave), coseno.unsqueeze(1), seno.unsqueeze(1))
    riga_s, colonna_s = (riga - passo) % alto, (colonna - passo) % largo
    indice = (riga_s // lato) * (largo // lato) + colonna_s // lato
    logit = query[indice] @ chiave[indice].transpose(-1, -2) / math.sqrt(locale.head_dim)
    if maschera is not None:
        parte = maschera[indice]
        logit = logit.masked_fill(~parte, -math.inf) if parte.dtype == torch.bool else logit + parte
    origine = (riga - riga_s % lato, colonna - colonna_s % lato)
    posizione = (riga_s % lato) * lato + colonna_s % lato
    pesi = logit.softmax(-1)
    uscita = uscita_dai_pesi(locale, pesi[:, posizione], valori[indice], norma[0, riga, colonna])
    return pesi.numpy(), posizione, origine, uscita


@torch.no_grad()
def pesi_globali(ramo, norme: list[torch.Tensor], inca, globale, indice: int):
    """Pesi `(teste, chiavi)` del token `indice` sulle chiavi comuni, e quante per sorgente."""
    if ramo.sink is not None:
        raise SystemExit("ramo globale con sink: pesi non ricostruibili da questo script")
    grossi = norme[0]
    dim = grossi.shape[-1]
    r0, r1, c0, c1 = inca.vicini
    sorgenti = [
        griglia_globale._compressi(grossi, ramo.compression),
        grossi[:, r0:r1, c0:c1].reshape(1, -1, dim),
        griglia_globale._compressi(norme[1], inca.raggruppamento),
        griglia_globale._compressi(norme[2], globale.spec.compressione),
    ]
    quante = [sorgente.shape[1] for sorgente in sorgenti]
    tutte = torch.cat([norma.reshape(1, -1, dim) for norma in norme], dim=1)
    query = ramo.query(tutte[:, indice]).view(1, ramo.heads, 1, ramo.head_dim)
    chiave = ramo.key_value(torch.cat(sorgenti, 1)).view(1, -1, 2, ramo.heads, ramo.head_dim)
    chiave, valori = chiave.permute(2, 0, 3, 1, 4)
    coseno_q, seno_q, coseno_k, seno_k = griglia_globale._geometria(
        grossi.shape[1],
        grossi.shape[2],
        ramo.head_dim,
        ramo.compression,
        grossi.device,
        grossi.dtype,
        inca,
        globale,
    )
    uno = slice(indice, indice + 1)
    query = apply_rope(ramo.query_norm(query), coseno_q[uno][None, None], seno_q[uno][None, None])
    chiave = apply_rope(ramo.key_norm(chiave), coseno_k[None, None], seno_k[None, None])
    logit = (query @ chiave.transpose(-1, -2))[0, :, 0] / math.sqrt(ramo.head_dim)
    pesi = logit.softmax(-1)
    return pesi.numpy(), quante, uscita_dai_pesi(ramo, pesi, valori[0], tutte[0, indice])


@torch.no_grad()
def pesi_stazioni(modulo, token: torch.Tensor, stazioni: torch.Tensor, riga: int, colonna: int):
    """Pesi `(teste, stazioni + 1)` del token sulle stazioni; l'ultimo e' la chiave nulla."""
    canali = token.shape[-1]
    dimensione = canali // modulo.heads
    presenti = stazioni[..., modulo.disponibilita :].amax(dim=-1) > 0
    chiavi, _ = modulo.key_value(modulo.embed(stazioni[..., modulo.geometria :])).chunk(2, -1)
    query = modulo.query(F.rms_norm(token, (canali,)))[:, riga, colonna]
    query = query.view(1, modulo.heads, dimensione)
    chiavi = chiavi.view(1, -1, modulo.heads, dimensione)
    logit = torch.einsum("bhd,bnhd->bhn", query, chiavi) / dimensione**0.5
    centro = (modulo.patch - 1) / 2
    distanza2 = (riga * modulo.patch + centro - stazioni[:, :, 0]) ** 2 + (
        (colonna * modulo.patch + centro - stazioni[:, :, 1]) * stazioni[:, :, 2]
    ) ** 2
    scala2 = torch.exp(2.0 * modulo.log_scala).view(1, modulo.heads, 1)
    logit = (logit - distanza2[:, None] / (2.0 * scala2)).masked_fill(~presenti[:, None], -math.inf)
    nullo = modulo.logit_nullo.view(1, modulo.heads, 1)
    return torch.cat([logit, nullo], dim=-1).softmax(-1)[0].numpy()


class Registratore:
    """Tiene le uscite di ogni operazione e il gradiente della perdita rispetto a ognuna."""

    def __init__(self) -> None:
        self.valori: dict[str, torch.Tensor] = {}
        self.gradienti: dict[str, torch.Tensor] = {}

    def segna(self, nome: str, valore: torch.Tensor) -> None:
        self.valori[nome] = valore.detach()
        if valore.requires_grad:
            valore.register_hook(lambda g: self.gradienti.__setitem__(nome, g.detach()))

    def norma_gradiente(self, nome: str) -> np.ndarray:
        """Zero se nessuno legge il valore: i token globali dopo l'ultimo blocco."""
        if nome not in self.gradienti:
            return np.zeros(self.valori[nome].shape[1:3], dtype=np.float32)
        return self.gradienti[nome][0].norm(dim=-1).numpy()

    def gancio(self, nome: str):
        return lambda _modulo, _ingressi, uscita: self.segna(nome, uscita)

    def gancio_per_griglia(self, nome: str):
        """Per i moduli condivisi, chiamati una volta per griglia nell'ordine di `GRIGLIE`."""
        chiamate = [0]

        def registra(_modulo, _ingressi, uscita):
            if chiamate[0] < len(GRIGLIE):
                self.segna(f"{nome}_{GRIGLIE[chiamate[0]]}", uscita)
            chiamate[0] += 1

        return registra


def campione_di_validazione(config: Config, stats, layout, ultimo_ingresso: str, fold: int):
    """Il campione come lo prepara `train_fold` per la validazione."""
    tempi = xr.open_zarr(config.zarr_path, consolidated=None)["valid_time"].values
    ultimo = int(np.flatnonzero(tempi == np.datetime64(ultimo_ingresso))[0])
    inizio = ultimo - config.windows.input_slots + 1
    if inizio not in set(sample_starts(config, fold, "val")):
        raise SystemExit(f"la finestra che parte allo slot {inizio} non e' della validazione")
    lettore = build_reader(config, layout, cache_size=1)
    stato = tuple(
        dict.fromkeys(c.source_variable for c in layout.channels if c.group == GROUP_STATE)
    )
    correzione = CorrezioneMensileIfs(config.correzione_ifs_mensile_path, stato, lettore.shape)
    lettore = LettoreIngressiIfs(
        lettore,
        config.ifs_store_path,
        stato,
        ingressi=config.windows.input_slots,
        correzione=None,
        globale=LettoreEra5Globale(
            config.ifs_globale_path, tempi_regionali=lettore.lettore_globale.tempi
        ),
    )
    dataset = WeatherWindowDataset(
        config,
        layout,
        stats,
        [inizio],
        lettore,
        seed=config.training.seed + 1000 + fold,
        deterministic_crops=True,
        correzione_ifs=correzione,
        ingressi_ifs=True,
    )
    return {k: v.unsqueeze(0) for k, v in dataset[0].items() if torch.is_tensor(v)}


def controlla(nome: str, ricostruita: torch.Tensor, registrata: torch.Tensor) -> None:
    """I pesi d'attenzione mostrati devono ridare l'uscita che la rete ha davvero prodotto."""
    errore = float((ricostruita - registrata).norm() / registrata.norm())
    if errore > 1e-3:
        raise SystemExit(f"{nome}: attenzione ricostruita diversa da quella vera ({errore:.2e})")


@torch.no_grad()
def uscita_dai_pesi(ramo, pesi: torch.Tensor, valori: torch.Tensor, token: torch.Tensor):
    """Uscita del ramo per un token: pesi `(teste, chiavi)`, valori `(teste, chiavi, d)`."""
    attesa = torch.einsum("hk,hkd->hd", pesi, valori).reshape(-1)
    if ramo.gate is not None:
        attesa = attesa * torch.sigmoid(ramo.gate(token))
    return ramo.output(attesa)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/h_6h_5g_globale_crps.yaml"))
    parser.add_argument("--progetto", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--fold", type=int, default=94)
    parser.add_argument("--ultimo-ingresso", default="2026-02-18T06")
    parser.add_argument("--uscita", type=Path, default=None)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    avvio = time.monotonic()

    def passo(testo: str) -> None:
        print(f"{time.monotonic() - avvio:6.0f} s  {testo}", flush=True)

    config = Config.load(args.config, project_root=args.progetto)
    destinazione = args.uscita or args.progetto / "datasets/presentazione/traccia_tre_griglie.npz"
    network, stats, layout, uscite = load_checkpoint(config, args.fold)
    passo("rete caricata")
    lotto = campione_di_validazione(config, stats, layout, args.ultimo_ingresso, args.fold)
    passo("campione pronto: " + ", ".join(f"{k} {tuple(v.shape)}" for k, v in lotto.items()))
    ingressi = {"regionale": KEY_FEATURES, "inca": KEY_INCA, "globale": KEY_ERA5_GLOBALE}
    for chiave in ingressi.values():
        lotto[chiave] = lotto[chiave].clone().requires_grad_(True)
    stazioni = lotto[KEY_STAZIONI]

    r = Registratore()
    inca, globale = network.innesto, network.griglia_globale
    network.temporal_mixer.register_forward_hook(r.gancio("mixer"))
    network.patch_embed.register_forward_hook(r.gancio("patch"))
    network.stazioni_puntuali.register_forward_hook(r.gancio("stazioni"))
    network.head.register_forward_hook(r.gancio("testa_regionale"))
    inca.testa.register_forward_hook(r.gancio("testa_inca"))
    for numero, blocco in enumerate(network.blocks):
        blocco.local_branch.register_forward_hook(r.gancio_per_griglia(f"locale{numero}"))
        blocco.ffn.register_forward_hook(r.gancio_per_griglia(f"ffn{numero}"))

    norme_dei_blocchi: list[list[torch.Tensor]] = []
    attenzione_vera = griglia_globale._attenzione_globale
    blocco_vero = rete.blocco_condiviso

    def attenzione_registrata(ramo, norme, **griglie):
        numero = len(norme_dei_blocchi)
        norme_dei_blocchi.append([norma.detach() for norma in norme])
        parti = attenzione_vera(ramo, norme, **griglie)
        for nome, parte in zip(GRIGLIE, parti, strict=True):
            r.segna(f"globale{numero}_{nome}", parte)
        return parti

    def blocco_registrato(blocco, grossi, **griglie):
        numero = len(norme_dei_blocchi)
        if numero == 0:
            ingressi_blocchi = (grossi, griglie["fini"], griglie["lontani"])
            for nome, token in zip(GRIGLIE, ingressi_blocchi, strict=True):
                r.segna(f"token_ingresso_{nome}", token)
        fuori = blocco_vero(blocco, grossi, **griglie)
        for nome, token in zip(GRIGLIE, fuori, strict=True):
            r.segna(f"token{numero}_{nome}", token)
        return fuori

    griglia_globale._attenzione_globale = attenzione_registrata
    rete.blocco_condiviso = blocco_registrato

    bersagli, riferimenti = split_baselines(lotto)
    terra = terra_per_soglie(config, layout, stats)
    if terra is not None:
        bersagli[KEY_TERRA] = (lotto[KEY_FEATURES][:, terra[0]] >= terra[1]).float().detach()
    pesi = config.training.loss_weights
    criterio = CompositeLoss(
        uscite,
        pesi,
        slot_hours=config.time.slot_hours,
        input_slots=config.windows.input_slots,
        frequenze_soglie=frequenze_soglie(config),
        soglie_solo_terra=config.training.soglie_neve_solo_terra,
        stats=stats,
    )
    bersagli_inca = tuple(config.features.inca_bersagli)
    perdita_inca = PerditaInnesto(
        bersagli_inca,
        config.windows.output_slots,
        pesi.innesto,
        forma=pesi.gaussian_form,
        pesi=pesi.innesto_per_target,
    )
    uscita = chiama_rete(network, lotto)
    passo("forward")
    previsione = uscite.apply_anchor(uscita_grossa(uscita), riferimenti)
    grossa = criterio(previsione, bersagli)
    fine, termini_fini = perdita_inca(uscita.fine, lotto)
    totale = grossa.total + fine
    totale.backward()
    passo(f"backward, perdita {float(totale.detach()):.4f}")

    s: dict[str, np.ndarray] = {}
    componenti = {**grossa.components, **termini_fini}
    s["perdita_totale"] = np.array(float(totale.detach()))
    s["perdita_grossa"] = np.array(float(grossa.total.detach()))
    s["perdita_inca"] = np.array(float(fine.detach()))
    s["perdita_nomi"] = np.array(list(componenti))
    s["perdita_valori"] = np.array([float(v.detach()) for v in componenti.values()])
    s["ultimo_ingresso"] = np.array(args.ultimo_ingresso)

    # Posizione di PDI sulle tre griglie.
    statico = xr.open_zarr(config.static_path, consolidated=None)
    cella = tuple(
        int(np.argmin(np.abs(statico[asse].values - valore)))
        for asse, valore in zip(("latitude", "longitude"), PDI, strict=True)
    )
    store = xr.open_zarr(config.inca_path, consolidated=None)
    lat, lon = store["lat"].values, store["lon"].values
    distanza2 = (lat - PDI[0]) ** 2 + ((lon - PDI[1]) * math.cos(math.radians(PDI[0]))) ** 2
    pixel = tuple(int(n) for n in np.unravel_index(int(np.argmin(distanza2)), lat.shape))
    if lat[0].mean() > lat[-1].mean():
        raise SystemExit("store INCA con il nord in alto: togliere il ribaltamento")
    patch = config.model.patch
    s["cella_pdi"], s["pixel_pdi"] = np.array(cella), np.array(pixel)
    s["inca_bordi"] = np.array([lat.max(), lat.min(), lon.min(), lon.max()])
    token_pdi = {
        "regionale": (cella[0] // patch, cella[1] // patch),
        "inca": (pixel[0] // inca.spec.patch, pixel[1] // inca.spec.patch),
    }
    forme = {n: r.valori[f"token_ingresso_{n}"].shape[1:3] for n in GRIGLIE}
    for nome in GRIGLIE:
        s[f"forma_token_{nome}"] = np.array(forme[nome])
        s[f"forma_ingresso_{nome}"] = np.array(lotto[ingressi[nome]].shape[1:])
        gradiente = lotto[ingressi[nome]].grad[0].norm(dim=0).numpy()
        s[f"gradiente_ingresso_{nome}"] = gradiente
    for nome, valore in token_pdi.items():
        s[f"token_pdi_{nome}"] = np.array(valore)

    # Ingressi mostrati.
    regionale = lotto[KEY_FEATURES].detach()[0]
    for indice, canale in enumerate(layout.channels):
        if canale.group == GROUP_STATE and canale.source_variable == "t2m":
            s[f"ingresso_t2m_ritardo{canale.lag}"] = stats.denormalize(
                "t2m", regionale[indice].numpy()
            ).astype(np.float32)
    mostrati: dict[str, int] = {}
    for indice, canale in enumerate(layout.channels):
        mostrati.setdefault(f"{canale.group}|{canale.source_variable}", indice)
    s["mostrati_nomi"] = np.array(list(mostrati))
    s["mostrati"] = regionale[list(mostrati.values())][:, ::2, ::2].numpy().astype(np.float16)
    gruppi: dict[str, int] = {}
    for canale in layout.channels:
        gruppi[canale.group] = gruppi.get(canale.group, 0) + 1
    s["gruppi_nomi"], s["gruppi_canali"] = np.array(list(gruppi)), np.array(list(gruppi.values()))
    passi = config.windows.input_slots
    s["passi_ingresso"], s["passi_uscita"] = np.array(passi), np.array(config.windows.output_slots)
    lontano = lotto[KEY_ERA5_GLOBALE].detach()[0]
    s["globale_nomi"] = np.array(CAMPI_ERA5_GLOBALE)
    s["globale_ultimi"] = lontano[passi - 1 : len(CAMPI_ERA5_GLOBALE) * passi : passi].numpy()
    s["globale_riquadro"] = lontano[-3].numpy()
    vicino = lotto[KEY_INCA].detach()[0]
    variabili = list(config.features.inca_variabili)
    posto = variabili.index("t2m") * passi + passi - 1
    presente = vicino[len(variabili) * passi + posto].numpy() > 0
    s["inca_t2m_c"] = np.where(
        presente, denormalizza_inca("t2m", vicino[posto].numpy(), stats), np.nan
    )
    s["inca_quota"] = vicino[-2].numpy()
    s["inca_variabili"], s["inca_bersagli"] = np.array(variabili), np.array(bersagli_inca)

    # Miscelatore temporale: matrice dei pesi e maschera.
    for nome, valore in network.temporal_mixer.state_dict().items():
        s[f"mixer_{nome.replace('.', '_')}"] = np.squeeze(valore.numpy()).astype(np.float16)

    # Token delle tre griglie dopo ogni tappa.
    tappe = ["_ingresso", *[str(numero) for numero in range(len(network.blocks))]]
    for tappa in tappe:
        token = [r.valori[f"token{tappa}_{nome}"][0] for nome in GRIGLIE]
        for nome, valori in zip(GRIGLIE, token, strict=True):
            s[f"token{tappa}_{nome}"] = componenti_principali(valori)
            s[f"gradiente_token{tappa}_{nome}"] = r.norma_gradiente(f"token{tappa}_{nome}")
    prima = r.valori["patch"][0].permute(1, 2, 0)
    s["token_patch"] = componenti_principali(prima)
    s["stazioni_contributo"] = (r.valori["stazioni"][0] - prima).norm(dim=-1).numpy()
    s["gradiente_patch"] = r.gradienti["patch"][0].norm(dim=0).numpy()
    s["gradiente_mixer"] = r.gradienti["mixer"][0].norm(dim=0).numpy()
    for numero in range(len(network.blocks)):
        for ramo in ("locale", "globale", "ffn"):
            for nome in GRIGLIE:
                chiave = f"{ramo}{numero}_{nome}"
                s[f"norma_{chiave}"] = r.valori[chiave][0].norm(dim=-1).numpy()
                s[f"gradiente_{chiave}"] = r.norma_gradiente(chiave)

    # Attenzioni del token di PDI, regionale e a 1 km.
    inizio_inca = forme["regionale"][0] * forme["regionale"][1]
    indici = {
        "regionale": token_pdi["regionale"][0] * forme["regionale"][1] + token_pdi["regionale"][1],
        "inca": inizio_inca + token_pdi["inca"][0] * forme["inca"][1] + token_pdi["inca"][1],
    }
    for numero, blocco in enumerate(network.blocks):
        for posizione, nome in enumerate(("regionale", "inca")):
            pesi_finestra, riga, origine, uscita_locale = finestra_locale(
                blocco.local_branch, norme_dei_blocchi[numero][posizione], *token_pdi[nome]
            )
            vera = r.valori[f"locale{numero}_{nome}"][0][token_pdi[nome]]
            controlla(f"locale{numero}_{nome}", uscita_locale, vera)
            s[f"attenzione_locale{numero}_{nome}"] = pesi_finestra.astype(np.float32)
            s[f"attenzione_riga{numero}_{nome}"] = np.array(riga)
            s[f"attenzione_origine{numero}_{nome}"] = np.array(origine)
            pesi_chiavi, quante, uscita_globale = pesi_globali(
                blocco.global_branch, norme_dei_blocchi[numero], inca, globale, indici[nome]
            )
            vera = r.valori[f"globale{numero}_{nome}"][0][token_pdi[nome]]
            controlla(f"globale{numero}_{nome}", uscita_globale, vera)
            s[f"attenzione_globale{numero}_{nome}"] = pesi_chiavi.astype(np.float32)
    s["chiavi_per_sorgente"], s["vicini"] = np.array(quante), np.array(inca.vicini)
    s["attenzione_stazioni"] = pesi_stazioni(
        network.stazioni_puntuali, prima[None], stazioni.float(), *token_pdi["regionale"]
    )
    s["stazioni_geometria"] = stazioni[0, :, : network.stazioni_puntuali.geometria].numpy()
    s["stazioni_presenti"] = (
        stazioni[0, :, network.stazioni_puntuali.disponibilita :].amax(-1) > 0
    ).numpy()
    s["stazioni_forma"] = np.array(stazioni.shape[1:])
    s["stazioni_scale"] = network.stazioni_puntuali.log_scala.detach().exp().numpy()
    passo("attenzioni")

    # Uscite, e la previsione di una cella con la sua verita'.
    finale = previsione.detach()
    unita = float(stats.denormalize("t2m", np.float32(1)) - stats.denormalize("t2m", np.float32(0)))
    for variabile, componente in (
        ("t2m", "mean"),
        ("t2m", "log_var"),
        ("tp", "occurrence_logit"),
        ("tp", "amount"),
        ("sf", "fraction_logit"),
        ("tcc", "mean"),
        ("u10", "mean"),
        ("v10", "mean"),
    ):
        s[f"uscita_{variabile}_{componente}"] = uscite.select(finale, variabile, componente)[
            0, SCADENZA
        ].numpy()
    s["uscita_t2m_c"] = stats.denormalize("t2m", s["uscita_t2m_mean"])
    s["vero_t2m_c"] = stats.denormalize("t2m", bersagli["target_t2m"][0, SCADENZA].numpy())
    s["ancora_t2m_c"] = stats.denormalize("t2m", riferimenti["t2m"][0, SCADENZA].numpy())
    # La cella con l'errore mediano sulle 20 scadenze: ne' la migliore ne' la peggiore.
    scarti = uscite.select(finale, "t2m", "mean")[0] - bersagli["target_t2m"][0]
    errori = scarti.abs().mean(0)
    mediana = int((errori - errori.median()).abs().argmin())
    punto = (slice(None), mediana // errori.shape[1], mediana % errori.shape[1])
    media = uscite.select(finale, "t2m", "mean")[0][punto].numpy()
    s["cella_t2m_media"] = stats.denormalize("t2m", media)
    s["cella_t2m_sigma"] = unita * np.exp(
        0.5 * uscite.select(finale, "t2m", "log_var")[0][punto].numpy()
    )
    s["cella_t2m_vero"] = stats.denormalize("t2m", bersagli["target_t2m"][0][punto].numpy())
    ancora = lotto[chiave_inca("ancora", "t2m")][0]
    km = blocco_innesto(uscita.fine.detach(), bersagli_inca, len(ancora), "t2m", "mean")[0] + ancora
    vero = lotto[chiave_inca("bersaglio", "t2m")][0]
    maschera = lotto[chiave_inca("maschera", "t2m")][0, SCADENZA].numpy() > 0
    s["inca_uscita_t2m_c"] = denormalizza_inca("t2m", km[SCADENZA].numpy(), stats)
    s["inca_vero_t2m_c"] = np.where(
        maschera, denormalizza_inca("t2m", vero[SCADENZA].numpy(), stats), np.nan
    )
    s["uscita_canali_regionale"] = np.array(uscite.total_channels)
    s["uscita_canali_inca"] = np.array(uscita.fine.shape[1])
    s["scadenza_ore"] = np.array(6 * (SCADENZA + 1))

    # Lo store INCA va da sud a nord: si salva tutto col nord in alto.
    alto_token = forme["inca"][0]
    for chiave in list(s):
        mappa_inca = (
            chiave.endswith("_inca") and s[chiave].ndim >= 2 and not chiave.startswith("attenzione")
        ) or chiave in ("inca_t2m_c", "inca_quota", "inca_uscita_t2m_c", "inca_vero_t2m_c")
        if mappa_inca:
            s[chiave] = np.ascontiguousarray(s[chiave][::-1])
    s["pixel_pdi"][0] = lat.shape[0] - 1 - s["pixel_pdi"][0]
    s["inca_nord_in_alto"] = np.array("mappe si; pesi d'attenzione no")
    s["inca_righe_token"] = np.array(alto_token)

    nomi, conteggi, forme_pesi, gradienti = [], [], [], []
    for nome, parametro in network.named_parameters():
        nomi.append(nome)
        conteggi.append(parametro.numel())
        forme_pesi.append("x".join(map(str, parametro.shape)))
        gradienti.append(0.0 if parametro.grad is None else float(parametro.grad.norm()))
    s["parametri_nomi"], s["parametri_conteggi"] = np.array(nomi), np.array(conteggi)
    s["parametri_forme"], s["parametri_gradienti"] = np.array(forme_pesi), np.array(gradienti)
    s["norma_gradiente"] = np.array(math.sqrt(sum(g * g for g in gradienti)))
    s["taglio_gradiente"] = np.array(config.training.grad_clip_norm)
    matrice = network.blocks[3].ffn.gate.weight.grad
    s["muon_prima"] = torch.linalg.svdvals(matrice / matrice.norm()).numpy()
    s["muon_dopo"] = torch.linalg.svdvals(ortogonalizza(matrice)).numpy()

    destinazione.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destinazione, **s)
    passo(
        f"salvata {destinazione.name}: {len(s)} voci, {sum(conteggi):,} parametri, "
        f"|g| {float(s['norma_gradiente']):.3f}, chiavi {quante}, token di PDI {token_pdi}"
    )
    print(dict(zip(componenti, np.round(s["perdita_valori"], 4).tolist(), strict=True)))


if __name__ == "__main__":
    main()
