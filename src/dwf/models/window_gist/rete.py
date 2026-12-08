"""WindowGist: attenzione locale a finestre spostate piu' un riassunto globale compresso."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from dwf.data.features import STAZIONE_DESCRITTORI, STAZIONE_GEOMETRIA, InputLayout
from dwf.models.heads import OutputLayout
from dwf.models.window_gist.attenzione import HybridAttentionBlock
from dwf.models.window_gist.griglia_globale import GlobaleSpec, GrigliaGlobale, blocco_condiviso
from dwf.models.window_gist.inca_integrata import IncaIntegrata
from dwf.models.window_gist.innesto import Innesto, InnestoSpec, UsciteInnesto
from dwf.models.window_gist.layers import ConditionedRMSNorm


@dataclass(frozen=True, slots=True)
class WindowGistSpec:
    """Structural parameters for the isotropic WindowGist network."""

    in_channels: int
    token_channels: int = 192
    patch: int = 4
    blocks: int = 4
    heads: int = 4
    window: int = 8
    dropout: float = 0.0
    drop_path: float = 0.0
    temporal_mixer: bool = False
    post_refinement: bool = False
    attention_sink: bool = False
    layer_scale_init: float = 0.0
    variable_embedding: bool = False
    gated_attention: bool = False
    exclusive_attention: bool = False
    dense_mixing: bool = False
    # Lunghezza del token di una stazione puntuale (`n_caratteristiche_stazione`); 0 = nessuna.
    stazioni_caratteristiche: int = 0

    def __post_init__(self) -> None:
        if self.in_channels < 1:
            raise ValueError("in_channels must be positive")
        if self.token_channels < 1:
            raise ValueError("token_channels must be positive")
        if self.patch < 2 or self.patch & (self.patch - 1):
            raise ValueError("patch must be a power of two >= 2")
        if self.heads < 1:
            raise ValueError("heads must be positive")
        if self.token_channels % self.heads:
            raise ValueError("token_channels must be divisible by heads")
        if self.window < 1 or self.window % 2:
            raise ValueError("window must be positive and even")
        if self.blocks < 1:
            raise ValueError("blocks must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if not 0.0 <= self.drop_path < 1.0:
            raise ValueError("drop_path must be in [0, 1)")
        if self.layer_scale_init < 0.0:
            raise ValueError("layer_scale_init must not be negative")
        if self.stazioni_caratteristiche < 0:
            raise ValueError("stazioni_caratteristiche must not be negative")


class _VariableEmbedding(nn.Module):
    """Incorporamento per variabile alla Stormer (arXiv:2312.03876), in forma economica.

    Ogni gruppo di canali della stessa variabile ha la propria proiezione patch x patch; un
    token per gruppo viene poi aggregato con un'attenzione a query appresa, per testa. Le
    proiezioni separate costano quanto l'unico patch embedding che sostituiscono; le chiavi
    hanno 16 dimensioni per testa perche' attendere 45 gruppi su 6.666 posizioni con chiavi
    piene costerebbe molte volte un blocco di attenzione.
    """

    def __init__(self, layout: InputLayout, channels: int, patch: int, heads: int) -> None:
        super().__init__()
        groups: dict[tuple[str, str], list[int]] = {}
        for index, channel in enumerate(layout.channels):
            groups.setdefault((channel.group, channel.source_variable), []).append(index)
        self.heads = heads
        self.key_dim = 16
        self.embeddings = nn.ModuleList(
            nn.Conv2d(len(indices), channels, kernel_size=patch, stride=patch)
            for indices in groups.values()
        )
        for number, indices in enumerate(groups.values()):
            self.register_buffer(f"indices_{number}", torch.tensor(indices), persistent=False)
        self.identity = nn.Parameter(torch.zeros(len(groups), channels))
        self.key = nn.Linear(channels, heads * self.key_dim, bias=False)
        self.query = nn.Parameter(torch.zeros(heads, self.key_dim))
        self.output = nn.Linear(channels, channels)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        tokens = torch.stack(
            [
                embedding(features.index_select(1, getattr(self, f"indices_{number}")))
                for number, embedding in enumerate(self.embeddings)
            ],
            dim=-1,
        ).permute(0, 2, 3, 4, 1) + self.identity
        batch, height, width, groups, channels = tokens.shape
        keys = self.key(tokens).view(batch, height, width, groups, self.heads, self.key_dim)
        weights = torch.einsum("bhwgnk,nk->bhwng", keys, self.query) / self.key_dim**0.5
        values = tokens.view(batch, height, width, groups, self.heads, channels // self.heads)
        mixed = torch.einsum("bhwng,bhwgnc->bhwnc", weights.softmax(dim=-1), values)
        return self.output(mixed.reshape(batch, height, width, channels))


class _TemporalMixer(nn.Module):
    def __init__(self, layout: InputLayout) -> None:
        super().__init__()
        channels = layout.channels
        mask = torch.zeros(len(channels), len(channels))
        for output_index, output_channel in enumerate(channels):
            for input_index, input_channel in enumerate(channels):
                same_group = output_channel.group == input_channel.group
                same_source = output_channel.source_variable == input_channel.source_variable
                temporal = output_channel.lag >= 0 and input_channel.lag >= 0
                if same_group and (same_source or temporal):
                    mask[output_index, input_index] = 1.0
        self.projection = nn.Conv2d(len(channels), len(channels), kernel_size=1, bias=False)
        self.register_buffer("mixing_mask", mask[:, :, None, None])
        nn.init.zeros_(self.projection.weight)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        weight = self.projection.weight * self.mixing_mask
        return features + F.conv2d(features, weight)


class _DenseMixing(nn.Module):
    """Ingresso di ogni blocco come media pesata, per token, degli stati precedenti.

    MUDD (MUDDFormer, 2025; usato in Limite 1B): i pesi dipendono dallo stato corrente;
    all'inizio valgono 1 sull'ultimo stato e 0 sugli altri, cioe' la rete di partenza.
    """

    def __init__(self, channels: int, blocks: int, inner: int = 32) -> None:
        super().__init__()
        self.inner = nn.Linear(channels, inner, bias=False)
        # Riga `index` = pesi per l'ingresso del blocco `index` sugli stati 0..index.
        self.weights = nn.Parameter(torch.zeros(blocks, blocks, inner))
        self.bias = nn.Parameter(torch.eye(blocks))

    def forward(self, history: list[torch.Tensor], index: int) -> torch.Tensor:
        current = history[-1]
        hidden = F.gelu(self.inner(F.rms_norm(current, (current.shape[-1],))))
        count = len(history)
        mixing = F.linear(hidden, self.weights[index, :count]) + self.bias[index, :count]
        mixed = mixing[..., 0:1] * history[0]
        for position in range(1, count):
            mixed = mixed + mixing[..., position : position + 1] * history[position]
        return mixed


class _StazioniPuntuali(nn.Module):
    """Stazioni come token: ogni patch le guarda con un'attenzione che decade con la distanza.

    Posizione e quota esatte stanno nel token, piu' stazioni nella stessa cella restano distinte
    e una stazione senza dati nella finestra non conta. La chiave nulla lascia a un patch la
    scelta di non guardare nessuna stazione; l'uscita parte da zero, quindi all'inizio la rete e'
    quella senza stazioni. Il token comincia con `STAZIONE_GEOMETRIA` (riga e colonna in celle,
    coseno della latitudine) e finisce con le disponibilita' dei suoi slot.
    """

    def __init__(self, caratteristiche: int, channels: int, heads: int, patch: int) -> None:
        super().__init__()
        geometria = len(STAZIONE_GEOMETRIA)
        valori = caratteristiche - geometria - len(STAZIONE_DESCRITTORI)
        if valori <= 0 or valori % 4:
            raise ValueError(f"Token di stazione di {caratteristiche} non valido")
        self.geometria = geometria
        self.disponibilita = caratteristiche - valori // 2
        self.heads = heads
        self.patch = patch
        self.embed = nn.Sequential(
            nn.Linear(caratteristiche - geometria, channels),
            nn.GELU(),
            nn.Linear(channels, channels),
        )
        self.query = nn.Linear(channels, channels, bias=False)
        self.key_value = nn.Linear(channels, 2 * channels, bias=False)
        # Scala della distanza per testa, in celle: da 1 a ~11 (da ~28 a ~300 km a 0,25 gradi).
        self.log_scala = nn.Parameter(
            torch.arange(heads, dtype=torch.float32) * 0.5 * math.log(2.0)
        )
        self.logit_nullo = nn.Parameter(torch.zeros(heads))
        self.output = nn.Linear(channels, channels)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, tokens: torch.Tensor, stazioni: torch.Tensor) -> torch.Tensor:
        batch, righe, colonne, canali = tokens.shape
        n_stazioni = stazioni.shape[1]
        dimensione = canali // self.heads
        presenti = stazioni[..., self.disponibilita :].amax(dim=-1) > 0
        chiavi, valori = self.key_value(self.embed(stazioni[..., self.geometria :])).chunk(2, -1)
        query = self.query(F.rms_norm(tokens, (canali,))).view(
            batch, righe * colonne, self.heads, dimensione
        )
        chiavi = chiavi.view(batch, n_stazioni, self.heads, dimensione)
        valori = valori.view(batch, n_stazioni, self.heads, dimensione)
        logits = torch.einsum("bphd,bnhd->bhpn", query, chiavi) / dimensione**0.5

        centro = (self.patch - 1) / 2
        centri_righe = torch.arange(righe, device=tokens.device) * self.patch + centro
        centri_colonne = torch.arange(colonne, device=tokens.device) * self.patch + centro
        scarto_righe = centri_righe[None, :, None] - stazioni[:, None, :, 0]
        scarto_colonne = (centri_colonne[None, :, None] - stazioni[:, None, :, 1]) * stazioni[
            :, None, :, 2
        ]
        distanza2 = (scarto_righe[:, :, None] ** 2 + scarto_colonne[:, None] ** 2).view(
            batch, 1, righe * colonne, n_stazioni
        )
        scala2 = torch.exp(2.0 * self.log_scala).view(1, self.heads, 1, 1)
        logits = (logits - distanza2 / (2.0 * scala2)).masked_fill(
            ~presenti[:, None, None, :], float("-inf")
        )
        nullo = self.logit_nullo.view(1, self.heads, 1, 1).expand(
            batch, self.heads, righe * colonne, 1
        )
        pesi = torch.cat([logits, nullo], dim=-1).softmax(dim=-1)[..., :-1]
        uscita = torch.einsum("bhpn,bnhd->bphd", pesi, valori).reshape(
            batch, righe, colonne, canali
        )
        return tokens + self.output(uscita)


class WindowGistNet(nn.Module):
    """Patch-token transformer with no resolution changes or cross-scale skip paths.

    With `innesto` (and `geometria_innesto` = righe e colonne dei pixel INCA sulla griglia, in
    celle, e coseno della latitudine) a second token grid over the INCA box runs alongside the
    coarse one (`dwf.models.window_gist.innesto`): `forward` then needs `inca` and returns
    `UsciteInnesto` if the fine grid has outputs. With `innesto.integrato` the fine tokens go
    through the same blocks instead (`dwf.models.window_gist.inca_integrata`). With `globale`
    (and `geometria_globale` = righe e colonne delle celle ERA5 globali sulla griglia, in celle)
    the 2-degree global fields are a third token grid in the same blocks
    (`dwf.models.window_gist.griglia_globale`): `forward` then needs `globale`.
    """

    def __init__(
        self,
        spec: WindowGistSpec,
        layout: OutputLayout,
        input_layout: InputLayout | None = None,
        *,
        innesto: InnestoSpec | None = None,
        geometria_innesto: tuple[np.ndarray, np.ndarray, float] | None = None,
        globale: GlobaleSpec | None = None,
        geometria_globale: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.layout = layout
        if (innesto is None) != (geometria_innesto is None):
            raise ValueError("innesto e geometria_innesto vanno dati insieme")
        if (globale is None) != (geometria_globale is None):
            raise ValueError("globale e geometria_globale vanno dati insieme")
        if globale is not None and innesto is not None and not innesto.integrato:
            raise ValueError("La griglia globale vuole INCA integrata o nessun INCA")
        if globale is not None and spec.dense_mixing:
            raise ValueError("La griglia globale non e' implementata con dense_mixing")
        if spec.temporal_mixer and input_layout is None:
            raise ValueError("input_layout is required when temporal_mixer is enabled")
        self.temporal_mixer = (
            _TemporalMixer(input_layout) if spec.temporal_mixer and input_layout else None
        )
        self.patch_embed = nn.Conv2d(
            spec.in_channels,
            spec.token_channels,
            kernel_size=spec.patch,
            stride=spec.patch,
        )
        if spec.variable_embedding and input_layout is None:
            raise ValueError("input_layout is required when variable_embedding is enabled")
        self.variable_embedding = (
            _VariableEmbedding(input_layout, spec.token_channels, spec.patch, spec.heads)
            if spec.variable_embedding and input_layout
            else None
        )
        if self.variable_embedding is not None:
            self.patch_embed = None
        self.stazioni_puntuali = (
            _StazioniPuntuali(
                spec.stazioni_caratteristiche, spec.token_channels, spec.heads, spec.patch
            )
            if spec.stazioni_caratteristiche
            else None
        )
        self.blocks = nn.ModuleList(
            HybridAttentionBlock(
                spec.token_channels,
                spec.heads,
                shift=0 if index % 2 == 0 else spec.window // 2,
                window=spec.window,
                compression=4,
                dropout=spec.dropout,
                drop_path=spec.drop_path,
                attention_sink=spec.attention_sink,
                layer_scale_init=spec.layer_scale_init,
                gated_attention=spec.gated_attention,
                exclusive_attention=spec.exclusive_attention,
            )
            for index in range(spec.blocks)
        )
        self.dense_mixing = (
            _DenseMixing(spec.token_channels, spec.blocks) if spec.dense_mixing else None
        )
        self.output_norm = ConditionedRMSNorm(spec.token_channels)
        self.head = nn.Conv2d(
            spec.token_channels,
            layout.total_channels * spec.patch * spec.patch,
            kernel_size=1,
        )
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.post_refinement = None
        if spec.post_refinement:
            self.post_refinement = nn.Conv2d(
                layout.total_channels, layout.total_channels, kernel_size=3, padding=1
            )
            nn.init.zeros_(self.post_refinement.weight)
            nn.init.zeros_(self.post_refinement.bias)
        # Dopo la griglia grossa: con lo stesso seme i suoi moduli nascono identici a senza innesto.
        self.innesto: Innesto | IncaIntegrata | None = None
        if innesto is not None and geometria_innesto is not None and innesto.integrato:
            if self.dense_mixing is not None:
                raise ValueError("INCA integrata non e' implementata con dense_mixing")
            righe, colonne, _ = geometria_innesto
            self.innesto = IncaIntegrata(
                innesto,
                canali=spec.token_channels,
                patch_grosso=spec.patch,
                compressione=self.blocks[0].global_branch.compression,
                righe=np.asarray(righe),
                colonne=np.asarray(colonne),
            )
        elif innesto is not None and geometria_innesto is not None:
            righe, colonne, coseno = geometria_innesto
            self.innesto = Innesto(
                innesto,
                canali_grossi=spec.token_channels,
                patch_grosso=spec.patch,
                blocchi=spec.blocks,
                righe=np.asarray(righe),
                colonne=np.asarray(colonne),
                coseno=float(coseno),
            )
        # Dopo INCA: con lo stesso seme le griglie grossa e fine nascono identiche a senza.
        self.griglia_globale: GrigliaGlobale | None = None
        if globale is not None and geometria_globale is not None:
            righe, colonne = geometria_globale
            self.griglia_globale = GrigliaGlobale(
                globale,
                canali=spec.token_channels,
                patch_grosso=spec.patch,
                righe=np.asarray(righe),
                colonne=np.asarray(colonne),
            )

    @property
    def n_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def forward(
        self,
        features: torch.Tensor,
        stazioni: torch.Tensor | None = None,
        *,
        inca: torch.Tensor | None = None,
        globale: torch.Tensor | None = None,
    ) -> torch.Tensor | UsciteInnesto:
        if features.ndim != 4:
            raise ValueError(
                f"Expected input (B, C, H, W), received shape {tuple(features.shape)}"
            )
        if features.shape[1] != self.spec.in_channels:
            raise ValueError(
                f"Input has {features.shape[1]} channels, network expects "
                f"{self.spec.in_channels}"
            )
        if (stazioni is None) != (self.stazioni_puntuali is None):
            raise ValueError(
                "La rete usa le stazioni puntuali e non le ha ricevute"
                if stazioni is None
                else "La rete non usa stazioni puntuali e le ha ricevute"
            )
        if stazioni is not None and stazioni.shape[-1] != self.spec.stazioni_caratteristiche:
            raise ValueError(
                f"Token di stazione di {stazioni.shape[-1]}, la rete ne attende "
                f"{self.spec.stazioni_caratteristiche}"
            )
        if (inca is None) != (self.innesto is None):
            raise ValueError(
                "La rete ha l'innesto INCA e non ne ha ricevuto l'ingresso"
                if inca is None
                else "La rete non ha l'innesto INCA e ne ha ricevuto l'ingresso"
            )
        if (globale is None) != (self.griglia_globale is None):
            raise ValueError(
                "La rete ha la griglia ERA5 globale e non ne ha ricevuto l'ingresso"
                if globale is None
                else "La rete non ha la griglia ERA5 globale e ne ha ricevuto l'ingresso"
            )
        if self.temporal_mixer is not None:
            features = self.temporal_mixer(features)

        height, width = features.shape[-2:]
        pad_height = (self.spec.patch - height % self.spec.patch) % self.spec.patch
        pad_width = (self.spec.patch - width % self.spec.patch) % self.spec.patch
        if pad_height or pad_width:
            features = F.pad(features, (0, pad_width, 0, pad_height))

        tokens = (
            self.variable_embedding(features)
            if self.variable_embedding is not None
            else self.patch_embed(features).permute(0, 2, 3, 1)
        )
        if self.stazioni_puntuali is not None:
            tokens = self.stazioni_puntuali(tokens, stazioni.to(tokens.dtype))
        fini = None
        if self.innesto is not None and inca is not None:
            fini = self.innesto.incorpora(inca.to(tokens.dtype))
        lontani = None
        if self.griglia_globale is not None and globale is not None:
            lontani = self.griglia_globale.incorpora(globale.to(tokens.dtype))
        history = [tokens]
        for index, block in enumerate(self.blocks):
            if self.dense_mixing is not None and index > 0:
                tokens = self.dense_mixing(history, index)
            if lontani is not None:
                tokens, fini, lontani = blocco_condiviso(
                    block,
                    tokens,
                    inca=self.innesto if isinstance(self.innesto, IncaIntegrata) else None,
                    fini=fini,
                    globale=self.griglia_globale,
                    lontani=lontani,
                )
            elif isinstance(self.innesto, IncaIntegrata) and fini is not None:
                tokens, fini = self.innesto.blocco(block, tokens, fini)
            else:
                tokens = block(tokens)
                if isinstance(self.innesto, Innesto) and fini is not None:
                    tokens, fini = self.innesto.scambia(index, tokens, fini)
            history.append(tokens)
        tokens = self.output_norm(tokens).permute(0, 3, 1, 2)
        output = F.pixel_shuffle(self.head(tokens), self.spec.patch)
        if self.post_refinement is not None:
            output = output + self.post_refinement(output)
        output = output[..., :height, :width]
        if isinstance(self.innesto, IncaIntegrata) and fini is not None:
            if self.innesto.testa is not None:
                return UsciteInnesto(output, self.innesto.uscita(fini, self.output_norm))
        elif self.innesto is not None and fini is not None and self.innesto.testa is not None:
            return UsciteInnesto(output, self.innesto.uscita(fini))
        return output


__all__ = ["WindowGistNet", "WindowGistSpec"]
