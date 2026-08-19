"""Rete rivale con nucleo globale e denso, alternativa allo scheletro a U.

Architettura scritta da zero, senza pesi preaddestrati.

**Perche' esiste.** Il campo recettivo *efficace* della rete convoluzionale e' stato
misurato sul modello addestrato derivando l'uscita in un punto rispetto all'ingresso:
il 50% dell'influenza su una previsione arriva da un raggio di appena 130 km, il 90% da
2189 km. Una struttura sinottica alle medie latitudini viaggia fra i 500 e i 1000 km al
giorno, quindi a tre giorni l'informazione che conta parte da 1500-3000 km di distanza.
Una convoluzione puo' in teoria arrivarci impilando strati, ma i pesi che ha imparato
dicono che di fatto decide guardando vicino. Questa rete mette il ragionamento
principale dove serve: su una griglia grossolana dove ogni posizione vede **tutte** le
altre in una sola operazione.

**Come tiene basso il costo.** L'attenzione globale su tutti i pixel sarebbe quadratica
in 261x401, cioe' impensabile. Qui l'attenzione lavora su token ottenuti riducendo di
un fattore ``patch`` per lato: il dominio intero diventa 33x51 token, e il costo torna
trattabile. Il dettaglio fine non passa dal nucleo globale ma da una scorciatoia
convolutiva a piena risoluzione, che e' il posto giusto per il dettaglio locale.

**Perche' non dipende dalla dimensione dell'ingresso.** Oggi si addestra sul dominio
intero, ma nessun peso dipende dal *numero* di token, e questo va conservato: e' cio' che
permette di ritagliare per fare esperimenti rapidi e prevedere comunque su 261x401.
L'attenzione non ne dipende per costruzione; la posizione e' iniettata con una
convoluzione depthwise invece che con una tabella di posizioni assolute, che sarebbe
legata a una dimensione fissa.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn

from dwf.models.blocks import conv3x3, crop_padding, group_count, pad_to_multiple
from dwf.models.heads import OutputLayout


@dataclass(frozen=True, slots=True)
class GlobalNetworkSpec:
    """Iperparametri strutturali della rete a nucleo globale."""

    in_channels: int
    base_channels: int = 48
    # Riduzione per lato prima del nucleo globale. Il costo dell'attenzione scala con
    # il quadrato del numero di token, quindi con il quarto inverso di questo valore:
    # portarlo da 8 a 4 costa sedici volte tanto.
    patch: int = 8
    embed_channels: int = 192
    blocks: int = 4
    heads: int = 4
    mlp_ratio: float = 2.0
    dropout: float = 0.0
    # Logit appreso aggiunto al denominatore del softmax dell'attenzione (attention sink,
    # DeepSeek-V4): permette a una testa di non attendere quasi nulla invece di essere
    # costretta a distribuire tutto il peso fra i token disponibili.
    attention_sink: bool = False
    # Probabilita' di scartare un intero ramo residuo dei blocchi globali durante
    # l'addestramento (profondita' stocastica, Huang et al. 2016). A 0 la rete e'
    # identica a prima. Serve come regolarizzazione dove il rapporto fra parametri e
    # giorni indipendenti e' il limite dominante, e in piu' fa *scendere* il tempo per
    # passo perche' il ramo scartato non viene calcolato.
    drop_path: float = 0.0
    # Valore iniziale del vettore per canale che scala l'uscita di ogni ramo residuo
    # (LayerScale, CaiT, arXiv:2103.17239). A 0 il vettore non esiste e non ci sono
    # parametri in piu'; un valore tipico e' 1e-4.
    layer_scale_init: float = 0.0
    # Riduzione ulteriore dei token per il ramo a contesto compresso (HCA). Con 0 il ramo
    # non esiste. Con 4, a patch 8, i 33x51 token del dominio diventano 9x13: un contesto
    # quasi globale a un sedicesimo del costo di attenzione.
    hca_pool: int = 0
    hca_blocks: int = 1

    def __post_init__(self) -> None:
        if self.in_channels < 1:
            raise ValueError(f"in_channels deve essere positivo: {self.in_channels}")
        if self.patch < 2 or self.patch & (self.patch - 1):
            raise ValueError(f"patch deve essere una potenza di due >= 2: {self.patch}")
        if self.embed_channels % self.heads:
            raise ValueError(
                f"embed_channels ({self.embed_channels}) deve essere divisibile per "
                f"heads ({self.heads})"
            )
        if self.blocks < 1:
            raise ValueError(f"blocks deve essere positivo: {self.blocks}")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout fuori range [0, 1): {self.dropout}")
        if not 0.0 <= self.drop_path < 1.0:
            raise ValueError(f"drop_path fuori range [0, 1): {self.drop_path}")
        if self.layer_scale_init < 0.0:
            raise ValueError(
                f"layer_scale_init non puo' essere negativo: {self.layer_scale_init}"
            )
        if self.hca_pool < 0 or self.hca_pool == 1:
            raise ValueError(
                f"hca_pool deve essere 0 (ramo assente) o almeno 2: {self.hca_pool}"
            )
        if self.hca_pool and self.hca_blocks < 1:
            raise ValueError(
                f"con hca_pool {self.hca_pool} servono almeno 1 blocco: {self.hca_blocks}"
            )

    @property
    def size_multiple(self) -> int:
        return self.patch


class GlobalBlock(nn.Module):
    """Attenzione su tutti i token piu' un percorso denso sui canali.

    L'attenzione decide *da dove* prendere informazione, il percorso denso decide *cosa*
    farne. Sono le due operazioni che una convoluzione non fa: la prima perche' i suoi
    pesi non dipendono dal contenuto, la seconda perche' i suoi canali si mescolano solo
    entro un intorno.

    I due rami residui (attenzione e percorso denso) possono essere scalati per canale
    (LayerScale) e scartati per intero durante l'addestramento (profondita' stocastica).
    L'ordine e' ramo -> LayerScale -> DropPath -> somma residua. L'iniezione di posizione
    resta fuori da entrambi: non e' un ramo che elabora informazione ma il modo in cui la
    posizione entra nei token, e scartarla renderebbe l'attenzione cieca all'ordine.
    """

    def __init__(
        self,
        channels: int,
        heads: int,
        mlp_ratio: float,
        dropout: float,
        attention_sink: bool = False,
        drop_path: float = 0.0,
        layer_scale_init: float = 0.0,
    ) -> None:
        super().__init__()
        # Posizione iniettata da una convoluzione invece che da una tabella assoluta:
        # una tabella sarebbe legata al numero di token visto in addestramento, e la
        # rete non potrebbe piu' essere applicata al dominio intero.
        self.position = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.norm_attention = nn.LayerNorm(channels)
        self.attention = nn.MultiheadAttention(
            channels, heads, dropout=dropout, batch_first=True
        )
        # Il sink e' un token in piu' fra le chiavi e i valori, non fra le query: assorbe
        # peso di attenzione senza produrre una posizione d'uscita. Con il sink una testa
        # che non ha nulla da dire su un token puo' lasciarlo quasi invariato, mentre il
        # softmax da solo la obbliga a scegliere fra i token esistenti. Rispetto al logit
        # scalare di DeepSeek-V4 questa versione ha anche un valore appreso, cioe' e' un
        # po' piu' libera: la differenza e' dichiarata perche' non e' la stessa cosa.
        self.sink = nn.Parameter(torch.zeros(1, 1, channels)) if attention_sink else None

        self.norm_dense = nn.LayerNorm(channels)
        nascosti = int(channels * mlp_ratio)
        self.dense = nn.Sequential(
            nn.Linear(channels, nascosti),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(nascosti, channels),
        )

        self.drop_path = float(drop_path)
        # LayerScale e' la generalizzazione per canale di una scelta gia' presa e
        # motivata in questo repository: `GlobalContextNet.output_conv` e
        # `GlobalContextNet.hca_merge` sono entrambi inizializzati a zero
        # (`_initialize_output_bias` e il ramo `if spec.hca_pool`) proprio perche' un
        # contributo nuovo debba guadagnarsi il suo peso invece di partire pieno. Qui la
        # stessa idea diventa un vettore per canale, cosi' ogni canale di ogni ramo
        # residuo cresce alla velocita' che gli serve.
        if layer_scale_init > 0.0:
            self.layer_scale_attention = nn.Parameter(
                torch.full((channels,), float(layer_scale_init))
            )
            self.layer_scale_dense = nn.Parameter(
                torch.full((channels,), float(layer_scale_init))
            )
        else:
            self.register_parameter("layer_scale_attention", None)
            self.register_parameter("layer_scale_dense", None)

    def _residuo(
        self,
        token: torch.Tensor,
        calcola_ramo: Callable[[torch.Tensor], torch.Tensor],
        scala: nn.Parameter | None,
    ) -> torch.Tensor:
        """Somma al residuo il ramo, eventualmente scalato e stocasticamente scartato.

        Il ramo arriva come funzione e non come tensore gia' calcolato perche' con lotto
        1 - il caso reale di questo progetto - un ramo scartato non deve essere calcolato
        affatto: e' da qui che viene il risparmio di tempo per passo, che la versione con
        maschera moltiplicativa non ottiene. Con lotto maggiore di 1 la scorciatoia non
        vale (i campioni scartati sono in generale un sottoinsieme), quindi si usa la
        maschera per campione, che e' la semantica corretta del caso generale.
        """
        if self.training and self.drop_path > 0.0:
            sopravvivenza = 1.0 - self.drop_path
            lotto = token.shape[0]
            if lotto == 1:
                if torch.rand((), device=token.device).item() < self.drop_path:
                    return token
                ramo = calcola_ramo(token)
                if scala is not None:
                    ramo = ramo * scala
                return token + ramo / sopravvivenza
            ramo = calcola_ramo(token)
            if scala is not None:
                ramo = ramo * scala
            forma = (lotto,) + (1,) * (token.ndim - 1)
            maschera = (
                torch.rand(forma, device=token.device, dtype=token.dtype)
                >= self.drop_path
            ).to(token.dtype)
            return token + ramo * maschera / sopravvivenza

        ramo = calcola_ramo(token)
        if scala is not None:
            ramo = ramo * scala
        return token + ramo

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        features = features + self.position(features)

        lotto, canali, altezza, larghezza = features.shape
        token = features.flatten(2).transpose(1, 2)

        def attenzione(ingresso: torch.Tensor) -> torch.Tensor:
            normalizzati = self.norm_attention(ingresso)
            chiavi = normalizzati
            if self.sink is not None:
                chiavi = torch.cat(
                    [self.sink.expand(ingresso.shape[0], -1, -1), normalizzati], dim=1
                )
            attesi, _ = self.attention(normalizzati, chiavi, chiavi, need_weights=False)
            return attesi

        token = self._residuo(token, attenzione, self.layer_scale_attention)
        token = self._residuo(
            token, lambda ingresso: self.dense(self.norm_dense(ingresso)),
            self.layer_scale_dense,
        )

        return token.transpose(1, 2).reshape(lotto, canali, altezza, larghezza)


class GlobalContextNet(nn.Module):
    """Scorciatoia convolutiva locale piu' nucleo globale su griglia grossolana.

    L'uscita e' un unico tensore ``(B, C, H, W)`` con lo stesso significato dei canali
    della rete a U: le due sono quindi confrontabili a parita' di tutto il resto.
    """

    def __init__(self, spec: GlobalNetworkSpec, layout: OutputLayout) -> None:
        super().__init__()
        self.spec = spec
        self.layout = layout

        self.stem = conv3x3(spec.in_channels, spec.base_channels)
        self.stem_norm = nn.GroupNorm(group_count(spec.base_channels), spec.base_channels)

        self.to_tokens = nn.Conv2d(
            spec.base_channels, spec.embed_channels, spec.patch, stride=spec.patch
        )
        self.blocks = nn.ModuleList(
            GlobalBlock(
                spec.embed_channels, spec.heads, spec.mlp_ratio, spec.dropout,
                spec.attention_sink, spec.drop_path, spec.layer_scale_init,
            )
            for _ in range(spec.blocks)
        )
        if spec.hca_pool:
            self.hca = nn.ModuleList(
                GlobalBlock(
                    spec.embed_channels, spec.heads, spec.mlp_ratio, spec.dropout,
                    spec.attention_sink, spec.drop_path, spec.layer_scale_init,
                )
                for _ in range(spec.hca_blocks)
            )
            # Iniezione a zero: all'inizio il ramo compresso non esiste, e la rete parte
            # esattamente dove partiva prima. Cosi' il ramo deve guadagnarsi il suo peso,
            # e un eventuale peggioramento non e' un artefatto dell'inizializzazione.
            self.hca_merge = nn.Conv2d(spec.embed_channels, spec.embed_channels, 1)
            nn.init.zeros_(self.hca_merge.weight)
            nn.init.zeros_(self.hca_merge.bias)
        else:
            self.hca = None
            self.hca_merge = None
        self.token_norm = nn.LayerNorm(spec.embed_channels)
        self.from_tokens = nn.Conv2d(spec.embed_channels, spec.base_channels, 1)

        self.merge = conv3x3(2 * spec.base_channels, spec.base_channels)
        self.output_norm = nn.GroupNorm(group_count(spec.base_channels), spec.base_channels)
        self.output_conv = nn.Conv2d(spec.base_channels, layout.total_channels, kernel_size=1)
        self._initialize_output_bias()

    def _initialize_output_bias(self) -> None:
        """Uscita iniziale neutra, come nella rete a U, perche' il confronto sia equo.

        Se una delle due partisse da rumore e l'altra da una previsione piatta, la
        differenza misurata comprenderebbe anche il punto di partenza.
        """
        nn.init.zeros_(self.output_conv.weight)
        nn.init.zeros_(self.output_conv.bias)

    @property
    def n_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def _contesto_compresso(self, token: torch.Tensor) -> torch.Tensor:
        """Aggiunge ai token il risultato dell'attenzione su token molto piu' grossi.

        E' l'idea di HCA separata dal suo nome: lo stesso raggruppamento delle chiavi, ma
        con attenzione **densa** sull'insieme compresso, quindi senza sparsita', senza
        indexer e senza kernel dedicati. Il ramo aggiunge contesto quasi globale a un
        costo che scala con la quarta potenza inversa della riduzione, e viene applicato
        prima dei blocchi fini perche' serve che siano loro a usarlo.
        """
        if self.hca is None or self.hca_merge is None:
            return token

        altezza, larghezza = token.shape[-2:]
        # Un ritaglio piccolo puo' avere meno token del fattore di riduzione: in quel caso
        # si comprime quanto si puo', invece di fallire su una dimensione di nucleo.
        riduzione = max(2, min(self.spec.hca_pool, altezza, larghezza))
        compressi = nn.functional.avg_pool2d(token, riduzione, ceil_mode=True)
        for blocco in self.hca:
            compressi = blocco(compressi)
        riportati = nn.functional.interpolate(
            compressi, size=(altezza, larghezza), mode="bilinear", align_corners=False
        )
        return token + self.hca_merge(riportati)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 4:
            raise ValueError(
                f"Atteso un input (B, C, H, W), ricevuta forma {tuple(features.shape)}"
            )
        if features.shape[1] != self.spec.in_channels:
            raise ValueError(
                f"L'input ha {features.shape[1]} canali, la rete ne attende "
                f"{self.spec.in_channels}"
            )

        padded, padding = pad_to_multiple(features, self.spec.size_multiple)

        locale = nn.functional.gelu(self.stem_norm(self.stem(padded)))

        token = self.to_tokens(locale)
        token = self._contesto_compresso(token)
        for blocco in self.blocks:
            token = blocco(token)
        lotto, canali, altezza, larghezza = token.shape
        token = (
            self.token_norm(token.flatten(2).transpose(1, 2))
            .transpose(1, 2)
            .reshape(lotto, canali, altezza, larghezza)
        )

        globale = nn.functional.interpolate(
            self.from_tokens(token), size=locale.shape[-2:], mode="bilinear",
            align_corners=False,
        )

        unito = self.merge(torch.cat([locale, globale], dim=1))
        out = self.output_conv(nn.functional.gelu(self.output_norm(unito)))
        return crop_padding(out, padding)


__all__ = ["GlobalBlock", "GlobalContextNet", "GlobalNetworkSpec"]
