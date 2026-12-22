"""Funzioni di perdita, una per tipo di testa probabilistica.

Il modello non prevede un numero ma una distribuzione, quindi la perdita e' la
log-verosimiglianza negativa di quella distribuzione. E' questa scelta che rende
misurabile l'affidabilita' richiesta: una previsione sicura e sbagliata viene punita
piu' di una previsione incerta e sbagliata, e il modello impara a dichiarare quando
non sa.

Ogni perdita e' mediata solo sui punti che la riguardano: la quantita' di pioggia si
addestra dove piove, la frazione di neve dove la precipitazione e' misurabile.
Mediare sui punti esclusi spingerebbe il modello verso lo zero ovunque.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from dwf.data.inca import chiave_inca
from dwf.models.heads import OutputLayout
from dwf.models.window_gist.innesto import blocco_innesto
from dwf.slots import expected_steps

if TYPE_CHECKING:
    from dwf.data.features import NormStats

# Limiti della log-varianza prevista. Senza di essi la rete puo' minimizzare la NLL
# facendo esplodere la varianza sui punti difficili invece di migliorare la media,
# e l'esponenziale va in overflow.
MIN_LOG_VAR = -10.0
MAX_LOG_VAR = 10.0

LOG_TWO_PI = math.log(2.0 * math.pi)
RADICE_2 = math.sqrt(2.0)
RADICE_PI = math.sqrt(math.pi)

# Sotto questo numero di punti validi il contributo viene ignorato: una media su
# pochissimi punti e' rumore che destabilizza il gradiente.
MIN_VALID_POINTS = 1.0

# Chiave con cui il campione trasporta il peso spaziale del proprio ritaglio.
KEY_SPATIAL_WEIGHT = "spatial_weight"

# Chiave con cui il campione trasporta la quota del ritaglio, in metri o in qualunque
# unita' monotona con essa. Non e' prodotta dal dataset attuale: il termine sul bias di
# quota resta a zero e non viene registrato finche' qualcuno non la fornisce.
KEY_ELEVATION = "elevation"

# Chiave con cui il campione trasporta l'indice del primo slot della finestra. Serve a
# sapere a quale ora del giorno corrisponde la prima scadenza prevista, e quindi quanto
# distano fra loro le scadenze.
KEY_START_SLOT = "start_slot"

# Chiave con cui il campione trasporta la terra del ritaglio, (B, H, W) in {0, 1}: con
# `soglie_solo_terra` le teste per soglia si mediano solo li'.
KEY_TERRA = "terra"

# Numero di fasce di quota su cui si misura il bias sistematico. Poche fasce larghe: con
# molte fasce ognuna contiene pochi punti e la media diventa rumore, che e' esattamente
# cio' che il termine deve distinguere dal bias.
ELEVATION_BANDS = 4


@dataclass(frozen=True, slots=True)
class LossBreakdown:
    """Perdita totale e sue componenti, per diagnosticare quale testa non impara."""

    total: torch.Tensor
    components: dict[str, torch.Tensor]

    def detached(self) -> dict[str, float]:
        valori = {nome: float(valore.detach()) for nome, valore in self.components.items()}
        valori["total"] = float(self.total.detach())
        return valori


def masked_mean(values: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Media sui soli punti ammessi; zero se non ce ne sono abbastanza."""
    if mask is None:
        return values.mean()
    # Il peso si espande come i valori: un peso (B,1,H,W) su 9 scadenze conta 9 volte.
    peso = mask.expand(torch.broadcast_shapes(values.shape, mask.shape)).sum().to(values.dtype)
    # Scelta sul device e non con `float(peso)`: la lettura sull'host fermava la XPU a ogni
    # termine della perdita. Con almeno MIN_VALID_POINTS punti il valore e' lo stesso.
    media = (values * mask).sum() / peso.clamp_min(MIN_VALID_POINTS)
    return torch.where(peso < MIN_VALID_POINTS, values.sum() * 0.0, media)


def soft_clamp(
    values: torch.Tensor, minimum: float = MIN_LOG_VAR, maximum: float = MAX_LOG_VAR
) -> torch.Tensor:
    """Limita `values` all'intervallo dato **senza annullare il gradiente ai bordi**.

    Perche' non `clamp`. Il taglio secco ha gradiente esattamente nullo fuori
    dall'intervallo: misurato, con log_var 15 il gradiente vale 0,000000. Un canale
    spinto oltre il limite da un solo passo troppo lungo non riceve piu' alcuna forza che
    lo riporti dentro, e resta muto per tutto il resto dell'addestramento. La zona non e'
    attrattiva (appena sotto il limite il gradiente punta verso l'interno), quindi il
    difetto e' raro, ma quando accade e' permanente e silenzioso.

    Questa versione, costruita con due `softplus` speculari, e' misurata cosi': lo scarto
    dall'identita' vale 0,0009 a sette unita' dal limite, 0,007 a cinque, 0,049 a tre. Le
    log-varianze utili stanno fra -3 e +3, dove la distorsione e' sotto il millesimo.

    Il gradiente decade in modo esponenziale ma non si annulla: 1,3e-1 a log_var 11,
    3,3e-3 a 15, 1,5e-7 a 25. Un canale finito la' fuori rientra lentamente, invece di
    restare fermo per sempre.
    """
    if maximum <= minimum:
        raise ValueError(f"Intervallo vuoto: [{minimum}, {maximum}]")
    dal_basso = minimum + F.softplus(values - minimum)
    return maximum - F.softplus(maximum - dal_basso)


def gaussian_nll(
    mean: torch.Tensor,
    log_var: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Log-verosimiglianza negativa gaussiana, a meno di costanti additive."""
    limitata = soft_clamp(log_var)
    residuo = target - mean
    punto = 0.5 * (LOG_TWO_PI + limitata + residuo.square() * torch.exp(-limitata))
    return masked_mean(punto, mask)


def _ripartizione_quadra(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Phi(z)^2 e il resto R(z) della sua primitiva z * Phi(z)^2 + R(z), nulla a meno infinito."""
    ripartizione = 0.5 * torch.erfc(-z / RADICE_2)
    densita = torch.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    resto = 2.0 * densita * ripartizione - 0.5 * torch.erfc(-z) / RADICE_PI
    return ripartizione * ripartizione, resto


class _CrpsGaussiana(torch.autograd.Function):
    """CRPS punto per punto, con le derivate rispetto a media e sigma in forma chiusa.

    Sono termini gia' calcolati per il valore. L'autograd sulle stesse formule terrebbe fino a
    cinque volte la memoria della NLL e costerebbe quasi il triplo sulla iGPU.
    """

    # Formule: Gneiting et al. 2005 (gaussiana), Jordan, Krueger e Lerch 2019 (censurata).
    @staticmethod
    def forward(
        ctx: Any,
        mean: torch.Tensor,
        sigma: torch.Tensor,
        target: torch.Tensor,
        limiti: tuple[float, float] | None,
    ) -> torch.Tensor:
        z = (target - mean) / sigma
        simmetrica = torch.erf(z / RADICE_2)
        derivata_media = -simmetrica
        derivata_sigma = math.sqrt(2.0 / math.pi) * torch.exp(-0.5 * z * z) - 1.0 / RADICE_PI
        punto = z * simmetrica + derivata_sigma
        if limiti is not None:
            minimo, massimo = limiti
            for estremo, verso in (
                ((minimo - mean) / sigma, 1.0),
                ((mean - massimo) / sigma, -1.0),
            ):
                quadrata, resto = _ripartizione_quadra(estremo)
                punto = punto - (estremo * quadrata + resto)
                derivata_media = derivata_media + verso * quadrata
                derivata_sigma = derivata_sigma - resto
        ctx.save_for_backward(derivata_media, derivata_sigma)
        return sigma * punto

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, gradiente: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        derivata_media, derivata_sigma = ctx.saved_tensors
        return gradiente * derivata_media, gradiente * derivata_sigma, None, None


def gaussian_crps_punto(
    mean: torch.Tensor,
    log_var: torch.Tensor,
    target: torch.Tensor,
    limiti: tuple[float, float] | None = None,
) -> torch.Tensor:
    """CRPS in forma chiusa di una gaussiana, punto per punto, nelle unita' del bersaglio.

    Con `limiti` la gaussiana e' censurata: la probabilita' fuori dall'intervallo si concentra
    sui due estremi, come nella nuvolosita', dove un terzo dei valori ERA5 e' esattamente 0 o 1.
    Il gradiente arriva a media e log-varianza, non al bersaglio.
    """
    return _CrpsGaussiana.apply(mean, torch.exp(0.5 * soft_clamp(log_var)), target, limiti)


def gaussian_crps(
    mean: torch.Tensor,
    log_var: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
    limiti: tuple[float, float] | None = None,
) -> torch.Tensor:
    """CRPS gaussiana media sui punti ammessi: come la NLL, minima quando media e sigma sono giuste.

    Cresce in modo lineare e non quadratico con lo scarto in unita' di sigma, quindi una
    dispersione troppo stretta non domina la perdita. A differenza della NLL dipende dalle
    unita': bersagli con scale diverse vogliono pesi propri (`gaussian_per_target`).
    """
    return masked_mean(gaussian_crps_punto(mean, log_var, target, limiti), mask)


FORME_GAUSSIANE = {"nll": gaussian_nll, "crps": gaussian_crps}


def perdita_gaussiana(forma: str) -> Callable[..., torch.Tensor]:
    """La funzione della forma scelta in `loss_weights.gaussian_form`."""
    if forma not in FORME_GAUSSIANE:
        raise ValueError(f"Forma gaussiana sconosciuta: {forma!r}. Ammesse {list(FORME_GAUSSIANE)}")
    return FORME_GAUSSIANE[forma]


def hurdle_occurrence_loss(
    logit: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
    pos_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Entropia incrociata sulla probabilita' di superare la soglia."""
    punto = F.binary_cross_entropy_with_logits(
        logit, target, reduction="none", pos_weight=pos_weight
    )
    return masked_mean(punto, mask)


def hurdle_amount_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Errore sulla quantita', valutato solo dove la soglia e' superata.

    Si usa la perdita di Huber e non l'errore quadratico: la distribuzione della
    precipitazione ha code lunghe e pochi eventi estremi dominerebbero il gradiente.
    """
    punto = F.smooth_l1_loss(prediction, target, reduction="none", beta=1.0)
    return masked_mean(punto, mask)


def fraction_loss(
    logit: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Entropia incrociata su una frazione continua in [0, 1].

    Il bersaglio non e' binario ma una proporzione, e l'entropia incrociata con
    bersaglio continuo e' la scelta naturale: e' minimizzata quando la probabilita'
    prevista uguaglia la frazione osservata.
    """
    punto = F.binary_cross_entropy_with_logits(
        logit, target.clamp(0.0, 1.0), reduction="none"
    )
    return masked_mean(punto, mask)


def spectral_amplitude_loss(
    prediction: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    """Scarto fra gli spettri di ampiezza di previsione e osservazione.

    Serve a contrastare la doppia penalizzazione. Con un errore quadratico puro, se la
    correlazione fra previsione e realta' vale rho, il minimo si ottiene producendo un
    campo con ampiezza rho volte quella vera: sfumare conviene, perche' una struttura
    nel posto sbagliato viene punita due volte, dove c'e' e dove manca. Il risultato e'
    una previsione troppo liscia, ed e' esattamente il difetto misurato su questo
    modello, che sottostimava di 4,8 gradi l'escursione a mezzogiorno.

    Confrontare i moduli della trasformata di Fourier bidimensionale misura quanta
    energia c'e' a ogni scala **senza guardare dove si trova**, quindi premia l'ampiezza
    corretta senza reintrodurre la penalizzazione di posizione. Non sostituisce
    l'errore quadratico, lo affianca: da solo sarebbe soddisfatto da un campo con lo
    spettro giusto e la fase sbagliata.

    La normalizzazione per il numero di celle rende il valore confrontabile con una
    varianza per punto, cosi' il peso del termine non dipende dalla dimensione del
    ritaglio.
    """
    if prediction.shape != target.shape:
        raise ValueError(
            f"Forme incompatibili: previsione {tuple(prediction.shape)}, "
            f"osservazione {tuple(target.shape)}"
        )
    if prediction.ndim < 2:
        raise ValueError("Servono almeno due dimensioni spaziali")
    altezza, larghezza = prediction.shape[-2:]
    spettro_previsto = torch.fft.rfft2(prediction, norm="backward").abs()
    spettro_vero = torch.fft.rfft2(target, norm="backward").abs()
    return (spettro_previsto - spettro_vero).square().mean() / (altezza * larghezza)


def _pesi_adiacenti(weight: torch.Tensor, dim: int) -> torch.Tensor:
    """Peso da attribuire alla differenza finita fra due punti vicini lungo ``dim``.

    Si usa il minimo dei due pesi e non il prodotto: il prodotto eleverebbe al quadrato
    il peso spaziale, cambiando la scala del termine rispetto agli altri, mentre il
    minimo resta un peso e si annulla se uno dei due punti non e' valido. Una differenza
    finita consuma un punto al bordo, quindi il risultato ha una cella in meno lungo
    ``dim``: e' il motivo per cui la maschera non puo' essere applicata cosi' com'e'.
    """
    lunghezza = weight.shape[dim] - 1
    return torch.minimum(
        weight.narrow(dim, 0, lunghezza), weight.narrow(dim, 1, lunghezza)
    )


def spatial_gradient_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Errore fra il gradiente spaziale previsto e quello osservato.

    Un fronte e' il confine fra due masse d'aria: la sua posizione e la sua nitidezza
    sono cio' che l'advezione determina, e sono la parte della previsione che dimostra
    di aver capito il trasporto. Un campo puo' avere un errore quadratico ottimo ed
    essere completamente sfocato, cioe' privo di fronti, perche' la media condizionata
    e' piu' liscia della realta'. Questo termine e' cieco al livello assoluto (una
    costante additiva ha gradiente nullo) e vede solo la struttura.

    Si applica solo alle variabili continue. Sulla precipitazione non va usato per lo
    stesso motivo per cui non si usa il termine spettrale: `docs/RESEARCH.md` (sez. 4)
    riporta che la precipitazione e' localizzata e non negativa, quindi la sua
    decomposizione non somiglia alle variabili gaussiane per cui il criterio e' derivato,
    e a scadenza breve le metriche peggiorano.

    Le due direzioni della griglia sono sommate: il valore risultante e' confrontabile
    con una varianza per punto della differenza fra celle adiacenti.
    """
    if prediction.shape != target.shape:
        raise ValueError(
            f"Forme incompatibili: previsione {tuple(prediction.shape)}, "
            f"osservazione {tuple(target.shape)}"
        )
    if prediction.ndim < 2:
        raise ValueError("Servono almeno due dimensioni spaziali")
    if min(prediction.shape[-2:]) < 2:
        raise ValueError(
            f"Griglia troppo piccola per una differenza finita: "
            f"{tuple(prediction.shape[-2:])}"
        )
    peso_esteso = None if weight is None else weight.expand_as(prediction)
    totale = prediction.sum() * 0.0
    for asse in (-2, -1):
        scarto = (
            prediction.diff(dim=asse) - target.diff(dim=asse)
        ).square()
        peso = None if peso_esteso is None else _pesi_adiacenti(peso_esteso, asse)
        totale = totale + masked_mean(scarto, peso)
    return totale


def temporal_tendency_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor | None = None,
    interval_hours: torch.Tensor | None = None,
) -> torch.Tensor:
    """Errore sulla variazione fra scadenze consecutive, non sullo stato.

    Premia l'evoluzione: due campi possono avere lo stesso errore per punto e uno
    seguire il riscaldamento diurno e l'arrivo dell'aria fredda, l'altro no. In questo
    progetto conta doppio, perche' la rete prevede uno scarto da un riferimento diurno
    (`apply_anchor` con `anchor_diurnal`): sul valore assoluto e' gia' aiutata
    dall'ancora, sulla variazione fra scadenze no.

    ``prediction`` e ``target`` hanno forma ``(B, slot, H, W)``, quindi la differenza si
    prende sull'asse 1.

    Le scadenze **non sono equidistanti**: con slot alle 06, 12 e 18 UTC gli intervalli
    valgono 6, 6 e 12 ore, e una differenza fra slot consecutivi mescolerebbe intervalli
    diversi, facendo apparire come una tendenza doppia cio' che e' solo il doppio del
    tempo. Se ``interval_hours`` e' fornito, la differenza viene divisa per la durata
    dell'intervallo e il termine misura una tendenza in unita' per ora, confrontabile
    fra scadenze; senza di esso misura la differenza grezza fra slot.
    """
    if prediction.shape != target.shape:
        raise ValueError(
            f"Forme incompatibili: previsione {tuple(prediction.shape)}, "
            f"osservazione {tuple(target.shape)}"
        )
    if prediction.ndim != 4:
        raise ValueError(
            f"Attesa una forma (B, slot, H, W), ricevuta {tuple(prediction.shape)}"
        )
    if prediction.shape[1] < 2:
        raise ValueError("Servono almeno due scadenze per una tendenza")
    variazione_prevista = prediction.diff(dim=1)
    variazione_vera = target.diff(dim=1)
    if interval_hours is not None:
        durata = interval_hours.to(device=prediction.device, dtype=prediction.dtype).reshape(
            -1, variazione_prevista.shape[1], 1, 1
        )
        if (durata <= 0).any():
            raise ValueError("Gli intervalli fra scadenze devono essere positivi")
        variazione_prevista = variazione_prevista / durata
        variazione_vera = variazione_vera / durata
    peso = (
        None
        if weight is None
        else _pesi_adiacenti(weight.expand_as(prediction), 1)
    )
    return masked_mean((variazione_prevista - variazione_vera).square(), peso)


def water_budget_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Scarto fra la quantita' di precipitazione integrata sul dominio, scadenza per scadenza.

    Premia il capire quanta acqua entra ed esce dal dominio e punisce la strategia della
    pioggerella diffusa: spargere un velo di precipitazione su tutto il ritaglio abbassa
    l'errore puntuale e produce una previsione inutile, mentre sposta il totale del
    dominio e quindi qui viene penalizzata. Il termine e' cieco a **dove** piove: e' il
    complemento dell'errore puntuale, non il suo sostituto.

    **Limite dichiarato sull'unita' di misura.** Il bersaglio della quantita' e'
    ``standardizza(log1p(1000 * tp))`` (vedi ``transform="log1p"`` e
    ``transform_scale=1000.0`` in `dwf/variables.py`, e ``stats.normalize`` in
    `dwf/data/dataset.py`), quindi la somma di questi valori **non e' l'integrale
    dell'acqua**: la somma dei logaritmi e' il logaritmo del prodotto. Ricostruire i
    millimetri richiederebbe la media e la deviazione standard della normalizzazione, che
    dentro la perdita non sono disponibili: ``CompositeLoss`` riceve solo il layout, i
    pesi, la previsione e il lotto, e il lotto non trasporta i parametri di
    normalizzazione. Il termine confronta quindi una quantita' **monotona** nell'acqua,
    non l'acqua: e' sufficiente a distinguere un dominio troppo umido da uno troppo
    secco, non a dichiarare un bilancio idrico in millimetri.

    L'integrale e' calcolato come media ponderata sui punti validi e non come somma, cosi'
    il valore non dipende dalla dimensione del ritaglio e il peso del termine resta
    confrontabile fra configurazioni. Il peso spaziale di area va rispettato: senza il
    coseno della latitudine una cella artica conterebbe come una mediterranea pur
    coprendo meno area.
    """
    if prediction.shape != target.shape:
        raise ValueError(
            f"Forme incompatibili: previsione {tuple(prediction.shape)}, "
            f"osservazione {tuple(target.shape)}"
        )
    if prediction.ndim < 3:
        raise ValueError(
            f"Attesa una forma (B, slot, H, W), ricevuta {tuple(prediction.shape)}"
        )
    if weight is None:
        integrale_previsto = prediction.flatten(start_dim=-2).mean(dim=-1)
        integrale_vero = target.flatten(start_dim=-2).mean(dim=-1)
        ammesso = None
    else:
        peso = weight.expand_as(prediction)
        area = peso.flatten(start_dim=-2).sum(dim=-1)
        ammesso = (area >= MIN_VALID_POINTS).to(prediction.dtype)
        # Dove non ci sono punti validi il denominatore e' irrilevante ma non deve
        # produrre un non-numero, che propagherebbe NaN nel gradiente di tutto il lotto.
        divisore = area.clamp_min(1.0)
        integrale_previsto = (prediction * peso).flatten(start_dim=-2).sum(dim=-1) / divisore
        integrale_vero = (target * peso).flatten(start_dim=-2).sum(dim=-1) / divisore
    return masked_mean((integrale_previsto - integrale_vero).square(), ammesso)


def elevation_bias_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    elevation: torch.Tensor,
    weight: torch.Tensor | None = None,
    bands: int = ELEVATION_BANDS,
) -> torch.Tensor:
    """Bias medio **con segno** della temperatura, calcolato per fasce di quota.

    L'errore quadratico non distingue un bias sistematico dal rumore: mille punti con
    errore +1 grado e mille con errore alternato +1 / -1 gli valgono uguale. In orografia
    complessa la differenza conta, perche' l'errore sulla temperatura ha una componente
    sistematica legata alla quota, e il luogo di interesse del progetto, PDI,
    sta in mezzo alle Dolomiti. Il progetto sa gia' che il bias esiste: `dwf/report.py`
    espone ``elevation_bias_kelvin``, che stima lo scarto dovuto al dislivello fra cella
    e paese con il gradiente termico verticale standard, ma finora nessun termine della
    perdita lo penalizzava.

    Le fasce sono definite dai quantili della quota del ritaglio, non da soglie in metri:
    un ritaglio casuale puo' cadere del tutto in pianura o del tutto in montagna, e con
    soglie fisse le fasce resterebbero vuote. Le fasce vuote non contribuiscono.

    ``elevation`` puo' avere forma ``(H, W)``, ``(B, H, W)`` o ``(B, 1, H, W)``; non
    richiede gradiente ed e' usata solo per partizionare i punti.
    """
    if prediction.shape != target.shape:
        raise ValueError(
            f"Forme incompatibili: previsione {tuple(prediction.shape)}, "
            f"osservazione {tuple(target.shape)}"
        )
    if bands < 1:
        raise ValueError(f"Servono almeno una fascia di quota: {bands}")
    quota = elevation.detach()
    if quota.ndim == 2:
        quota = quota.reshape(1, 1, *quota.shape)
    elif quota.ndim == 3:
        quota = quota.unsqueeze(1)
    elif quota.ndim != 4:
        raise ValueError(
            f"Quota con forma non interpretabile: {tuple(elevation.shape)}"
        )
    if quota.shape[-2:] != prediction.shape[-2:]:
        raise ValueError(
            f"La quota copre {tuple(quota.shape[-2:])} celle, la previsione "
            f"{tuple(prediction.shape[-2:])}"
        )
    quota = quota.expand_as(prediction)
    peso = (
        torch.ones_like(prediction) if weight is None else weight.expand_as(prediction)
    )
    residuo = prediction - target

    livelli = torch.linspace(0.0, 1.0, bands + 1, dtype=torch.float32, device=quota.device)[1:-1]
    bordi = (
        torch.quantile(quota.reshape(-1).to(torch.float32), livelli)
        if bands > 1
        else torch.empty(0)
    )
    limiti = [None, *bordi.tolist(), None]

    quadrati = prediction.sum() * 0.0
    fasce_usate = 0
    for indice in range(bands):
        inferiore, superiore = limiti[indice], limiti[indice + 1]
        appartiene = torch.ones_like(quota, dtype=torch.bool)
        if inferiore is not None:
            appartiene = appartiene & (quota >= inferiore)
        if superiore is not None:
            appartiene = appartiene & (quota < superiore)
        peso_fascia = peso * appartiene.to(peso.dtype)
        area = peso_fascia.sum()
        if float(area) < MIN_VALID_POINTS:
            continue
        bias = (residuo * peso_fascia).sum() / area
        quadrati = quadrati + bias.square()
        fasce_usate += 1
    if fasce_usate == 0:
        return prediction.sum() * 0.0
    return quadrati / fasce_usate


def slot_interval_hours(
    slot_hours: Sequence[int], output_slots: int, phase: int = 0
) -> list[float]:
    """Ore fra scadenze di uscita consecutive, a partire dalla fase data.

    ``phase`` e' l'indice, dentro il giorno, dello slot a cui corrisponde la prima
    scadenza prevista. Il motivo per cui serve: con slot alle 06, 12 e 18 UTC gli
    intervalli si ripetono nell'ordine 6, 6, 12, ma quale dei tre viene per primo dipende
    dall'ora dell'ultima osservazione, che cambia da campione a campione.
    """
    if output_slots < 2:
        raise ValueError(f"Servono almeno due scadenze: {output_slots}")
    passi = expected_steps(slot_hours)
    return [float(passi[(phase + indice) % len(passi)]) for indice in range(output_slots - 1)]


def pesi_soglie(frequenze: Sequence[float]) -> tuple[float, ...]:
    """Pesi H(p_0) / H(p_k) delle teste per soglia, con H l'entropia binaria in nat.

    `frequenze` sono le frequenze climatologiche p_k degli eventi, dalla soglia piu' bassa.
    L'entropia incrociata di una testa rara e' piccola anche quando la testa non ha imparato
    nulla: il rapporto porta ogni soglia alla scala della prima, che resta a peso 1.
    """
    entropie = [-p * math.log(p) - (1.0 - p) * math.log1p(-p) for p in frequenze]
    return tuple(entropie[0] / entropia for entropia in entropie)


class CompositeLoss:
    """Somma pesata delle perdite di tutte le teste dichiarate nel layout."""

    # Un peso letto con un default silenzioso e' un difetto in attesa: se un campo della
    # configurazione viene rinominato, il termine corrispondente prende il valore di
    # comodo invece di quello scelto, e la corsa sembra riuscita. I nomi vanno quindi
    # dichiarati e la loro assenza deve fermare tutto.
    NOMI_DEI_PESI = (
        ("weight_gaussian", "gaussian"),
        ("weight_occurrence", "precip_occurrence"),
        ("weight_amount", "precip_amount"),
        ("weight_fraction", "snow_fraction"),
        ("weight_thresholds", "snow_thresholds"),
        ("weight_spectral", "spectral"),
        ("weight_gradient", "gradient"),
        ("weight_tendency", "tendency"),
        ("weight_water_budget", "water_budget"),
        ("weight_elevation_bias", "elevation_bias"),
    )

    # Trattato come gli altri nomi e non con un default silenzioso: se il campo venisse
    # rinominato in configurazione, gli scostamenti per bersaglio sarebbero ignorati e la
    # corsa girerebbe con la temperatura declassata senza dirlo.
    NOME_PESI_PER_BERSAGLIO = "gaussian_per_target"
    NOME_FORMA_GAUSSIANA = "gaussian_form"

    def __init__(
        self,
        layout: OutputLayout,
        weights: object,
        slot_hours: Sequence[int] | None = None,
        input_slots: int | None = None,
        frequenze_soglie: Mapping[str, Sequence[float]] | None = None,
        soglie_solo_terra: bool = False,
        stats: NormStats | None = None,
    ) -> None:
        self.layout = layout
        self.slot_hours = None if slot_hours is None else tuple(slot_hours)
        self.input_slots = input_slots
        mancanti = [
            nome for _, nome in self.NOMI_DEI_PESI if not hasattr(weights, nome)
        ]
        if mancanti:
            raise ValueError(
                f"Pesi della perdita incompleti: mancano {mancanti}. Dichiararli "
                f"esplicitamente, anche a zero, invece di lasciarli al caso"
            )
        for attributo, nome in self.NOMI_DEI_PESI:
            setattr(self, attributo, float(getattr(weights, nome)))

        for nome in (self.NOME_PESI_PER_BERSAGLIO, self.NOME_FORMA_GAUSSIANA):
            if not hasattr(weights, nome):
                raise ValueError(
                    f"Pesi della perdita incompleti: manca {nome!r}. "
                    f"Dichiararlo esplicitamente, anche vuoto, invece di lasciarlo al caso"
                )
        self.forma_gaussiana = str(getattr(weights, self.NOME_FORMA_GAUSSIANA))
        self.perdita_gaussiana = perdita_gaussiana(self.forma_gaussiana)
        # Fail-closed: limiti dichiarati e ignorati darebbero una corsa che sembra censurata.
        if layout.limiti and (self.forma_gaussiana != "crps" or stats is None):
            raise ValueError(
                "I bersagli con 'limiti' vogliono gaussian_form 'crps' e le statistiche di "
                "normalizzazione (`stats`)"
            )
        self.limiti = layout.limiti_normalizzati(stats) if layout.limiti else {}
        self.pesi_gaussiani = {
            str(nome): float(valore)
            for nome, valore in (getattr(weights, self.NOME_PESI_PER_BERSAGLIO) or {}).items()
        }
        teste_gaussiane = {
            variabile
            for variabile in layout.variables
            if layout.head_of(variabile) == "gaussian"
        }
        sconosciute = sorted(set(self.pesi_gaussiani) - teste_gaussiane)
        if sconosciute:
            raise ValueError(
                f"{self.NOME_PESI_PER_BERSAGLIO} contiene bersagli che non sono teste "
                f"gaussiane del layout: {sconosciute}. Teste disponibili: "
                f"{sorted(teste_gaussiane)}"
            )
        # Fail-closed: teste per soglia dichiarate ma con peso nullo resterebbero casuali.
        if self.weight_thresholds <= 0.0 and any(
            layout.threshold_components(variabile) for variabile in layout.variables
        ):
            raise ValueError(
                "Teste per soglia (soglie_24h_mm) presenti ma loss_weights.snow_thresholds e' 0"
            )
        # Pesi per rarita' delle teste per soglia; un bersaglio assente ha tutti i pesi a 1.
        self.pesi_soglie: dict[str, tuple[float, ...]] = {}
        for variabile, frequenze in (frequenze_soglie or {}).items():
            teste = layout.threshold_components(variabile)
            if len(frequenze) != len(teste):
                raise ValueError(
                    f"Frequenze delle soglie di {variabile!r}: {len(frequenze)} valori per "
                    f"{len(teste)} teste per soglia"
                )
            self.pesi_soglie[variabile] = pesi_soglie(frequenze)
        self.soglie_solo_terra = soglie_solo_terra
        # Fail-closed: le scadenze non sono equidistanti, quindi una tendenza calcolata
        # senza sapere quanto distano fra loro mescola intervalli di 6 e di 12 ore. Se il
        # termine e' acceso, gli orari degli slot vanno dichiarati.
        if self.weight_tendency > 0.0 and self.slot_hours is None:
            raise ValueError(
                "Il termine di tendenza e' attivo ma `slot_hours` non e' stato "
                "dichiarato: senza gli orari degli slot la differenza fra scadenze "
                "mescola intervalli di durata diversa"
            )

    def peso_gaussiano(self, variabile: str) -> float:
        """Il peso della testa gaussiana di `variabile`, con lo scostamento se dichiarato."""
        return self.pesi_gaussiani.get(variabile, self.weight_gaussian)

    def _combina(
        self, mask: torch.Tensor | None, spatial: torch.Tensor | None
    ) -> torch.Tensor | None:
        """Fonde maschera di validita' e peso spaziale in un unico peso per punto."""
        if spatial is None:
            return mask
        return spatial if mask is None else mask * spatial

    def _durate(
        self, batch: dict[str, torch.Tensor], output_slots: int, samples: int
    ) -> torch.Tensor | None:
        """Ore fra scadenze consecutive, una riga per campione del lotto.

        La fase, cioe' l'ora del giorno della prima scadenza prevista, si ricava
        dall'indice del primo slot della finestra piu' il numero di slot osservati. Se il
        lotto non li porta, tutti i campioni vengono trattati con fase zero: e' una
        semplificazione dichiarata, non un caso da nascondere, e sposta l'attribuzione
        delle durate ma non il fatto che le durate siano diverse fra loro. Oggi e'
        sempre questo il caso in addestramento, perche' ``split_baselines`` toglie dal
        lotto la chiave dell'indice di slot prima di consegnarlo alla perdita.
        """
        if self.slot_hours is None:
            return None
        inizio = batch.get(KEY_START_SLOT)
        if inizio is None or self.input_slots is None:
            fasi = [0] * samples
        else:
            passo = len(self.slot_hours)
            indici = inizio.reshape(-1).tolist()
            fasi = [int(indice + self.input_slots) % passo for indice in indici]
            if len(fasi) != samples:
                fasi = [fasi[0]] * samples
        return torch.tensor(
            [slot_interval_hours(self.slot_hours, output_slots, fase) for fase in fasi],
            dtype=torch.float32,
        )

    def __call__(
        self, prediction: torch.Tensor, batch: dict[str, torch.Tensor]
    ) -> LossBreakdown:
        componenti: dict[str, torch.Tensor] = {}
        totale = prediction.sum() * 0.0

        peso_spaziale = batch.get(KEY_SPATIAL_WEIGHT)
        if peso_spaziale is not None:
            # Arriva come (B, H, W) e va trasmesso su tutte le scadenze.
            peso_spaziale = peso_spaziale.unsqueeze(1)

        for variabile in self.layout.variables:
            testa = self.layout.head_of(variabile)

            if testa == "gaussian":
                bersaglio = _require(batch, f"target_{variabile}")
                media = self.layout.select(prediction, variabile, "mean")
                peso_punto = self._combina(
                    batch.get(f"mask_{variabile}"), peso_spaziale
                )
                censura = (
                    {"limiti": self.limiti[variabile]} if variabile in self.limiti else {}
                )
                perdita = self.perdita_gaussiana(
                    media,
                    self.layout.select(prediction, variabile, "log_var"),
                    bersaglio,
                    peso_punto,
                    **censura,
                )
                componenti[f"{variabile}_{self.forma_gaussiana}"] = perdita
                totale = totale + self.peso_gaussiano(variabile) * perdita

                if self.weight_spectral > 0.0:
                    # Solo sulle variabili continue: il termine spettrale su un campo a
                    # code lunghe come la precipitazione peggiora le metriche di
                    # occorrenza, come documentato in RESEARCH.md.
                    spettrale = spectral_amplitude_loss(media, bersaglio)
                    componenti[f"{variabile}_spectral"] = spettrale
                    totale = totale + self.weight_spectral * spettrale

                # Come per il termine spettrale, un peso nullo salta il calcolo: un
                # gradiente che nessuno usa si paga comunque. Un termine spento non
                # compare quindi nemmeno fra le componenti.
                if self.weight_gradient > 0.0:
                    gradiente = spatial_gradient_loss(media, bersaglio, peso_punto)
                    componenti[f"{variabile}_gradient"] = gradiente
                    totale = totale + self.weight_gradient * gradiente

                if self.weight_tendency > 0.0:
                    tendenza = temporal_tendency_loss(
                        media,
                        bersaglio,
                        peso_punto,
                        self._durate(batch, media.shape[1], media.shape[0]),
                    )
                    componenti[f"{variabile}_tendency"] = tendenza
                    totale = totale + self.weight_tendency * tendenza

                if self.weight_elevation_bias > 0.0:
                    quota = batch.get(KEY_ELEVATION)
                    # Il dataset attuale non fornisce la quota al lotto: senza di essa il
                    # termine non viene calcolato ne' registrato, invece di inventare una
                    # partizione dei punti che non corrisponde all'orografia.
                    if quota is not None:
                        bias = elevation_bias_loss(
                            media, bersaglio, quota, peso_punto
                        )
                        componenti[f"{variabile}_elevation_bias"] = bias
                        totale = totale + self.weight_elevation_bias * bias

            elif testa == "hurdle":
                occorrenza = _require(batch, f"target_{variabile}_occurrence")
                perdita_occ = hurdle_occurrence_loss(
                    self.layout.select(prediction, variabile, "occurrence_logit"),
                    occorrenza,
                    self._combina(
                        batch.get(f"mask_{variabile}_occurrence"), peso_spaziale
                    ),
                )
                componenti[f"{variabile}_occurrence"] = perdita_occ
                totale = totale + self.weight_occurrence * perdita_occ

                quantita = _require(batch, f"target_{variabile}_amount")
                maschera = _require(batch, f"mask_{variabile}_amount")
                quantita_prevista = self.layout.select(prediction, variabile, "amount")
                perdita_amt = hurdle_amount_loss(
                    quantita_prevista,
                    quantita,
                    self._combina(maschera, peso_spaziale),
                )
                componenti[f"{variabile}_amount"] = perdita_amt
                totale = totale + self.weight_amount * perdita_amt

                if self.weight_water_budget > 0.0:
                    # L'integrale sul dominio si valuta su tutti i punti validi, non solo
                    # dove piove: il totale del dominio deve includere i punti asciutti,
                    # altrimenti non misura quanta acqua c'e' ma quanta ce n'e' dove ce
                    # n'e'. La maschera della quantita' non va quindi usata qui.
                    bilancio = water_budget_loss(
                        quantita_prevista, quantita, peso_spaziale
                    )
                    componenti[f"{variabile}_water_budget"] = bilancio
                    totale = totale + self.weight_water_budget * bilancio

            elif testa == "fraction_of":
                frazione = _require(batch, f"target_{variabile}_fraction")
                maschera = _require(batch, f"mask_{variabile}_fraction")
                perdita_fr = fraction_loss(
                    self.layout.select(prediction, variabile, "fraction_logit"),
                    frazione,
                    self._combina(maschera, peso_spaziale),
                )
                componenti[f"{variabile}_fraction"] = perdita_fr
                totale = totale + self.weight_fraction * perdita_fr

                soglie = self.layout.threshold_components(variabile)
                if soglie:
                    maschera_soglie = self._combina(
                        _require(batch, f"mask_{variabile}_soglie"), peso_spaziale
                    )
                    if self.soglie_solo_terra:
                        maschera_soglie = maschera_soglie * _require(batch, KEY_TERRA).unsqueeze(1)
                    pesi = self.pesi_soglie.get(variabile, (1.0,) * len(soglie))
                    for componente, peso in zip(soglie, pesi, strict=True):
                        perdita_soglia = hurdle_occurrence_loss(
                            self.layout.select(prediction, variabile, componente),
                            _require(batch, f"target_{variabile}_{componente}"),
                            maschera_soglie,
                        )
                        componenti[f"{variabile}_{componente}"] = perdita_soglia
                        totale = totale + self.weight_thresholds * peso * perdita_soglia

            else:  # pragma: no cover - le teste ammesse sono validate a monte
                raise ValueError(f"Testa non supportata nella perdita: {testa!r}")

        return LossBreakdown(total=totale, components=componenti)


def _require(batch: dict[str, torch.Tensor], key: str) -> torch.Tensor:
    if key not in batch:
        raise KeyError(
            f"Il batch non contiene {key!r}. Presenti: {sorted(batch)}"
        )
    return batch[key]


@dataclass(frozen=True)
class PerditaInnesto:
    """Perdita gaussiana delle uscite a 1 km dell'innesto INCA, media sulle variabili.

    Come le teste gaussiane grosse, la media prevista si somma all'ancora diurna del campione; le
    maschere tolgono pixel e scadenze senza INCA. Restituisce il termine pesato e le componenti.
    """

    variabili: tuple[str, ...]
    output_slots: int
    peso: float
    forma: str = "nll"
    # Pesi per variabile dentro la media; assente = 1.
    pesi: Mapping[str, float] = field(default_factory=dict)

    def __call__(
        self, uscita_fine: torch.Tensor, batch: Mapping[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        componenti = {}
        perdita = perdita_gaussiana(self.forma)
        for nome in self.variabili:
            media = blocco_innesto(
                uscita_fine, self.variabili, self.output_slots, nome, "mean"
            ) + batch[chiave_inca("ancora", nome)]
            log_var = blocco_innesto(
                uscita_fine, self.variabili, self.output_slots, nome, "log_var"
            )
            componenti[f"innesto_{nome}"] = perdita(
                media,
                log_var,
                batch[chiave_inca("bersaglio", nome)],
                batch[chiave_inca("maschera", nome)],
            )
        totale = torch.stack(
            [self.pesi.get(nome, 1.0) * componenti[f"innesto_{nome}"] for nome in self.variabili]
        ).mean()
        return self.peso * totale, componenti


__all__ = [
    "ELEVATION_BANDS",
    "FORME_GAUSSIANE",
    "KEY_ELEVATION",
    "KEY_SPATIAL_WEIGHT",
    "KEY_START_SLOT",
    "KEY_TERRA",
    "MAX_LOG_VAR",
    "MIN_LOG_VAR",
    "CompositeLoss",
    "LossBreakdown",
    "PerditaInnesto",
    "elevation_bias_loss",
    "fraction_loss",
    "gaussian_crps",
    "gaussian_crps_punto",
    "gaussian_nll",
    "hurdle_amount_loss",
    "hurdle_occurrence_loss",
    "masked_mean",
    "perdita_gaussiana",
    "pesi_soglie",
    "slot_interval_hours",
    "soft_clamp",
    "spatial_gradient_loss",
    "spectral_amplitude_loss",
    "temporal_tendency_loss",
    "water_budget_loss",
]
