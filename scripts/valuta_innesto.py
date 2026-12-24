"""Valuta le uscite a 1 km dell'innesto INCA contro INCA e contro le stazioni del riquadro.

Per finestra dello split e scadenza confronta, sui pixel del riquadro INCA:

- `innesto`: l'uscita fine, media sull'ancora diurna come in addestramento;
- `grossa`: la griglia grossa della stessa rete interpolata sul pixel, con t2m riportata alla
  quota INCA col gradiente di `dwf.punto` (il prodotto al punto di oggi esteso a ogni pixel;
  td2m non e' un'uscita grossa);
- `riferimento` (con `--riferimento`): lo stesso per un checkpoint senza innesto;
- `persistenza`: INCA all'ultimo ingresso alla stessa ora del giorno (l'ancora della testa fine);
- `rivale` (con `--rivale-1km`): l'uscita fine di un secondo checkpoint con uscite a 1 km.

Ambiti: il riquadro, tre fasce di quota INCA e il pixel di PDI. Poi t2m alle stazioni del
riquadro, per fonte e per quelle entro 10 km da PDI: le uscite fini dal pixel piu' vicino, le
grosse interpolate come in `scripts/verifica_stazioni.py`, tutte riportate alla quota della
stazione; `analisi` e' INCA stessa al pixel, il limite di un'uscita addestrata su INCA. GeoSphere
e Bolzano entrano nell'analisi INCA, ARPAV no: solo ARPAV e' una verifica indipendente. Gli errori
contano solo dove ci sono il vero e tutte le sorgenti; le variazioni dell'MAE dell'innesto hanno
intervalli al 95% jackknife-t a blocchi di giorni, come `scripts/valuta_per_quota.py`. Tabella e
somme per finestra si salvano accanto al checkpoint dell'innesto.

Con `--ingressi-ifs` ogni modello riceve le analisi IFS come in esercizio
(`dwf.data.ingressi_ifs.ingressi_ifs_del_modello`): corrette con lo scarto medio, o grezze con la
correzione mensile accanto e la provenienza 1 se la sua config ha `features.correzione_ifs_canali`.
Un modello con la griglia globale la riceve dalle analisi IFS a 2 gradi (`Config.ifs_globale_path`);
senza `--ingressi-ifs` dall'ERA5 globale.

Due teste a 1 km (`--rivale-1km`, regola (2) di D45 e D46 in agent/DECISIONS.md): la t2m a 1 km
del modello di `--config` contro quella del rivale (la versione con INCA, epoca 52) alle stazioni
ARPAV del riquadro, con la t2m vera all'istante dello slot stimata dalle medie orarie (D43 (1),
`dwf.osservazioni.verita_agli_slot`; senza rivale resta la media oraria della fonte, come nei
numeri pubblicati), sulle coppie con l'osservazione e le due teste. Si giudica con ingressi IFS,
sulle finestre di validazione tutte e con blocchi di 5 giorni (D44), nella lettura decisa
dall'autore a dicembre 2026: passa se il limite superiore dell'intervallo al 95% della variazione
dell'MAE dei giorni 1-3 insieme contro il rivale non supera +1% (limite compreso) e nessuno dei
giorni 1-3 peggiora con un intervallo che esclude lo zero; dove un intervallo non e' stimabile si
giudica sulla stima, come se l'intervallo coincidesse con essa. I giorni 4-5, td2m e vento ai
pixel si riportano, non si giudicano.

Uso:
    python scripts/valuta_innesto.py --config configs/h_6h_5g_innesto.yaml \
        --riferimento configs/h_6h_5g_finale.yaml [--ingressi-ifs]
    python scripts/valuta_innesto.py --config configs/h_6h_5g_grezzi.yaml \
        --rivale-1km configs/h_6h_5g_innesto.yaml --ingressi-ifs
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from dwf.config import Config
from dwf.data.dataset import (
    WeatherWindowDataset,
    build_reader,
    chiama_rete,
    sample_starts,
    split_baselines,
)
from dwf.data.inca import QUOTA_RIFERIMENTO_M, chiave_inca, denormalizza_inca
from dwf.data.ingressi_ifs import ingressi_ifs_del_modello
from dwf.data.stazioni import RAGGIO_TERRA_KM, distanza_km
from dwf.data.topography import quota_in_metri
from dwf.models.window_gist.innesto import UsciteInnesto, blocco_innesto, uscita_grossa
from dwf.neve24 import SLOT_PER_GIORNO
from dwf.osservazioni import leggi_stazioni, valori_agli_slot, verita_agli_slot
from dwf.persistence import load_metadata
from dwf.punto import (
    GRADIENTE_TERMICO_K_PER_M,
    PDI_CENTRO,
    correggi_t2m_per_quota,
    interpola_al_punto,
)
from dwf.registro import registra_esecuzione
from dwf.slots import diurnal_reference_index
from dwf.train import fold_dir, load_checkpoint
from dwf.valutazione_quota import blocchi_di_giorni, intervallo_variazione_relativa

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE))

VARIABILI = ("t2m", "td2m", "u10", "v10", "vento")
VARIABILI_GROSSE = ("t2m", "u10", "v10")
SORGENTI = ("innesto", "grossa", "riferimento", "persistenza", "rivale")
SORGENTI_STAZIONI = (*SORGENTI, "analisi")
FASCE_M = (
    ("quota<1000", -np.inf, 1000.0),
    ("quota 1000-2000", 1000.0, 2000.0),
    ("quota>2000", 2000.0, np.inf),
)
AMBITI = ("riquadro", *(nome for nome, *_ in FASCE_M), "pdi")
FONTI = ("arpav", "bolzano", "geosphere")
# Le stazioni attorno al punto: oggi le tre di fondovalle del Cadore e Sella Ciampigotto (ARPAV).
RAGGIO_PDI_KM = 10.0
GRUPPI_STAZIONI = (*FONTI, "pdi")
# (|errore|, errore, errore^2, conteggio) per gruppo, ultimo asse delle somme.
QUANTITA = ("abs", "err", "quad", "n")
# Oltre questa distanza dal pixel piu' vicino la stazione e' fuori dal riquadro.
DISTANZA_MASSIMA_KM = 1.0
# Regola (2) di D45 e D46: le due teste a 1 km alle stazioni indipendenti, giorni 1-3 giudicati,
# limite superiore dell'intervallo della variazione dell'MAE dei giorni insieme al piu' +1%,
# blocchi di 5 giorni.
SORGENTI_REGOLA = ("innesto", "rivale")
FONTE_REGOLA = "arpav"
GIORNI_REGOLA = 3
TOLLERANZA_REGOLA = 0.01
GIORNI_PER_BLOCCO_REGOLA = 5


class Modello:
    """Checkpoint con lettore e dataset deterministico sulle finestre dello split."""

    def __init__(
        self,
        percorso: Path,
        args: argparse.Namespace,
        radice: Path = RADICE,
        correzione_mensile: str | None = None,
    ) -> None:
        """Con `correzione_mensile` gli ingressi IFS ricevono la correzione di quel file sotto la
        radice dei dati, al posto di quella dell'addestramento."""
        self.config = Config.load(percorso, project_root=radice)
        self.nome = self.config.paths.models_subdir
        self.rete, self.stats, input_layout, self.layout = load_checkpoint(self.config, args.fold)
        self.reader = build_reader(self.config, input_layout)
        self.starts = sample_starts(self.config, args.fold, args.split)[: args.max_windows]
        correzione = None
        if args.ingressi_ifs:
            escluse = set(self.config.features.exclude_input_variables)
            config_ingressi = self.config
            if correzione_mensile is not None:
                nuova = {"correzione_ifs_mensile": correzione_mensile}
                config_ingressi = self.config.model_copy(
                    update={"features": self.config.features.model_copy(update=nuova)}
                )
            self.reader, correzione = ingressi_ifs_del_modello(
                config_ingressi,
                self.reader,
                [nome for nome in input_layout.dynamic_variables if nome not in escluse],
                correzione=self.config.ifs_correction_path,
            )
            self.starts = self.reader.inizi_coperti(self.starts)
        self.dataset = WeatherWindowDataset(
            self.config,
            input_layout,
            self.stats,
            self.starts,
            self.reader,
            crop_size=None,
            crops_per_window=1,
            seed=self.config.training.seed,
            deterministic_crops=True,
            correzione_ifs=correzione,
            ingressi_ifs=args.ingressi_ifs,
        )
        self.rete.eval()

    def prevedi(
        self, posizione: int
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor | UsciteInnesto, torch.Tensor]:
        """Campione, uscita della rete e previsione grossa normalizzata, sull'ancora diurna."""
        campione = self.dataset[posizione]
        _, riferimenti = split_baselines(campione)
        uscita = chiama_rete(self.rete, campione, aggiungi_lotto=True)
        previsione = self.layout.apply_anchor(
            uscita_grossa(uscita),
            {chiave: valore.unsqueeze(0) for chiave, valore in riferimenti.items()},
        )
        return campione, uscita, previsione

    def esegui(
        self, posizione: int
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor | UsciteInnesto, dict[str, np.ndarray]]:
        """Campione, uscita della rete e campi grossi fisici `(scadenza, lat, lon)`."""
        campione, uscita, previsione = self.prevedi(posizione)
        campi = {
            nome: self.stats.denormalize(
                nome, self.layout.select(previsione, nome, "mean")[0].numpy()
            )
            for nome in VARIABILI_GROSSE
        }
        return campione, uscita, campi

    def uscite_fini(
        self,
        campione: dict[str, torch.Tensor],
        uscita: UsciteInnesto,
        bersagli: tuple[str, ...],
        n_uscita: int,
    ) -> dict[str, np.ndarray]:
        """Uscite a 1 km `(scadenza, y, x)` nelle unita' INCA, sull'ancora diurna come in
        addestramento."""
        return {
            nome: denormalizza_inca(
                nome,
                blocco_innesto(uscita.fine, bersagli, n_uscita, nome, "mean")[0].numpy()
                + campione[chiave_inca("ancora", nome)].numpy(),
                self.stats,
            )
            for nome in bersagli
        }


def ai_pixel(campo: np.ndarray, righe: np.ndarray, colonne: np.ndarray) -> np.ndarray:
    """Interpolazione bilineare di `(..., lat, lon)` nelle posizioni frazionarie dei pixel."""
    riga = np.floor(righe).astype(np.int64)
    colonna = np.floor(colonne).astype(np.int64)
    peso_riga = righe - riga
    peso_colonna = colonne - colonna
    return (
        campo[..., riga, colonna] * (1.0 - peso_riga) * (1.0 - peso_colonna)
        + campo[..., riga + 1, colonna] * peso_riga * (1.0 - peso_colonna)
        + campo[..., riga, colonna + 1] * (1.0 - peso_riga) * peso_colonna
        + campo[..., riga + 1, colonna + 1] * peso_riga * peso_colonna
    )


def pixel_vicino(
    lat_pixel: np.ndarray, lon_pixel: np.ndarray, lat: float, lon: float
) -> tuple[tuple[int, int], float]:
    """Indice `(y, x)` del pixel piu' vicino e distanza in km (equirettangolare)."""
    coseno = np.cos(np.radians((lat_pixel + lat) / 2.0))
    distanze = RAGGIO_TERRA_KM * np.hypot(
        np.radians(lat_pixel - lat), np.radians(lon_pixel - lon) * coseno
    )
    indice = np.unravel_index(int(np.argmin(distanze)), distanze.shape)
    return (int(indice[0]), int(indice[1])), float(distanze[indice])


def somme_errori(previsto: np.ndarray, vero: np.ndarray, maschera: np.ndarray) -> np.ndarray:
    """`(scadenza, quantita')` sui pixel di `maschera` `(scadenza, ...)`."""
    errore = np.where(maschera, previsto - vero, 0.0)
    assi = tuple(range(1, errore.ndim))
    return np.stack(
        [
            np.abs(errore).sum(axis=assi),
            errore.sum(axis=assi),
            (errore**2).sum(axis=assi),
            maschera.sum(axis=assi),
        ],
        axis=-1,
    )


def per_giorno(somme: np.ndarray) -> np.ndarray:
    """Somme `(finestra, scadenza, ...)` raccolte per giorno di scadenza."""
    finestre, scadenze = somme.shape[:2]
    return somme.reshape(
        finestre, scadenze // SLOT_PER_GIORNO, SLOT_PER_GIORNO, *somme.shape[2:]
    ).sum(axis=2)


def _rapporto(numeratore: np.ndarray, denominatore: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denominatore > 0, numeratore / np.maximum(denominatore, 1), np.nan)


def stampa_ambito(
    titolo: str,
    somme: np.ndarray,
    sorgenti: tuple[str, ...],
    variabili: tuple[str, ...],
    blocchi: np.ndarray,
) -> list[list]:
    """MAE per giorno e confronti appaiati dell'innesto; `somme` e' (finestra, giorno, sorgente,
    variabile, quantita'). Restituisce le righe della tabella."""
    totale = somme.sum(axis=0)
    giorni = totale.shape[0]
    righe = []
    print(f"\n== {titolo}: MAE per giorno di scadenza, bias e n sull'intera scadenza")
    for posizione_variabile, variabile in enumerate(variabili):
        for posizione_sorgente, sorgente in enumerate(sorgenti):
            valori = totale[:, posizione_sorgente, posizione_variabile]
            if valori[:, 3].sum() == 0:
                continue
            mae = _rapporto(valori[:, 0], valori[:, 3])
            complessivo = valori.sum(axis=0)
            bias = complessivo[1] / complessivo[3]
            print(
                f"{variabile:<6} {sorgente:<12} "
                + " ".join(f"g{giorno + 1} {mae[giorno]:6.3f}" for giorno in range(giorni))
                + f" | bias {bias:+.3f} n {int(complessivo[3])}"
            )
            for giorno in [*range(giorni), None]:
                parte = valori[giorno] if giorno is not None else complessivo
                righe.append(
                    [
                        titolo,
                        variabile,
                        sorgente,
                        "tutti" if giorno is None else giorno + 1,
                        float(_rapporto(parte[0], parte[3])),
                        float(_rapporto(parte[1], parte[3])),
                        float(np.sqrt(_rapporto(parte[2], parte[3]))),
                        int(parte[3]),
                    ]
                )
    innesto = sorgenti.index("innesto")
    for posizione_variabile, variabile in enumerate(variabili):
        for posizione_sorgente, sorgente in enumerate(sorgenti):
            if sorgente in ("innesto", "analisi"):
                continue
            coppia = [
                somme[:, :, innesto, posizione_variabile],
                somme[:, :, posizione_sorgente, posizione_variabile],
            ]
            if coppia[1][..., 3].sum() == 0:
                continue
            basso, alto = intervallo_variazione_relativa(
                coppia[0][..., [0, 3]], coppia[1][..., [0, 3]], blocchi
            )
            puntuale = _rapporto(
                coppia[0].sum(axis=0)[:, 0], coppia[0].sum(axis=0)[:, 3]
            ) / _rapporto(coppia[1].sum(axis=0)[:, 0], coppia[1].sum(axis=0)[:, 3])
            print(
                f"{variabile:<6} innesto/{sorgente:<12} "
                + " | ".join(
                    f"g{giorno + 1} {100 * (puntuale[giorno] - 1):+.1f}% "
                    f"[{100 * basso[giorno]:+.1f}, {100 * alto[giorno]:+.1f}]"
                    for giorno in range(giorni)
                )
            )
    return righe


def _percento(valore: float, cifre: int = 1) -> str:
    return f"{100 * valore:+.{cifre}f}%" if math.isfinite(valore) else "-"


def confronto_teste(nuovo: np.ndarray, rivale: np.ndarray, blocchi: np.ndarray) -> dict[str, Any]:
    """MAE delle due teste da somme `(finestra, quantita')` sulle stesse coppie, variazione
    nuovo/rivale - 1 e il suo intervallo al 95% jackknife-t a blocchi (D44)."""
    totali = nuovo.sum(axis=0), rivale.sum(axis=0)
    mae = [float(_rapporto(totale[0], totale[3])) for totale in totali]
    basso, alto = intervallo_variazione_relativa(nuovo[:, [0, 3]], rivale[:, [0, 3]], blocchi)
    with np.errstate(divide="ignore", invalid="ignore"):
        variazione = float(np.float64(mae[0]) / np.float64(mae[1]) - 1.0)
    return {
        "mae_nuovo": mae[0],
        "mae_rivale": mae[1],
        "variazione": variazione,
        "basso": float(basso),
        "alto": float(alto),
        "coppie": int(totali[0][3]),
    }


def _stimabile(voce: dict[str, Any]) -> bool:
    return math.isfinite(voce["basso"]) and math.isfinite(voce["alto"])


def giudica_insieme(voce: dict[str, Any]) -> dict[str, Any]:
    """`voce` di `confronto_teste` sui giorni 1-3 insieme con il limite giudicato e il verdetto:
    rispettata se il limite superiore dell'intervallo non supera `TOLLERANZA_REGOLA`, limite
    compreso; con l'intervallo non stimabile vale la stima. Una stima non calcolabile non passa."""
    stimabile = _stimabile(voce)
    limite = voce["alto"] if stimabile else voce["variazione"]
    rispettata = math.isfinite(limite) and limite <= TOLLERANZA_REGOLA
    if not math.isfinite(limite):
        verdetto = "non valutabile: stima non calcolabile"
    else:
        quale = "limite superiore" if stimabile else "stima"
        confronto = "<=" if rispettata else ">"
        verdetto = (
            f"{quale} {_percento(limite, 2)} {confronto} {_percento(TOLLERANZA_REGOLA, 2)}: "
            + ("entro l'1%" if rispettata else "oltre l'1%")
        )
    return {
        **voce,
        "stimabile": stimabile,
        "limite": limite,
        "rispettata": rispettata,
        "verdetto": verdetto,
    }


def giudica_giorno(voce: dict[str, Any]) -> dict[str, Any]:
    """`voce` di `confronto_teste` su uno dei giorni 1-3 con il limite giudicato e il verdetto:
    peggiore se il limite inferiore dell'intervallo e' sopra lo zero; con l'intervallo non
    stimabile vale la stima. Una stima non calcolabile non passa."""
    stimabile = _stimabile(voce)
    limite = voce["basso"] if stimabile else voce["variazione"]
    rispettata = math.isfinite(limite) and limite <= 0.0
    if not math.isfinite(limite):
        verdetto = "non valutabile: stima non calcolabile"
    elif rispettata:
        verdetto = "non peggiore"
    else:
        quale = "limite inferiore" if stimabile else "stima"
        verdetto = f"peggiore: {quale} {_percento(limite, 2)} sopra lo zero"
    return {
        **voce,
        "stimabile": stimabile,
        "limite": limite,
        "rispettata": rispettata,
        "verdetto": verdetto,
    }


def esito_regola_due(nuovo: np.ndarray, rivale: np.ndarray, blocchi: np.ndarray) -> dict[str, Any]:
    """Regola (2) di D45 e D46, nella lettura dell'autore di dicembre 2026, da somme
    `(finestra, giorno, quantita')` della t2m a 1 km alle stazioni ARPAV, appaiate: passa se i
    giorni 1-`GIORNI_REGOLA` insieme rispettano l'1% (`giudica_insieme`) e nessuno di quei giorni
    e' peggiore (`giudica_giorno`). Gli altri giorni si riportano senza giudizio."""
    insieme = giudica_insieme(
        confronto_teste(
            nuovo[:, :GIORNI_REGOLA].sum(axis=1), rivale[:, :GIORNI_REGOLA].sum(axis=1), blocchi
        )
    )
    giorni = [
        giudica_giorno(confronto_teste(nuovo[:, giorno], rivale[:, giorno], blocchi))
        for giorno in range(GIORNI_REGOLA)
    ]
    riportati = [
        confronto_teste(nuovo[:, giorno], rivale[:, giorno], blocchi)
        for giorno in range(GIORNI_REGOLA, nuovo.shape[1])
    ]
    mancate = []
    if not insieme["rispettata"]:
        mancate.append(f"giorni 1-{GIORNI_REGOLA} insieme, {insieme['verdetto']}")
    mancate += [
        f"giorno {numero}, {voce['verdetto']}"
        for numero, voce in enumerate(giorni, start=1)
        if not voce["rispettata"]
    ]
    return {
        "insieme": insieme,
        "giorni": giorni,
        "riportati": riportati,
        "passa": not mancate,
        "mancate": mancate,
    }


def fuori_dalla_regola(args: argparse.Namespace) -> list[str]:
    """Perche' il confronto delle due teste non e' quello della regola (2); vuota se lo e'."""
    motivi = []
    if not args.ingressi_ifs:
        motivi.append("servono gli ingressi IFS (--ingressi-ifs)")
    if args.split != "val":
        motivi.append("si giudica sulla validazione")
    if args.max_windows is not None:
        motivi.append("si giudica su tutte le finestre (senza --max-windows)")
    if args.giorni_per_blocco != GIORNI_PER_BLOCCO_REGOLA:
        motivi.append(f"si giudica con blocchi di {GIORNI_PER_BLOCCO_REGOLA} giorni")
    return motivi


def stampa_regola_due(
    esito: dict[str, Any], nuovo: str, rivale: str, fuori_regola: list[str]
) -> None:
    """Per i giorni 1-3 insieme, per ognuno di essi e per i giorni riportati: MAE delle due teste,
    stima della variazione, intervallo (o la stima, se non stimabile) e verdetto; l'esito solo se
    il confronto e' quello della regola, altrimenti perche' resta descrittivo."""
    print(
        f"\n== regola (2) di D45 e D46: t2m a 1 km di {nuovo} contro {rivale} alle stazioni "
        f"{FONTE_REGOLA.upper()}, verita' all'istante dello slot (D43 (1)), coppie con "
        "l'osservazione e le due teste; variazione nuovo/rivale - 1 con IC 95% jackknife-t a "
        f"blocchi. Giorni 1-{GIORNI_REGOLA} insieme: limite superiore al piu' "
        f"{_percento(TOLLERANZA_REGOLA, 2)}; nessun giorno 1-{GIORNI_REGOLA} peggiore con l'IC "
        "sopra lo zero; IC non stimabile: si usa la stima (lettura dell'autore di dicembre 2026)"
    )
    righe = [(f"giorni 1-{GIORNI_REGOLA} insieme", esito["insieme"], esito["insieme"]["verdetto"])]
    righe += [
        (f"giorno {numero}", voce, voce["verdetto"])
        for numero, voce in enumerate(esito["giorni"], start=1)
    ]
    righe += [
        (f"giorno {numero}", voce, "riportato, non giudicato")
        for numero, voce in enumerate(esito["riportati"], start=GIORNI_REGOLA + 1)
    ]
    for titolo, voce, verdetto in righe:
        intervallo = (
            f"IC 95% [{_percento(voce['basso'], 2)}, {_percento(voce['alto'], 2)}]"
            if _stimabile(voce)
            else "IC 95% non stimabile: si usa la stima"
        )
        print(
            f"{titolo:<20} MAE {voce['mae_nuovo']:.3f} contro {voce['mae_rivale']:.3f} C su "
            f"{voce['coppie']} coppie: stima {_percento(voce['variazione'], 2)}, {intervallo}; "
            f"{verdetto}"
        )
    if fuori_regola:
        print(f"descrittivo, non e' il giudizio della regola: {'; '.join(fuori_regola)}")
    elif esito["passa"]:
        print("ESITO REGOLA (2): PASSA")
    else:
        print(f"ESITO REGOLA (2): NON PASSA ({'; '.join(esito['mancate'])})")


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True, help="checkpoint con l'innesto")
    parser.add_argument("--riferimento", type=Path, default=None, help="checkpoint senza innesto")
    parser.add_argument(
        "--rivale-1km",
        type=Path,
        default=None,
        help="secondo checkpoint con uscite a 1 km: le due teste a confronto (regola (2) di D45 e "
        "D46, rivale la versione con INCA)",
    )
    parser.add_argument("--fold", type=int, default=94)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--stazioni", type=Path, default=RADICE / "datasets" / "stazioni")
    parser.add_argument("--giorni-per-blocco", type=int, default=GIORNI_PER_BLOCCO_REGOLA)
    parser.add_argument(
        "--ingressi-ifs",
        action="store_true",
        help="ingressi dalle analisi IFS come in esercizio (corrette, o grezze con la correzione "
        "accanto), invece che da ERA5",
    )
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    modello = Modello(args.config, args)
    config = modello.config
    if not config.features.include_inca or not config.features.inca_bersagli:
        raise SystemExit(f"{args.config}: nessuna uscita a 1 km da valutare")
    riferimento = Modello(args.riferimento, args) if args.riferimento is not None else None
    if riferimento is not None and riferimento.starts != modello.starts:
        raise SystemExit(f"{args.riferimento}: finestre diverse, confronto non appaiato")
    reader, starts = modello.reader, modello.starts
    bersagli = tuple(config.features.inca_bersagli)
    rivale = Modello(args.rivale_1km, args) if args.rivale_1km is not None else None
    if rivale is not None:
        if rivale.starts != starts:
            raise SystemExit(f"{args.rivale_1km}: finestre diverse, confronto non appaiato")
        fini_rivale = tuple(rivale.config.features.inca_bersagli)
        if not rivale.config.features.include_inca or fini_rivale != bersagli:
            raise SystemExit(
                f"{args.rivale_1km}: uscite a 1 km {list(fini_rivale)}, attese {list(bersagli)}"
            )
        stessi_pixel = all(
            np.array_equal(sua, nostra)
            for sua, nostra in zip(
                rivale.reader.geometria_inca[:2], reader.geometria_inca[:2], strict=True
            )
        )
        if rivale.config.windows != config.windows or not stessi_pixel:
            raise SystemExit(f"{args.rivale_1km}: slot o pixel a 1 km diversi da {args.config}")
    n_ingresso, n_uscita = config.windows.input_slots, config.windows.output_slots
    indici_diurni = [
        diurnal_reference_index(scadenza, n_ingresso, config.time.slots_per_day)
        for scadenza in range(n_uscita)
    ]

    righe_pixel, colonne_pixel, _ = reader.geometria_inca
    latitudini, longitudini = reader.latitudes, reader.longitudes
    passo_griglia = float(latitudini[0] - latitudini[1])
    lat_pixel = float(latitudini[0]) - righe_pixel.astype(np.float64) * passo_griglia
    lon_pixel = float(longitudini[0]) + colonne_pixel.astype(np.float64) * passo_griglia
    quota_inca = reader.statici_inca[0] * 1000.0 + QUOTA_RIFERIMENTO_M
    quota_griglia = quota_in_metri(reader.static["z"])
    scarto_quota = quota_inca - ai_pixel(quota_griglia, righe_pixel, colonne_pixel)
    (pdi_y, pdi_x), pdi_km = pixel_vicino(lat_pixel, lon_pixel, *PDI_CENTRO)
    maschere = [np.ones(quota_inca.shape, dtype=bool)]
    maschere += [(quota_inca >= basso) & (quota_inca < alto) for _, basso, alto in FASCE_M]
    pdi = np.zeros(quota_inca.shape, dtype=bool)
    pdi[pdi_y, pdi_x] = True
    maschere.append(pdi)

    istanti_previsti = sorted(
        {
            reader.valid_time(inizio + n_ingresso + passo)
            for inizio in starts
            for passo in range(n_uscita)
        }
    )
    colonna_istante = {istante: indice for indice, istante in enumerate(istanti_previsti)}
    stazioni = []
    for stazione, tabella in leggi_stazioni(args.stazioni).items():
        (riga, colonna), km = pixel_vicino(lat_pixel, lon_pixel, stazione.lat, stazione.lon)
        if km > DISTANZA_MASSIMA_KM or stazione.fonte not in FONTI:
            continue
        # Con le due teste la verita' della regola (2): la t2m all'istante dello slot (D43 (1)).
        if rivale is not None:
            osservate, _ = verita_agli_slot(tabella, istanti_previsti, stazione.fonte)
        else:
            osservate, _ = valori_agli_slot(tabella, istanti_previsti)
        if not np.isfinite(osservate).any():
            continue
        quota_punto = float(
            interpola_al_punto(quota_griglia, latitudini, longitudini, stazione.lat, stazione.lon)
        )
        gruppi = [GRUPPI_STAZIONI.index(stazione.fonte)]
        if distanza_km(*PDI_CENTRO, stazione.lat, stazione.lon) <= RAGGIO_PDI_KM:
            gruppi.append(GRUPPI_STAZIONI.index("pdi"))
        stazioni.append((stazione, riga, colonna, quota_punto, osservate, gruppi))
    conteggio_gruppi = {
        gruppo: sum(GRUPPI_STAZIONI.index(gruppo) in s[5] for s in stazioni)
        for gruppo in GRUPPI_STAZIONI
    }
    vicine = sorted(s[0].nome for s in stazioni if GRUPPI_STAZIONI.index("pdi") in s[5])
    print(
        f"{modello.nome}{'[ifs]' if args.ingressi_ifs else ''}: {len(starts)} finestre "
        f"({reader.valid_time(starts[0] + n_ingresso - 1):%d/%m/%Y} - "
        f"{reader.valid_time(starts[-1] + n_ingresso - 1):%d/%m/%Y}), riquadro "
        f"{quota_inca.shape[0]}x{quota_inca.shape[1]} pixel, PDI al pixel ({pdi_y}, {pdi_x}) "
        f"a {pdi_km:.2f} km e {quota_inca[pdi_y, pdi_x]:.0f} m; stazioni nel riquadro "
        + ", ".join(f"{gruppo} {numero}" for gruppo, numero in conteggio_gruppi.items())
        + f" (entro {RAGGIO_PDI_KM:.0f} km da PDI: {', '.join(vicine)})"
    )
    if rivale is not None:
        epoche = [
            (testa.nome, load_metadata(fold_dir(testa.config, args.fold)).get("epoch"))
            for testa in (modello, rivale)
        ]
        print("due teste a 1 km: " + ", ".join(f"{nome} epoca {epoca}" for nome, epoca in epoche))

    somme_pixel = np.zeros((len(starts), n_uscita, len(AMBITI), len(SORGENTI), len(VARIABILI), 4))
    somme_stazioni = np.zeros(
        (len(starts), n_uscita, len(GRUPPI_STAZIONI), len(SORGENTI_STAZIONI), 1, 4)
    )
    somme_regola = np.zeros((len(starts), n_uscita, len(SORGENTI_REGOLA), 4))
    inizio_tempo = time.perf_counter()
    for posizione, inizio in enumerate(starts):
        campione, uscita, grossi = modello.esegui(posizione)
        valori = reader.inca(inizio, n_ingresso + n_uscita, bersagli)
        fini = modello.uscite_fini(campione, uscita, bersagli, n_uscita)
        sorgenti: dict[str, dict[str, np.ndarray]] = {
            "innesto": fini,
            "persistenza": {nome: valori[nome][indici_diurni] for nome in bersagli},
        }
        if rivale is not None:
            campione_rivale, uscita_rivale, _ = rivale.esegui(posizione)
            sorgenti["rivale"] = rivale.uscite_fini(
                campione_rivale, uscita_rivale, bersagli, n_uscita
            )
        vero = {nome: valori[nome][n_ingresso:] for nome in bersagli}
        grossi_riferimento = riferimento.esegui(posizione)[2] if riferimento is not None else None
        for sorgente, campi in (("grossa", grossi), ("riferimento", grossi_riferimento)):
            if campi is None:
                continue
            sorgenti[sorgente] = {
                nome: ai_pixel(campi[nome], righe_pixel, colonne_pixel) for nome in VARIABILI_GROSSE
            }
            sorgenti[sorgente]["t2m"] = sorgenti[sorgente]["t2m"] + (
                GRADIENTE_TERMICO_K_PER_M * scarto_quota
            )
        for campi in (*sorgenti.values(), vero):
            if "u10" in campi and "v10" in campi:
                campi["vento"] = np.hypot(campi["u10"], campi["v10"])

        for posizione_variabile, variabile in enumerate(VARIABILI):
            presenti = [s for s in SORGENTI if s in sorgenti and variabile in sorgenti[s]]
            valido = np.isfinite(vero[variabile])
            for sorgente in presenti:
                valido &= np.isfinite(sorgenti[sorgente][variabile])
            for posizione_ambito, maschera in enumerate(maschere):
                for sorgente in presenti:
                    somme_pixel[
                        posizione,
                        :,
                        posizione_ambito,
                        SORGENTI.index(sorgente),
                        posizione_variabile,
                    ] = somme_errori(
                        sorgenti[sorgente][variabile], vero[variabile], valido & maschera
                    )

        colonne_tempo = [
            colonna_istante[reader.valid_time(inizio + n_ingresso + passo)]
            for passo in range(n_uscita)
        ]
        for stazione, riga, colonna, quota_punto, osservate, gruppi in stazioni:
            correzione = GRADIENTE_TERMICO_K_PER_M * (stazione.quota_m - quota_inca[riga, colonna])
            serie = {
                "innesto": fini["t2m"][:, riga, colonna] + correzione,
                "persistenza": sorgenti["persistenza"]["t2m"][:, riga, colonna] + correzione,
                "analisi": vero["t2m"][:, riga, colonna] + correzione,
            }
            if "rivale" in sorgenti:
                serie["rivale"] = sorgenti["rivale"]["t2m"][:, riga, colonna] + correzione
            for sorgente, campi in (("grossa", grossi), ("riferimento", grossi_riferimento)):
                if campi is not None:
                    serie[sorgente] = correggi_t2m_per_quota(
                        interpola_al_punto(
                            campi["t2m"], latitudini, longitudini, stazione.lat, stazione.lon
                        ),
                        quota_punto,
                        stazione.quota_m,
                    )
            osservato = osservate[colonne_tempo]
            valido = np.isfinite(osservato)
            for valori_serie in serie.values():
                valido &= np.isfinite(valori_serie)
            for sorgente, valori_serie in serie.items():
                somme = somme_errori(valori_serie, osservato, valido)
                for gruppo in gruppi:
                    somme_stazioni[posizione, :, gruppo, SORGENTI_STAZIONI.index(sorgente), 0] += (
                        somme
                    )
            if "rivale" in serie and stazione.fonte == FONTE_REGOLA:
                coppie = np.isfinite(osservato)
                for sorgente in SORGENTI_REGOLA:
                    coppie &= np.isfinite(serie[sorgente])
                for indice, sorgente in enumerate(SORGENTI_REGOLA):
                    somme_regola[posizione, :, indice] += somme_errori(
                        serie[sorgente], osservato, coppie
                    )
        if posizione == 0 or (posizione + 1) % 20 == 0:
            print(
                f"  {posizione + 1}/{len(starts)} finestre, "
                f"{time.perf_counter() - inizio_tempo:.0f} s",
                flush=True,
            )

    suffisso = f"{args.split}{'_ifs' if args.ingressi_ifs else ''}"
    if rivale is not None:
        suffisso += f"_contro_{rivale.nome}"
    destinazione = fold_dir(config, args.fold)
    np.savez_compressed(
        destinazione / f"valutazione_innesto_{suffisso}.npz",
        starts=np.asarray(starts),
        somme_pixel=somme_pixel,
        somme_stazioni=somme_stazioni,
        ambiti=np.asarray(AMBITI),
        sorgenti=np.asarray(SORGENTI),
        sorgenti_stazioni=np.asarray(SORGENTI_STAZIONI),
        variabili=np.asarray(VARIABILI),
        gruppi_stazioni=np.asarray(GRUPPI_STAZIONI),
        quantita=np.asarray(QUANTITA),
        **(
            {}
            if rivale is None
            else {"somme_regola": somme_regola, "sorgenti_regola": np.asarray(SORGENTI_REGOLA)}
        ),
    )

    istanti = [reader.valid_time(inizio + n_ingresso - 1) for inizio in starts]
    blocchi = blocchi_di_giorni(istanti, args.giorni_per_blocco)
    print(
        f"\nintervalli al 95% jackknife-t: {np.unique(blocchi).size} blocchi da "
        f"{args.giorni_per_blocco} giorni; variazione dell'MAE dell'innesto contro "
        "ciascuna sorgente (negativa = innesto meglio)"
    )
    righe = []
    giornaliere_pixel = per_giorno(somme_pixel)
    for posizione_ambito, ambito in enumerate(AMBITI):
        righe += stampa_ambito(
            f"pixel/{ambito}",
            giornaliere_pixel[:, :, posizione_ambito],
            SORGENTI,
            VARIABILI,
            blocchi,
        )
    giornaliere_stazioni = per_giorno(somme_stazioni)
    for posizione_gruppo, gruppo in enumerate(GRUPPI_STAZIONI):
        if conteggio_gruppi[gruppo]:
            righe += stampa_ambito(
                f"stazioni/{gruppo}",
                giornaliere_stazioni[:, :, posizione_gruppo],
                SORGENTI_STAZIONI,
                ("t2m",),
                blocchi,
            )
    tabella = destinazione / f"valutazione_innesto_{suffisso}.csv"
    with tabella.open("w", newline="", encoding="utf-8") as file:
        scrittore = csv.writer(file)
        scrittore.writerow(
            ["ambito", "variabile", "sorgente", "giorno", "mae", "bias", "rmse", "n"]
        )
        scrittore.writerows(righe)
    if rivale is not None:
        regola = per_giorno(somme_regola)
        stampa_regola_due(
            esito_regola_due(regola[:, :, 0], regola[:, :, 1], blocchi),
            modello.nome,
            rivale.nome,
            fuori_dalla_regola(args),
        )
    print(f"\ntabella: {tabella}")


if __name__ == "__main__":
    with registra_esecuzione("valuta_innesto"):
        main()
