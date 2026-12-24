"""Confronta la nostra rete con IFS HRES (base) e AIFS Single (bersaglio) da 1 a 5 giorni.

Prima servono le corse di ECMWF misurate da `scripts/scarica_confronto_ecmwf.py`. Con `--config` la
rete prevede dagli stessi T0 e si misura con le stesse formule (`dwf.confronto_ecmwf`), poi esce il
rapporto; senza `--config` il rapporto confronta solo AIFS con IFS, cioe' dice quanto e' alta
l'asticella.

La rete riceve le analisi IFS come in esercizio (`--ingressi era5` usa ERA5, che pero' al T0 ha gia'
visto osservazioni successive: non e' un confronto alla pari); nel test la correzione verso ERA5 che
le accompagna deve essere stimata senza quel periodo (`CORREZIONE_DEL_TEST`). I tre giudici, con chi
favoriscono, sono in `dwf.confronto_ecmwf`. Alle stazioni la t2m di ogni modello si interpola e si
porta dalla quota della sua orografia a quella della stazione con lo stesso gradiente; la
temperatura vera e' quella all'istante della scadenza (D43). Le variazioni sono appaiate sugli
stessi T0, con intervalli al 95% jackknife-t a blocchi di `--giorni-per-blocco` giorni (D44):
"meglio" o "peggio" solo se l'intervallo sta tutto da una parte dello zero. E' una misura, non una
regola di promozione.

La rete da' probabilita' e valori attesi, IFS e AIFS Single una sola corsa: il Brier la avvantaggia
per costruzione, l'ETS della pioggia in 24 ore no. Il rapporto riporta anche il dettaglio spaziale:
un campo piu' liscio del vero abbassa MAE e RMSE senza essere una previsione migliore.

Il rapporto (`rapporto.md`) e tutti i numeri per giorno e gruppo (`rapporto.csv`) si scrivono
accanto ai pesi in `confronto_ecmwf_<ingressi>_<split>/`, o senza la rete in
`datasets/confronto_ecmwf/rapporto_<split>/`.

Uso:
    python scripts/confronta_ecmwf.py
    python scripts/confronta_ecmwf.py --config configs/h_6h_5g_globale_crps.yaml --nome A27
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from dwf.config import Config
from dwf.confronto_ecmwf import (
    CAMPI_ALLE_STAZIONI,
    GIORNI,
    MISURE_PER_GIUDICE,
    MODELLI_ECMWF,
    QUANTITA,
    SCADENZE_ORE,
    T2M_MAE,
    T2M_RMSE,
    Dominio,
    Misura,
    VeritaSullaGriglia,
    bias_di_frequenza,
    conteggi_24h_alle_stazioni,
    esito,
    ets,
    leggi_corsa,
    leggi_dominio,
    leggi_stazioni_dei_punti,
    misura_corsa,
    percorso_corsa,
    raccogli_giorni,
    salva_corsa,
    senza_errore_medio,
    somme_alle_stazioni,
    t2m_alla_quota,
    variazione,
)
from dwf.data.stazioni import distanza_km, salva_atomico
from dwf.neve24 import SOGLIE_MM
from dwf.osservazioni import (
    FONTI_CON_MEDIE_ORARIE,
    Stazione,
    leggi_arpav,
    serie_meteoswiss,
    verita_agli_slot,
)
from dwf.punto import PDI_CENTRO
from dwf.registro import registra_esecuzione
from dwf.valutazione_quota import FASCE_QUOTA_M, blocchi_di_giorni, intervallo_jackknife_t

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE))

CARTELLA = "confronto_ecmwf"
BASE, BERSAGLIO = "ifs", "aifs"
RETE, RETE_1KM = "rete", "rete_1km"
ORIGINE_SLOT = datetime(2002, 1, 1)
RAGGIO_PDI_KM = 10.0
# Correzione mensile IFS -> ERA5 per gli ingressi del test, sotto la radice dei dati: quella
# dell'addestramento e' stimata anche sui mesi del test.
CORREZIONE_DEL_TEST = "correzione_ifs_era5_mensile_senza_test.npz"
# Oltre questa distanza dal pixel piu' vicino la stazione e' fuori dalle uscite a 1 km.
DISTANZA_MASSIMA_KM = 1.0
TEMPI = (*(f"giorno {giorno}" for giorno in range(1, GIORNI + 1)), f"giorni 1-{GIORNI}")
GRUPPI_IN_EVIDENZA = {
    "stazioni": ("tutte", "arpav", "pdi"),
    "stazioni_1km": ("riquadro", "pdi"),
    "era5": ("dominio/tutte", "dolomiti/tutte"),
    "analisi_ifs": ("dominio/tutte", "dolomiti/tutte"),
}
TITOLI = {
    "stazioni": "Stazioni (giudice neutrale)",
    "stazioni_senza_errore_medio": "Stazioni, tolto a ogni modello il suo errore medio locale",
    "stazioni_1km": "Stazioni dentro il riquadro delle uscite a 1 km",
    "era5": "Griglia contro ERA5 (favorisce la nostra rete)",
    "analisi_ifs": "Griglia contro l'analisi IFS (favorisce ECMWF)",
}


class Giudizio(NamedTuple):
    """Le somme degli errori di ogni modello secondo un giudice, sulle stesse finestre:
    modello -> `(finestra, tempo di TEMPI, gruppo, QUANTITA)`."""

    chiave: str
    gruppi: tuple[str, ...]
    misure: tuple[Misura, ...]
    somme: dict[str, np.ndarray]


# --------------------------------------------------------------------------- #
# La nostra rete
# --------------------------------------------------------------------------- #


def campi_della_rete(previsione: Any, layout: Any, stats: Any) -> dict[str, np.ndarray]:
    """L'uscita grossa della rete nei `dwf.confronto_ecmwf.CAMPI`, come in `dwf.predict`: pioggia e
    neve sono valori attesi (quantita' condizionata per probabilita', per la frazione di neve)."""
    import torch

    def sigmoide(variabile: str, componente: str) -> np.ndarray:
        return torch.sigmoid(layout.select(previsione, variabile, componente))[0].numpy()

    def media(nome: str) -> np.ndarray:
        attesa = layout.media_prevista(previsione, nome, stats)[0].numpy()
        return stats.denormalize(nome, attesa).astype(np.float32)

    probabilita = sigmoide("tp", "occurrence_logit")
    quantita = stats.denormalize("tp", layout.select(previsione, "tp", "amount")[0].numpy())
    pioggia = (1000.0 * np.maximum(quantita, 0.0) * probabilita).astype(np.float32)
    return {
        "t2m": media("t2m"),
        "u10": media("u10"),
        "v10": media("v10"),
        "tcc": np.clip(media("tcc"), 0.0, 1.0),
        "tp6": pioggia,
        "sf6": pioggia * sigmoide("sf", "fraction_logit"),
        "p_tp": probabilita,
    }


class PuntiFini(NamedTuple):
    """Il pixel delle uscite a 1 km piu' vicino a ogni stazione, e la sua quota."""

    dentro: np.ndarray
    righe: np.ndarray
    colonne: np.ndarray
    quota_m: np.ndarray


def punti_fini(reader: Any, stazioni: Sequence[Stazione]) -> PuntiFini:
    """I pixel del riquadro INCA per le stazioni; `dentro` e' falso oltre `DISTANZA_MASSIMA_KM`."""
    from dwf.data.inca import QUOTA_RIFERIMENTO_M
    from scripts.valuta_innesto import pixel_vicino

    righe, colonne, _ = reader.geometria_inca
    passo = float(reader.latitudes[0] - reader.latitudes[1])
    lat = float(reader.latitudes[0]) - righe.astype(np.float64) * passo
    lon = float(reader.longitudes[0]) + colonne.astype(np.float64) * passo
    quota = reader.statici_inca[0] * 1000.0 + QUOTA_RIFERIMENTO_M
    vicini = [pixel_vicino(lat, lon, stazione.lat, stazione.lon) for stazione in stazioni]
    indici = np.array([indice for indice, _ in vicini])
    return PuntiFini(
        np.array([km <= DISTANZA_MASSIMA_KM for _, km in vicini]),
        indici[:, 0],
        indici[:, 1],
        quota[indici[:, 0], indici[:, 1]].astype(np.float32),
    )


def correzione_del_test(config: Config, corse: Sequence[datetime]) -> str:
    """Il nome del file `CORREZIONE_DEL_TEST`; errore se manca o se i giorni che esclude non coprono
    tutti gli ingressi delle `corse`."""
    percorso = config.data_root / CORREZIONE_DEL_TEST
    primo = (min(corse) - timedelta(hours=6 * (config.windows.input_slots - 1))).date()
    ultimo = max(corse).date()
    escluso: list[date] = []
    if percorso.exists():
        with np.load(percorso, allow_pickle=False) as dati:
            escluso = [date.fromisoformat(str(g)) for g in np.atleast_1d(dati["escluso"]) if g]
    if len(escluso) != 2 or primo < escluso[0] or ultimo > escluso[1]:
        raise SystemExit(
            f"{percorso.name} manca o non esclude i giorni {primo} - {ultimo}: prima "
            f"scripts/stima_correzione_mensile.py --config <config> --escludi {primo} {ultimo} "
            f"--uscita {percorso}"
        )
    return percorso.name


def misura_la_rete(
    args: argparse.Namespace, corse: Sequence[datetime], stazioni: Sequence[Stazione]
) -> tuple[Path, list[datetime]]:
    """Fa prevedere la rete dai T0 di `corse` e la misura come le corse di ECMWF. Rende la cartella
    dei risultati e i T0 misurati; quelli gia' fatti con gli stessi pesi non si rifanno."""
    import torch

    from dwf.persistence import WEIGHTS_NAME, load_metadata
    from dwf.train import fold_dir
    from scripts.valuta_innesto import Modello
    from scripts.valuta_per_quota import _probabilita_teste

    torch.set_num_threads(args.threads)
    config = Config.load(args.config, project_root=args.progetto)
    pesi = fold_dir(config, args.fold)
    cartella = pesi / f"{CARTELLA}_{args.ingressi}_{args.split}"
    # Contata da 1, come nel cruscotto dell'addestramento.
    epoca = int(load_metadata(pesi)["epoch"]) + 1
    impronta = hashlib.sha256((pesi / WEIGHTS_NAME).read_bytes()).hexdigest()
    versione = f"epoca {epoca}, pesi {impronta[:12]}"

    def fatta(corsa: datetime) -> bool:
        percorso = percorso_corsa(cartella, corsa)
        return percorso.exists() and str(leggi_corsa(percorso)["versione"]) == versione

    pronte = [corsa for corsa in corse if fatta(corsa)]
    print(f"{args.nome} ({versione}): {len(pronte)} corse su {len(corse)} gia' fatte", flush=True)
    if len(pronte) == len(corse):
        return cartella, pronte

    correzione = None
    if args.ingressi_ifs and args.split == "test" and config.features.correzione_ifs_canali:
        correzione = correzione_del_test(config, corse)
    modello = Modello(args.config, args, args.progetto, correzione)
    reader, n_ingresso = modello.reader, config.windows.input_slots
    n_uscita = config.windows.output_slots
    posizioni = {
        reader.valid_time(inizio + n_ingresso - 1): posizione
        for posizione, inizio in enumerate(modello.starts)
    }
    scoperte = [corsa for corsa in corse if corsa not in posizioni]
    if scoperte:
        print(
            f"{len(scoperte)} T0 senza finestra nello split {args.split} o senza ingressi "
            f"{args.ingressi} (dal {scoperte[0]:%d/%m/%Y} al {scoperte[-1]:%d/%m/%Y}): restano "
            "fuori. Le analisi IFS globali mancanti le costruisce scripts/costruisci_ifs_globale.py"
        )
    da_fare = [corsa for corsa in corse if corsa in posizioni and corsa not in pronte]
    dominio = leggi_dominio(config)
    era5 = VeritaSullaGriglia(config.zarr_path, con_pioggia=True)
    analisi_ifs = VeritaSullaGriglia(config.ifs_store_path, con_pioggia=False)
    bersagli = tuple(config.features.inca_bersagli) if config.features.include_inca else ()
    fini = punti_fini(reader, stazioni) if "t2m" in bersagli else None
    inizio_tempo = time.perf_counter()
    with torch.no_grad():
        for numero, corsa in enumerate(da_fare, 1):
            campione, uscita, previsione = modello.prevedi(posizioni[corsa])
            teste = _probabilita_teste(previsione, modello.layout, GIORNI)
            contenuto = misura_corsa(
                campi_della_rete(previsione, modello.layout, modello.stats),
                corsa,
                dominio,
                era5,
                analisi_ifs,
                stazioni,
                dominio.quota_m,
                eventi_neve=None if teste is None else teste >= 0.5,
            )
            if fini is not None:
                campo = modello.uscite_fini(campione, uscita, bersagli, n_uscita)["t2m"]
                valori = np.where(fini.dentro, campo[:, fini.righe, fini.colonne], np.nan)
                contenuto["stazioni_t2m_1km"] = valori.astype(np.float32)
                contenuto["stazioni_quota_1km"] = fini.quota_m
            contenuto["modello"] = np.array(config.paths.models_subdir)
            contenuto["versione"] = np.array(versione)
            salva_corsa(percorso_corsa(cartella, corsa), contenuto)
            pronte.append(corsa)
            if numero == 1 or numero % 10 == 0 or numero == len(da_fare):
                trascorsi = time.perf_counter() - inizio_tempo
                print(f"  {numero}/{len(da_fare)} corse, {trascorsi:.0f} s", flush=True)
    return cartella, sorted(pronte)


# --------------------------------------------------------------------------- #
# Verita' alle stazioni e raccolta dei modelli
# --------------------------------------------------------------------------- #


def istanti_delle_scadenze(corse: Sequence[datetime]) -> list[datetime]:
    """Gli istanti validi di tutte le corse, senza doppi e in ordine."""
    return sorted({corsa + timedelta(hours=ore) for corsa in corse for ore in SCADENZE_ORE})


def _tabelle_con_medie_orarie(
    cartella: Path, stazioni: Sequence[Stazione], anni: set[int]
) -> dict[tuple[str, str], Any]:
    """Tabelle orarie delle stazioni la cui fonte da' medie orarie, solo per gli `anni`."""
    tabelle: dict[tuple[str, str], Any] = {}
    if any(stazione.fonte == "arpav" for stazione in stazioni):
        for stazione, tabella in leggi_arpav(cartella / "arpav", anni).items():
            tabelle["arpav", stazione.id] = tabella
    for stazione in stazioni:
        if stazione.fonte != "meteoswiss":
            continue
        radice = cartella / "meteoswiss" / "ogd-smn" / stazione.id.lower()
        file = sorted(radice.glob("*_h_recent.csv"))
        tabella = serie_meteoswiss([percorso.read_bytes() for percorso in file]) if file else None
        if tabella is None or tabella.index[0].year > min(anni):
            # Il file recente parte dal 1 gennaio dell'anno in corso: prima servono gli storici.
            file = sorted(radice.glob("*_h_*.csv"))
            tabella = serie_meteoswiss([percorso.read_bytes() for percorso in file])
        tabelle["meteoswiss", stazione.id] = tabella
    return tabelle


def verita_alle_stazioni(
    store: Path, cartella: Path, stazioni: Sequence[Stazione], corse: Sequence[datetime]
) -> tuple[np.ndarray, np.ndarray]:
    """Temperatura (C) e pioggia in 6 ore (mm) osservate, `(corsa, scadenza, stazione)`.

    Vengono dallo store per stazione; per le fonti con medie orarie (`FONTI_CON_MEDIE_ORARIE`) la
    temperatura all'istante si stima dai dati orari (`verita_agli_slot`, D43)."""
    import zarr

    istanti = istanti_delle_scadenze(corse)
    slot = np.array([int((t - ORIGINE_SLOT) / timedelta(hours=6)) for t in istanti])
    gruppo = zarr.open_group(store, mode="r")
    tratto = slice(int(slot[0]), int(slot[-1]) + 1)
    t2m = gruppo["t2m"][tratto][slot - slot[0]]
    pioggia = gruppo["tp6"][tratto][slot - slot[0]]
    orarie = [s for s in stazioni if s.fonte in FONTI_CON_MEDIE_ORARIE]
    anni = {istante.year for istante in istanti}
    tabelle = _tabelle_con_medie_orarie(cartella, orarie, anni)
    for colonna, stazione in enumerate(stazioni):
        if stazione.fonte not in FONTI_CON_MEDIE_ORARIE:
            continue
        tabella = tabelle.get((stazione.fonte, stazione.id))
        if tabella is None:
            t2m[:, colonna] = np.nan
        else:
            t2m[:, colonna] = verita_agli_slot(tabella, istanti, stazione.fonte)[0]
    posizione = {istante: indice for indice, istante in enumerate(istanti)}
    righe = np.array(
        [[posizione[corsa + timedelta(hours=ore)] for ore in SCADENZE_ORE] for corsa in corse]
    )
    return t2m[righe], pioggia[righe]


def impila(cartella: Path, corse: Sequence[datetime]) -> dict[str, np.ndarray]:
    """I file di un modello per le `corse`, con le finestre sul primo asse (senza i riquadri)."""
    file = [leggi_corsa(percorso_corsa(cartella, corsa)) for corsa in corse]
    nomi = [nome for nome in file[0] if not nome.startswith("riquadro_")]
    return {nome: np.stack([contenuto[nome] for contenuto in file]) for nome in nomi}


def gruppi_di_stazioni(stazioni: Sequence[Stazione]) -> dict[str, np.ndarray]:
    """Tutte, per fascia di quota, le ARPAV (fuori dall'analisi INCA) e quelle vicine a PDI."""
    quote = np.array([stazione.quota_m for stazione in stazioni])
    vicine = [distanza_km(*PDI_CENTRO, s.lat, s.lon) <= RAGGIO_PDI_KM for s in stazioni]
    return {
        "tutte": np.ones(len(stazioni), dtype=bool),
        **{nome: (quote >= basso) & (quote < alto) for nome, basso, alto in FASCE_QUOTA_M},
        "arpav": np.array([stazione.fonte == "arpav" for stazione in stazioni]),
        "pdi": np.array(vicine),
    }


def giudizi(
    modelli: Mapping[str, dict[str, np.ndarray]],
    stazioni: Sequence[Stazione],
    t2m_vera: np.ndarray,
    pioggia_vera: np.ndarray,
) -> list[Giudizio]:
    """Le somme degli errori di ogni modello secondo ogni giudice."""
    quote = np.array([stazione.quota_m for stazione in stazioni])
    gruppi = gruppi_di_stazioni(stazioni)

    def alle_stazioni(
        maschere: Mapping[str, np.ndarray],
        t2m: Callable[[str], np.ndarray],
        nomi: Sequence[str],
        vera: np.ndarray,
    ) -> dict[str, np.ndarray]:
        somme = {}
        for nome in nomi:
            dati = modelli[RETE if nome == RETE_1KM else nome]
            pioggia, probabilita = (dati[f"stazioni_{c}"] for c in CAMPI_ALLE_STAZIONI[1:])
            somme[nome] = raccogli_giorni(
                somme_alle_stazioni(
                    t2m(nome),
                    vera,
                    pioggia,
                    probabilita,
                    pioggia_vera,
                    np.stack(list(maschere.values())),
                )
            )
        return somme

    def in_quota(nome: str) -> np.ndarray:
        dati, coda = (modelli[RETE], "1km") if nome == RETE_1KM else (modelli[nome], "modello")
        valori = dati["stazioni_t2m_1km" if nome == RETE_1KM else "stazioni_t2m"]
        return t2m_alla_quota(valori, dati[f"stazioni_quota_{coda}"][:, None], quote)

    nomi = list(modelli)
    trovati = [
        Giudizio(
            "stazioni",
            tuple(gruppi),
            MISURE_PER_GIUDICE["stazioni"],
            alle_stazioni(gruppi, in_quota, nomi, t2m_vera),
        ),
        Giudizio(
            "stazioni_senza_errore_medio",
            tuple(gruppi),
            (T2M_MAE, T2M_RMSE),
            alle_stazioni(
                gruppi, lambda nome: senza_errore_medio(in_quota(nome), t2m_vera), nomi, t2m_vera
            ),
        ),
    ]
    if RETE in modelli and "stazioni_t2m_1km" in modelli[RETE]:
        dentro = np.isfinite(modelli[RETE]["stazioni_t2m_1km"]).all(axis=(0, 1))
        maschere = {"riquadro": dentro, "pdi": dentro & gruppi["pdi"]}
        trovati.append(
            Giudizio(
                "stazioni_1km",
                tuple(maschere),
                (T2M_MAE, T2M_RMSE),
                # Solo le stazioni del riquadro: fuori l'uscita a 1 km non c'e'.
                alle_stazioni(
                    maschere,
                    lambda nome: np.where(dentro, in_quota(nome), 0.0),
                    [*nomi, RETE_1KM],
                    np.where(dentro, t2m_vera, np.nan),
                ),
            )
        )
    for chiave in ("era5", "analisi_ifs"):
        nome_somme = "somme_era5" if chiave == "era5" else "somme_ifs"
        trovati.append(
            Giudizio(
                chiave,
                tuple(str(g) for g in modelli[BASE]["gruppi"][0]),
                MISURE_PER_GIUDICE[chiave],
                {nome: raccogli_giorni(dati[nome_somme]) for nome, dati in modelli.items()},
            )
        )
    return trovati


# --------------------------------------------------------------------------- #
# Rapporto
# --------------------------------------------------------------------------- #


def _percento(valore: float) -> str:
    return "-" if not np.isfinite(valore) else f"{100.0 * valore:+.1f}%"


def _numero(valore: float) -> str:
    if not np.isfinite(valore):
        return "-"
    return f"{valore:.3f}" if abs(valore) < 10 else f"{valore:.1f}"


def _tabella(intestazione: Sequence[str], righe: Sequence[Sequence[str]]) -> list[str]:
    colonne = " | ".join(["---"] + ["---:"] * (len(intestazione) - 1))
    return [
        f"| {' | '.join(intestazione)} |",
        f"| {colonne} |",
        *(f"| {' | '.join(riga)} |" for riga in righe),
        "",
    ]


def giorno_equivalente(errore: float, errori_rivale: np.ndarray) -> str:
    """A quale giorno di scadenza il rivale fa lo stesso `errore` (interpolato fra i giorni 1-5)."""
    if not np.isfinite(errore) or not np.isfinite(errori_rivale).all():
        return "-"
    crescenti = np.maximum.accumulate(errori_rivale)
    if errore < crescenti[0]:
        return "<1"
    if errore > crescenti[-1]:
        return f">{len(crescenti)}"
    return f"{np.interp(errore, crescenti, np.arange(1, len(crescenti) + 1)):.1f}"


class Rapporto:
    """Tabelle del confronto su un insieme di T0; `nomi` modello -> nome da mostrare."""

    def __init__(
        self,
        trovati: Sequence[Giudizio],
        nomi: Mapping[str, str],
        blocchi: np.ndarray,
    ) -> None:
        self.giudizi = trovati
        self.nomi = nomi
        self.blocchi = blocchi

    def rivali(self, giudizio: Giudizio) -> list[tuple[str, str]]:
        """Le coppie (candidata, riferimento) da giudicare: la rete contro base e bersaglio, o il
        bersaglio contro la base se la rete non c'e'."""
        candidate = [nome for nome in giudizio.somme if nome not in MODELLI_ECMWF]
        if not candidate:
            return [(BERSAGLIO, BASE)]
        return [(nome, rivale) for nome in candidate for rivale in (BASE, BERSAGLIO)]

    def righe(self) -> list[dict[str, Any]]:
        """Un record per giudice, gruppo, misura e tempo, con valori, variazioni ed esiti."""
        elenco = []
        for giudizio in self.giudizi:
            for misura in giudizio.misure:
                valori = {
                    nome: misura.valore(somme.sum(axis=0))
                    for nome, somme in giudizio.somme.items()
                }
                confronti = {
                    (candidata, rivale): variazione(
                        giudizio.somme[candidata], giudizio.somme[rivale], misura, self.blocchi
                    )
                    for candidata, rivale in self.rivali(giudizio)
                }
                for posizione, gruppo in enumerate(giudizio.gruppi):
                    for tempo, etichetta in enumerate(TEMPI):
                        record: dict[str, Any] = {
                            "giudice": giudizio.chiave,
                            "gruppo": gruppo,
                            "misura": misura.chiave,
                            "tempo": etichetta,
                        }
                        for nome, valore in valori.items():
                            record[nome] = float(valore[tempo, posizione])
                        for (candidata, rivale), esito_ in confronti.items():
                            stima, basso, alto = (float(x[tempo, posizione]) for x in esito_)
                            chiave = f"{candidata}_contro_{rivale}"
                            record[chiave] = stima
                            record[f"{chiave}_basso"] = basso
                            record[f"{chiave}_alto"] = alto
                            record[f"{chiave}_esito"] = esito(basso, alto)
                        elenco.append(record)
        return elenco

    def _celle(self, record: Mapping[str, Any], giudizio: Giudizio) -> list[str]:
        celle = [_numero(record[nome]) for nome in giudizio.somme]
        for candidata, rivale in self.rivali(giudizio):
            chiave = f"{candidata}_contro_{rivale}"
            basso, alto = (100.0 * record[f"{chiave}_{lato}"] for lato in ("basso", "alto"))
            intervallo = f" [{basso:+.1f}, {alto:+.1f}]" if np.isfinite(basso) else ""
            celle.append(f"{_percento(record[chiave])}{intervallo} {record[f'{chiave}_esito']}")
        return celle

    def _intestazione(self, giudizio: Giudizio, prima: str) -> list[str]:
        return [
            prima,
            *(self.nomi[nome] for nome in giudizio.somme),
            *(f"{self.nomi[c]} contro {self.nomi[r]}" for c, r in self.rivali(giudizio)),
        ]

    def in_breve(self, record: Sequence[Mapping[str, Any]]) -> list[str]:
        """Tutte le misure sui giorni 1-5 insieme, per giudice, sul primo gruppo in evidenza."""
        testo = []
        for giudizio in self.giudizi:
            gruppo = GRUPPI_IN_EVIDENZA.get(giudizio.chiave, giudizio.gruppi)[0]
            scelti = {
                r["misura"]: r
                for r in record
                if (r["giudice"], r["gruppo"], r["tempo"]) == (giudizio.chiave, gruppo, TEMPI[-1])
            }
            testo += [f"**{TITOLI[giudizio.chiave]}**, gruppo {gruppo}", ""]
            testo += _tabella(
                self._intestazione(giudizio, "Misura"),
                [
                    [misura.titolo, *self._celle(scelti[misura.chiave], giudizio)]
                    for misura in giudizio.misure
                ],
            )
        return testo

    def per_giorno(self, record: Sequence[Mapping[str, Any]]) -> list[str]:
        """Una tabella per giudice, gruppo in evidenza e misura, coi giorni sulle righe."""
        testo = []
        for giudizio in self.giudizi:
            if giudizio.chiave not in GRUPPI_IN_EVIDENZA:
                continue
            testo += [f"### {TITOLI[giudizio.chiave]}", ""]
            for gruppo in GRUPPI_IN_EVIDENZA[giudizio.chiave]:
                for misura in giudizio.misure:
                    scelti = [
                        r
                        for r in record
                        if (r["giudice"], r["gruppo"], r["misura"])
                        == (giudizio.chiave, gruppo, misura.chiave)
                    ]
                    if not any(np.isfinite(r[BASE]) for r in scelti):
                        continue
                    intestazione = self._intestazione(giudizio, f"{misura.titolo}, {gruppo}")
                    righe = [[r["tempo"], *self._celle(r, giudizio)] for r in scelti]
                    if RETE in giudizio.somme:
                        intestazione.append(f"Vale {self.nomi[BERSAGLIO]} al giorno")
                        rivale = np.array([r[BERSAGLIO] for r in scelti[:GIORNI]])
                        for riga, r in zip(righe, scelti, strict=True):
                            ultimo = r["tempo"] == TEMPI[-1]
                            riga.append("" if ultimo else giorno_equivalente(r[RETE], rivale))
                    testo += _tabella(intestazione, righe)
        return testo

    def pioggia_e_neve(self, conteggi: Mapping[str, Mapping[str, np.ndarray]]) -> list[str]:
        """ETS e bias di frequenza a 24 ore: evento -> modello -> `(finestra, tempo, soglia, 4)`."""
        testo = []
        for evento, tabelle in conteggi.items():
            candidate = [nome for nome in tabelle if nome not in MODELLI_ECMWF] or [BERSAGLIO]
            candidata = candidate[0]
            rivale = BERSAGLIO if candidata != BERSAGLIO else BASE
            righe = []
            for posizione, soglia in enumerate(SOGLIE_MM):
                scelte = {n: t[:, -1, posizione].astype(np.float64) for n, t in tabelle.items()}
                totali = {nome: tabella.sum(axis=0) for nome, tabella in scelte.items()}
                basso, alto = intervallo_jackknife_t(
                    lambda a, b: ets(a) - ets(b),
                    (scelte[candidata], scelte[rivale]),
                    self.blocchi,
                )
                differenza = float(ets(totali[candidata]) - ets(totali[rivale]))
                osservati = totali[BASE][0] + totali[BASE][2]
                righe.append(
                    [
                        f"almeno {soglia:g} mm",
                        f"{osservati:.0f}",
                        *(
                            f"{_numero(float(ets(t)))} ({_numero(float(bias_di_frequenza(t)))})"
                            for t in totali.values()
                        ),
                        f"{differenza:+.3f} [{float(basso):+.3f}, {float(alto):+.3f}]"
                        if np.isfinite(basso)
                        else "-",
                    ]
                )
            testo += _tabella(
                [
                    f"{evento}, ETS (bias di frequenza)",
                    "eventi osservati",
                    *(self.nomi[nome] for nome in tabelle),
                    f"ETS {self.nomi[candidata]} - {self.nomi[rivale]}",
                ],
                righe,
            )
        return testo

    def dettaglio(self) -> list[str]:
        """Differenze fra celle vicine del campo previsto su quelle del campo vero (ERA5)."""
        giudizio = next(g for g in self.giudizi if g.chiave == "era5")
        righe = []
        for titolo, campo in (("Temperatura", "t2m"), ("Vento", "vento")):
            previsti, veri = QUANTITA.index(f"{campo}_salti"), QUANTITA.index(f"{campo}_salti_veri")
            for nome, somme in giudizio.somme.items():
                totali = somme.sum(axis=0)[:, 0]
                with np.errstate(divide="ignore", invalid="ignore"):
                    rapporti = totali[:, previsti] / totali[:, veri]
                righe.append([f"{titolo}, {self.nomi[nome]}", *(f"{r:.2f}" for r in rapporti)])
        return _tabella(["Previsto / vero", *TEMPI], righe)


def conteggi_a_24_ore(
    modelli: Mapping[str, dict[str, np.ndarray]],
    stazioni: Sequence[Stazione],
    pioggia_vera: np.ndarray,
) -> dict[str, dict[str, np.ndarray]]:
    """Contingenze a 24 ore `(finestra, tempo, soglia, 4)` per evento e modello: tutte le stazioni o
    tutto il dominio."""
    tutte = np.ones((1, len(stazioni)), dtype=bool)
    return {
        "Pioggia in 24 ore alle stazioni": {
            nome: raccogli_giorni(
                conteggi_24h_alle_stazioni(dati["stazioni_tp6"], pioggia_vera, tutte)
            )[..., 0, :]
            for nome, dati in modelli.items()
        },
        "Pioggia in 24 ore contro ERA5, dominio": {
            nome: raccogli_giorni(dati["pioggia24_era5"])[..., 0, :]
            for nome, dati in modelli.items()
        },
        "Neve in 24 ore contro ERA5, dominio": {
            nome: raccogli_giorni(dati["neve24_era5"])[..., 0, :] for nome, dati in modelli.items()
        },
    }


def scrivi_csv(percorso: Path, record: Sequence[Mapping[str, Any]]) -> None:
    """Tutti i record in un CSV, con le colonne di ognuno (quelle a 1 km solo dove ci sono)."""
    colonne = list(dict.fromkeys(nome for riga in record for nome in riga))
    percorso.parent.mkdir(parents=True, exist_ok=True)
    with percorso.open("w", newline="", encoding="utf-8") as file:
        scrittore = csv.DictWriter(file, colonne)
        scrittore.writeheader()
        scrittore.writerows(record)


def testo_del_rapporto(
    modelli: Mapping[str, dict[str, np.ndarray]],
    nomi: Mapping[str, str],
    corse: Sequence[datetime],
    stazioni: Sequence[Stazione],
    verita: tuple[np.ndarray, np.ndarray],
    giorni_per_blocco: int,
    ingressi: str | None,
) -> tuple[str, list[dict[str, Any]]]:
    """Il rapporto in Markdown e i suoi numeri."""
    t2m_vera, pioggia_vera = verita
    blocchi = blocchi_di_giorni(list(corse), giorni_per_blocco)
    completo = Rapporto(giudizi(modelli, stazioni, t2m_vera, pioggia_vera), nomi, blocchi)
    record = completo.righe()
    versioni = {
        nome: Counter(str(v) for v in dati["versione"]) for nome, dati in modelli.items()
    }
    testo = [
        f"# Confronto con ECMWF: {nomi.get(RETE, 'IFS HRES e AIFS Single')}",
        "",
        f"{len(corse)} corse, T0 dal {corse[0]:%d/%m/%Y} al {corse[-1]:%d/%m/%Y} alle "
        f"{'/'.join(sorted({f'{corsa:%H}' for corsa in corse}))} UTC, previsioni da +6 a +120 ore.",
        "Base: IFS HRES, il modello fisico. Bersaglio da battere: AIFS Single, il modello AI.",
        "Versioni: "
        + "; ".join(
            f"{nomi[nome]} {', '.join(f'{v} ({n})' for v, n in conteggio.items())}"
            for nome, conteggio in versioni.items()
        )
        + ".",
    ]
    if ingressi is not None:
        testo.append(f"Ingressi della nostra rete: {ingressi.upper()}.")
    testo += [
        f"Le variazioni sono errore su errore meno uno: negative = meglio. Fra parentesi "
        f"l'intervallo al 95% (jackknife-t, {len(np.unique(blocchi))} blocchi di "
        f"{giorni_per_blocco} giorni): \"meglio\" o \"peggio\" solo se non tocca lo zero.",
        "",
        f"## In breve, {TEMPI[-1]} insieme",
        "",
        *completo.in_breve(record),
    ]
    # Le versioni in vigore sono l'avversario di domani: si riportano anche da sole.
    ultime = np.array(
        [
            all(str(dati["versione"][i]) == str(dati["versione"][-1]) for dati in modelli.values())
            for i in range(len(corse))
        ]
    )
    if not ultime.all():
        scelte = [corsa for corsa, tenuta in zip(corse, ultime, strict=True) if tenuta]
        parziali = {n: {k: v[ultime] for k, v in d.items()} for n, d in modelli.items()}
        recente = Rapporto(
            giudizi(parziali, stazioni, t2m_vera[ultime], pioggia_vera[ultime]),
            nomi,
            blocchi_di_giorni(scelte, giorni_per_blocco),
        )
        testo += [
            f"## Solo con le ultime versioni dei modelli ({len(scelte)} corse dal "
            f"{scelte[0]:%d/%m/%Y})",
            "",
            *recente.in_breve(recente.righe()),
        ]
    testo += [
        "## Pioggia e neve a 24 ore",
        "",
        "ETS: 1 e' perfetto, 0 e' il caso. Bias di frequenza: 1 = tanti eventi previsti quanti "
        "osservati.",
        "",
        *completo.pioggia_e_neve(conteggi_a_24_ore(modelli, stazioni, pioggia_vera)),
        "## Dettaglio spaziale",
        "",
        "Sotto 1 il campo previsto e' piu' liscio di ERA5: MAE e RMSE ne guadagnano senza che la "
        "previsione sia migliore.",
        "",
        *completo.dettaglio(),
        "## Giorno per giorno",
        "",
        *completo.per_giorno(record),
    ]
    return "\n".join(testo) + "\n", record


def periodo_dei_t0(config: Config, args: argparse.Namespace) -> tuple[date, date]:
    """Primo e ultimo giorno dei T0: quelli chiesti, altrimenti i confini dello split. Senza un
    limite si mescolerebbero validazione e test, misurati nella stessa cartella."""
    if args.da is not None and args.fino is not None:
        return args.da, args.fino
    from dwf.data.dataset import split_bounds

    confini = split_bounds(config, args.fold, args.split)
    if confini is None:
        raise SystemExit(f"il fold {args.fold} non ha lo split {args.split}")
    primo, ultimo = (
        (ORIGINE_SLOT + timedelta(hours=6 * slot)).date() for slot in (confini[0], confini[1] - 1)
    )
    return args.da or primo, args.fino or ultimo


def corse_misurate(cartella: Path, da: date, fino: date) -> list[datetime]:
    """I T0 con entrambi i modelli di ECMWF gia' misurati, fra `da` e `fino` compresi."""
    insiemi = [
        {datetime.strptime(file.stem, "%Y%m%d%H") for file in (cartella / modello).glob("*.npz")}
        for modello in MODELLI_ECMWF
    ]
    return sorted(corsa for corsa in set.intersection(*insiemi) if da <= corsa.date() <= fino)


def controlla_coerenza(modelli: Mapping[str, dict[str, np.ndarray]], dominio: Dominio) -> None:
    """Stessi gruppi, quantita' e stazioni in tutti i file, quelli del dominio di oggi."""
    attesi = {
        "gruppi": np.array(dominio.gruppi.nomi),
        "quantita": np.array(QUANTITA),
        "stazioni_id": modelli[BASE]["stazioni_id"][0],
    }
    for nome, dati in modelli.items():
        for chiave, atteso in attesi.items():
            if dati[chiave].shape[1:] != atteso.shape or not (dati[chiave] == atteso).all():
                raise SystemExit(f"{nome}: {chiave} diversi fra i file, rimisurare le corse")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=None, help="la nostra rete")
    parser.add_argument("--nome", default="Nostra rete", help="come chiamarla nel rapporto")
    parser.add_argument("--fold", type=int, default=94)
    parser.add_argument(
        "--split", choices=("val", "test"), default="test", help="da quale periodo i T0"
    )
    parser.add_argument("--ingressi", choices=("ifs", "era5"), default="ifs")
    parser.add_argument(
        "--da", type=date.fromisoformat, default=None, help="primo T0, di norma quello dello split"
    )
    parser.add_argument("--fino", type=date.fromisoformat, default=None, help="ultimo T0")
    parser.add_argument("--giorni-per-blocco", type=int, default=10)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--progetto", type=Path, default=RADICE, help="contiene datasets e models")
    parser.add_argument("--uscita", type=Path, default=None, help="cartella del rapporto")
    args = parser.parse_args()
    # Letti da `valuta_innesto.Modello`.
    args.max_windows, args.ingressi_ifs = None, args.ingressi == "ifs"

    from scripts.scarica_confronto_ecmwf import CONFIG_DEL_DOMINIO

    config = Config.load(args.config or CONFIG_DEL_DOMINIO, project_root=args.progetto)
    misure = config.data_root / CARTELLA
    da, fino = periodo_dei_t0(config, args)
    corse = corse_misurate(misure, da, fino)
    if not corse:
        raise SystemExit(
            f"nessuna corsa dal {da} al {fino} in {misure}: prima "
            "scripts/scarica_confronto_ecmwf.py"
        )
    stazioni = leggi_stazioni_dei_punti(config.stazioni_punti_path)
    cartelle = {modello: misure / modello for modello in MODELLI_ECMWF}
    nomi = {modello: voce.nome for modello, voce in MODELLI_ECMWF.items()}
    uscita = misure / f"rapporto_{args.split}"
    if args.config is not None:
        cartelle[RETE], corse = misura_la_rete(args, corse, stazioni)
        nomi |= {RETE: args.nome, RETE_1KM: f"{args.nome} 1 km"}
        uscita = cartelle[RETE]
        if not corse:
            raise SystemExit("nessun T0 in comune fra la rete e le corse di ECMWF")
    modelli = {nome: impila(cartella, corse) for nome, cartella in cartelle.items()}
    controlla_coerenza(modelli, leggi_dominio(config))
    verita = verita_alle_stazioni(
        config.stazioni_punti_path, config.data_root / "stazioni", stazioni, corse
    )
    testo, record = testo_del_rapporto(
        modelli,
        nomi,
        corse,
        stazioni,
        verita,
        args.giorni_per_blocco,
        args.ingressi if args.config is not None else None,
    )
    uscita = args.uscita or uscita
    salva_atomico(uscita / "rapporto.md", testo.encode("utf-8"))
    scrivi_csv(uscita / "rapporto.csv", record)
    print(testo)
    print(f"scritti {uscita / 'rapporto.md'} e {uscita / 'rapporto.csv'}")


if __name__ == "__main__":
    with registra_esecuzione("confronta_ecmwf"):
        main()
