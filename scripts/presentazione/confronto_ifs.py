"""Confronto di H con ECMWF IFS alle stazioni sulle retro-previsioni dal 06/10 al 27/11/2026.

Riusa la verifica di P alle stazioni (`scripts/verifica_p_stazioni.py`): stesse emissioni delle
00 UTC, stesso prodotto al punto (bilineare e gradiente verso la quota della stazione), stesse
coppie appaiate; la t2m osservata e' quella dello store recente, come nei numeri pubblicati (alle
ARPAV la media dell'ora che finisce allo slot, che dal 06/12 la verifica di P stima invece
all'istante dalle due ore attorno). Intervalli al 95% jackknife-t delle variazioni contro IFS a
blocchi di 5 giorni (quelli pubblicati) e di 10 giorni, perche' i blocchi di 5 giorni vicini sono correlati (D44);
vincitore (`chi_vince`) solo se l'intervallo esclude lo zero con entrambi. Le previsioni di H vengono da
`datasets/previsioni_retrospettive/` (`retroprevisioni.py`), quelle di IFS dagli step archiviati.
Due gruppi: tutte le stazioni con quota nota del riquadro delle Dolomiti (Alpi orientali) e le tre
stazioni di fondovalle attorno a Vigo di Cadore. Scrive due PNG e `confronto_ifs.json`.

Uso:
    python scripts/presentazione/confronto_ifs.py --da 2026-10-06 --a 2026-11-27
    python scripts/presentazione/confronto_ifs.py --solo-grafici
"""

# Testi ed etichette delle figure restano interi su una riga.
# ruff: noqa: E501
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

RADICE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RADICE))

from grafica import (  # noqa: E402
    ACCENTO,
    ACCENTO_SCURO,
    CARTELLA_MEDIA,
    GRIGIO_CHIARO,
    GRIGIO_MEDIO,
    GRIGLIA,
    LAGO,
    SFONDO,
    TESTO,
    TESTO_TENUE,
    figura_cm,
    imposta_carattere,
    salva_png,
)

from dwf.config import Config  # noqa: E402
from dwf.data.topography import quota_in_metri  # noqa: E402
from dwf.neve24 import SLOT_PER_GIORNO  # noqa: E402
from dwf.valutazione_quota import blocchi_di_giorni, intervallo_variazione_relativa  # noqa: E402
from scripts.verifica_p import (  # noqa: E402
    ARCHIVIO_STEP,
    CONFIG_P,
    CONFIG_VERIFICA,
    MODELLI,
    campi_ifs,
    emissioni_disponibili,
)
from scripts.verifica_p_stazioni import (  # noqa: E402
    STORE_RECENTE,
    STORE_STAZIONI,
    Serie,
    Stazioni,
    climatologia_stazioni,
    interpola,
    interpolazione_bilineare,
    raccogli_stazioni,
    soglia_osservata_mm,
)

CARTELLA_RETROSPETTIVE = RADICE / "datasets" / "previsioni_retrospettive"
STAZIONI_VIGO = ("Auronzo", "Santo Stefano di Cadore", "Domegge di Cadore")
MOSTRATI = (
    ("H", ACCENTO, "WindowGist", 2.0, "-"),
    ("IFS", LAGO, "ECMWF IFS", 1.8, "-"),
    ("persistenza", GRIGIO_MEDIO, "persistence", 1.0, "-"),
    ("climatologia", GRIGIO_CHIARO, "climatology", 1.0, "--"),
)
# Riquadro di ciascun grafico sulle diapositive 10 e 11 (`contenuti.py`), in cm.
RIQUADRO_CM = (14.6, 10.0)
# Corpo delle scritte: la figura e' grande quanto il riquadro, quindi sono i pt proiettati.
CORPO = 11.0
# Blocchi degli intervalli (D44): di 5 giorni quelli pubblicati, di 10 la sensibilita', nelle chiavi
# del JSON con SUFFISSO_LUNGHI accanto a "H_contro_IFS_ic" e "complessiva_ic".
GIORNI_PER_BLOCCO = 5
GIORNI_PER_BLOCCO_LUNGHI = 10
SUFFISSO_LUNGHI = f"_blocchi_{GIORNI_PER_BLOCCO_LUNGHI}_giorni"


def stazioni_del_riquadro(
    anagrafica: list[dict], latitudini: np.ndarray, longitudini: np.ndarray
) -> Stazioni:
    """Tutte le stazioni con quota nota dentro il riquadro dei file delle Dolomiti."""
    scelte = [
        indice
        for indice, voce in enumerate(anagrafica)
        if voce.get("quota_m") is not None
        and np.min(latitudini) <= float(voce["lat"]) <= np.max(latitudini)
        and np.min(longitudini) <= float(voce["lon"]) <= np.max(longitudini)
    ]
    return Stazioni(
        np.array(scelte),
        tuple(str(anagrafica[i]["nome"]) for i in scelte),
        tuple(str(anagrafica[i]["fonte"]) for i in scelte),
        np.array([float(anagrafica[i]["lat"]) for i in scelte]),
        np.array([float(anagrafica[i]["lon"]) for i in scelte]),
        np.array([float(anagrafica[i]["quota_m"]) for i in scelte]),
    )


def somme_per_giorno(errori: np.ndarray, colonne: np.ndarray) -> np.ndarray:
    """(modello, emissione, scadenza, stazione) -> somme e conteggi (modello, emissione, giorno, 2)."""
    scelti = errori[..., colonne]
    validi = np.isfinite(scelti)
    modelli, emissioni, scadenze, _ = scelti.shape
    giorni = scadenze // SLOT_PER_GIORNO
    forma = (modelli, emissioni, giorni, SLOT_PER_GIORNO, scelti.shape[-1])
    somme = (
        np.where(validi, scelti, 0.0)[:, :, : giorni * SLOT_PER_GIORNO]
        .reshape(forma)
        .sum(axis=(3, 4))
    )
    conteggi = validi[:, :, : giorni * SLOT_PER_GIORNO].reshape(forma).sum(axis=(3, 4))
    return np.stack([somme, conteggi], axis=-1)


def misure(
    coppie,
    colonne: np.ndarray,
    blocchi: np.ndarray,
    blocchi_lunghi: np.ndarray | None = None,
    decimali: int = 1,
) -> dict[str, dict]:
    """MAE di t2m e Brier della pioggia per previsione e giorno; variazione di H contro IFS per
    giorno e sui giorni insieme, con intervalli al 95% jackknife-t a blocchi e, se dati, anche coi
    `blocchi_lunghi` (chiavi con `SUFFISSO_LUNGHI`); percentuali con `decimali` cifre."""
    risultati = {}
    for nome, errori in (
        ("t2m_mae", np.abs(coppie.t2m - coppie.t2m_oss[None])),
        ("pioggia_brier", (coppie.prob - coppie.occorrenza[None]) ** 2),
    ):
        somme = somme_per_giorno(errori, colonne)
        indice_h, indice_ifs = coppie.nomi.index("H"), coppie.nomi.index("IFS")
        totali = somme.sum(axis=1)
        # Tutti i giorni insieme: somme su emissioni e giorni.
        insieme = somme.sum(axis=2)
        totale = insieme.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            puntuali = totali[..., 0] / totali[..., 1]
            complessiva = 100.0 * (
                totale[indice_h, 0]
                / totale[indice_h, 1]
                / (totale[indice_ifs, 0] / totale[indice_ifs, 1])
                - 1
            )
        per_giorno = intervallo_variazione_relativa(somme[indice_h], somme[indice_ifs], blocchi)
        tutti = intervallo_variazione_relativa(insieme[indice_h], insieme[indice_ifs], blocchi)
        risultati[nome] = {
            "per_modello": {
                modello: puntuali[i].round(4).tolist() for i, modello in enumerate(coppie.nomi)
            },
            "H_contro_IFS_pct": (100.0 * (puntuali[indice_h] / puntuali[indice_ifs] - 1.0))
            .round(decimali)
            .tolist(),
            "H_contro_IFS_ic": (100.0 * np.stack(per_giorno)).round(decimali).tolist(),
            "complessiva_pct": round(float(complessiva), decimali),
            "complessiva_ic": (100.0 * np.stack(tutti)).round(decimali).tolist(),
            "coppie": int(somme[indice_h, :, :, 1].sum()),
        }
        if blocchi_lunghi is not None:
            per_giorno = intervallo_variazione_relativa(
                somme[indice_h], somme[indice_ifs], blocchi_lunghi
            )
            tutti = intervallo_variazione_relativa(
                insieme[indice_h], insieme[indice_ifs], blocchi_lunghi
            )
            risultati[nome]["H_contro_IFS_ic" + SUFFISSO_LUNGHI] = (
                (100.0 * np.stack(per_giorno)).round(decimali).tolist()
            )
            risultati[nome]["complessiva_ic" + SUFFISSO_LUNGHI] = (
                (100.0 * np.stack(tutti)).round(decimali).tolist()
            )
    return risultati


def chi_vince(intervallo: Sequence[float], *altri: Sequence[float]) -> str:
    """Il vincitore di una variazione contro IFS (negativa = WindowGist meglio) solo se tutti i
    suoi intervalli al 95% (blocchi di 5 e di 10 giorni, D44) escludono lo zero, come
    `contenuti.giudizio`."""
    intervalli = (intervallo, *altri)
    if all(alto < 0 for _, alto in intervalli):
        return "WindowGist better"
    if all(basso > 0 for basso, _ in intervalli):
        return "IFS better"
    return "no clear difference"


def grafico(risultati: dict, titolo: str, nome_file: str) -> Path:
    fig = figura_cm(*RIQUADRO_CM)
    giorni = np.arange(1, 6)
    for posizione, (chiave, etichetta, minimo) in enumerate(
        (
            ("t2m_mae", "2 m temperature MAE (\u00b0C)", 0.0),
            ("pioggia_brier", "6-h rain occurrence Brier score", 0.0),
        )
    ):
        asse = fig.add_axes((0.1, 0.48 - 0.405 * posizione, 0.87, 0.26))
        asse.set_facecolor(SFONDO)
        for lato in ("top", "right"):
            asse.spines[lato].set_visible(False)
        for lato in ("left", "bottom"):
            asse.spines[lato].set_color(TESTO_TENUE)
        asse.tick_params(colors=TESTO_TENUE, labelsize=CORPO, length=3, pad=2.5)
        asse.grid(axis="y", color=GRIGLIA, linewidth=0.5)
        for modello, colore, nome, spessore, tratto in MOSTRATI:
            valori = risultati[chiave]["per_modello"].get(modello)
            if valori is None:
                continue
            asse.plot(
                giorni,
                valori,
                color=colore,
                linewidth=spessore,
                linestyle=tratto,
                marker="o",
                markersize=3.5,
                label=nome,
            )
        asse.set_xticks(giorni, [f"day {giorno}" for giorno in giorni])
        asse.set_ylim(bottom=minimo)
        asse.set_title(etichetta, color=TESTO, fontsize=CORPO, loc="left", pad=4)
        variazioni = risultati[chiave]["H_contro_IFS_pct"]
        for giorno, variazione in zip(giorni, variazioni, strict=True):
            colore = ACCENTO_SCURO if variazione < 0 else LAGO
            asse.annotate(
                f"{variazione:+.0f}%",
                (giorno, 0),
                xycoords=("data", "axes fraction"),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                color=colore,
                fontsize=CORPO,
                fontweight="semibold",
            )
        if posizione == 0:
            fig.legend(
                frameon=False,
                labelcolor=TESTO,
                fontsize=CORPO,
                ncol=4,
                loc="upper left",
                bbox_to_anchor=(0.085, 0.885),
                handlelength=1.2,
                columnspacing=1.0,
            )
    fig.text(0.1, 0.945, titolo, color=TESTO, fontsize=11.5, fontweight="semibold")
    fig.text(
        0.1,
        0.898,
        "% at the bottom: WindowGist against IFS, negative = WindowGist better",
        color=TESTO_TENUE,
        fontsize=CORPO,
    )
    return salva_png(fig, nome_file)


def grafici(risultato: dict) -> None:
    grafico(
        risultato["ampio"],
        f"Eastern Alps: {risultato['stazioni_riquadro']} stations",
        "10_confronto_ampio.png",
    )
    grafico(
        risultato["vigo"],
        "Around Vigo di Cadore: Auronzo, Santo Stefano, Domegge",
        "10_confronto_vigo.png",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--da", type=date.fromisoformat, default=date(2026, 10, 6))
    parser.add_argument("--a", type=date.fromisoformat, default=date(2026, 11, 27))
    parser.add_argument(
        "--solo-grafici",
        action="store_true",
        help="ridisegna i PNG da confronto_ifs.json senza ricalcolare",
    )
    args = parser.parse_args()
    imposta_carattere()
    if args.solo_grafici:
        grafici(json.loads((CARTELLA_MEDIA / "confronto_ifs.json").read_text(encoding="utf-8")))
        return
    config = Config.load(CONFIG_P, project_root=RADICE)
    config_verifica = Config.load(CONFIG_VERIFICA, project_root=RADICE)
    soglia_tp = next(float(b.threshold) for b in config.targets if b.name == "tp")
    uscite = config.windows.output_slots
    emissioni, escluse = emissioni_disponibili(CARTELLA_RETROSPETTIVE, MODELLI, args.da, args.a)
    with np.load(emissioni[0].file[MODELLI[0]]) as primo:
        riquadro = primo["riquadro"].tolist()
        latitudini, longitudini = primo["latitudini"], primo["longitudini"]
    with xr.open_zarr(config.static_path, consolidated=True, chunks=None) as statici:
        quota_riquadro = quota_in_metri(
            np.asarray(
                statici["z"]
                .isel(
                    latitude=slice(riquadro[0], riquadro[1]),
                    longitude=slice(riquadro[2], riquadro[3]),
                )
                .values
            )
        )
    corse_ifs, usate = {}, []
    for emissione in emissioni:
        corsa = campi_ifs(
            emissione.istante,
            uscite,
            latitudini,
            longitudini,
            soglia_tp,
            ARCHIVIO_STEP,
            config_verifica.tables_dir / "ifs",
        )
        if corsa is None:
            escluse.append(f"{emissione.istante:%Y-%m-%d}: step IFS mancanti")
            continue
        corse_ifs[emissione.istante] = corsa
        usate.append(emissione)
    with (
        xr.open_zarr(STORE_STAZIONI, consolidated=None) as storico,
        xr.open_zarr(STORE_RECENTE, consolidated=None) as recente,
    ):
        anagrafica = storico.attrs["stazioni"]
        anagrafica = json.loads(anagrafica) if isinstance(anagrafica, str) else list(anagrafica)
        stazioni = stazioni_del_riquadro(anagrafica, latitudini, longitudini)
        storici = storico.isel(stazione=stazioni.indici)
        clima = climatologia_stazioni(
            storici["t2m"].values,
            storici["tp6"].values,
            pd.DatetimeIndex(pd.to_datetime(storici["valid_time"].values)),
            soglia_osservata_mm(soglia_tp),
        )
        recenti = recente.isel(stazione=stazioni.indici)
        osservate = Serie(
            pd.DatetimeIndex(pd.to_datetime(recenti["valid_time"].values)),
            np.asarray(recenti["t2m"].values, dtype=np.float64),
            np.asarray(recenti["tp6"].values, dtype=np.float64),
        )
    interpolazione = interpolazione_bilineare(latitudini, longitudini, stazioni.lat, stazioni.lon)
    quota_griglia = interpola(quota_riquadro, interpolazione)
    coppie = raccogli_stazioni(
        usate,
        stazioni,
        interpolazione,
        quota_griglia,
        osservate,
        clima,
        corse_ifs,
        None,
        uscite,
        soglia_tp,
    )
    istanti = [emissione.istante for emissione in usate]
    blocchi = blocchi_di_giorni(istanti, GIORNI_PER_BLOCCO)
    blocchi_lunghi = blocchi_di_giorni(istanti, GIORNI_PER_BLOCCO_LUNGHI)
    tutte = np.arange(len(stazioni.indici))
    vigo = np.array([stazioni.nomi.index(nome) for nome in STAZIONI_VIGO])
    # Sei decimali nel JSON: ogni testo arrotonda una volta sola, all'intero o al decimale.
    ampio = misure(coppie, tutte, blocchi, blocchi_lunghi, decimali=6)
    vicino = misure(coppie, vigo, blocchi, blocchi_lunghi, decimali=6)
    reti = {fonte: stazioni.fonti.count(fonte) for fonte in sorted(set(stazioni.fonti))}

    def con_entrambi(misura: dict) -> str:
        """Intervalli dei giorni 1-5 a blocchi di 5 e di 10 giorni e il vincitore con entrambi."""
        corti, lunghi = misura["complessiva_ic"], misura["complessiva_ic" + SUFFISSO_LUNGHI]
        return (
            f"[{corti[0]:+.0f}, {corti[1]:+.0f}], with {GIORNI_PER_BLOCCO_LUNGHI}-day blocks "
            f"[{lunghi[0]:+.0f}, {lunghi[1]:+.0f}]: {chi_vince(corti, lunghi)}"
        )

    def frase(gruppo: dict, dove: str) -> str:
        t, p = gruppo["t2m_mae"], gruppo["pioggia_brier"]
        return (
            f"{dove}: temperature error of WindowGist {t['complessiva_pct']:+.0f}% against IFS over days 1-5 "
            f"(95% interval {con_entrambi(t)}; day 1 {t['H_contro_IFS_pct'][0]:+.0f}%, day 5 "
            f"{t['H_contro_IFS_pct'][4]:+.0f}%); rain occurrence Brier {p['complessiva_pct']:+.0f}% "
            f"({con_entrambi(p)})."
        )

    risultato = {
        "periodo": [str(args.da), str(args.a)],
        "emissioni": len(usate),
        "escluse": escluse,
        "stazioni_riquadro": len(stazioni.indici),
        "reti": reti,
        "stazioni_vigo": list(STAZIONI_VIGO),
        "blocchi_degli_intervalli": {
            "giorni": GIORNI_PER_BLOCCO,
            "blocchi": int(np.unique(blocchi).size),
            "giorni_lunghi": GIORNI_PER_BLOCCO_LUNGHI,
            "blocchi_lunghi": int(np.unique(blocchi_lunghi).size),
        },
        "ampio": ampio,
        "vigo": vicino,
        "sintesi_ampia": frase(
            ampio, f"At the {len(stazioni.indici)} stations of the Eastern Alps"
        ),
        "sintesi_vigo": frase(vicino, "At the three valley stations around Vigo"),
    }

    def giorno_1(misura: dict, suffisso: str = "") -> list[float]:
        estremi = misura["H_contro_IFS_ic" + suffisso]
        return [estremi[0][0], estremi[1][0]]

    t_ampio, p_ampio, t_vigo = ampio["t2m_mae"], ampio["pioggia_brier"], vicino["t2m_mae"]
    risultato["sintesi_slide"] = "\n".join(
        (
            f"Error of WindowGist relative to IFS, negative = WindowGist better; {len(usate)} forecasts from "
            f"{args.da.day} {args.da:%B} to {args.a.day} {args.a:%B %Y}, never seen in training; a difference "
            f"is clear only if its 95% interval excludes zero with {GIORNI_PER_BLOCCO}- and "
            f"{GIORNI_PER_BLOCCO_LUNGHI}-day blocks.",
            f"**Day 1, {len(stazioni.indici)} stations of the Eastern Alps:** temperature "
            f"{t_ampio['H_contro_IFS_pct'][0]:+.0f}% ({chi_vince(giorno_1(t_ampio), giorno_1(t_ampio, SUFFISSO_LUNGHI))}), "
            f"rain occurrence {p_ampio['H_contro_IFS_pct'][0]:+.0f}% ({chi_vince(giorno_1(p_ampio), giorno_1(p_ampio, SUFFISSO_LUNGHI))}).",
            f"**Days 1-5 together:** temperature {t_ampio['complessiva_pct']:+.0f}% {con_entrambi(t_ampio)}; "
            f"rain occurrence {p_ampio['complessiva_pct']:+.0f}% {con_entrambi(p_ampio)}.",
            f"**Valley stations around Vigo:** temperature {t_vigo['H_contro_IFS_pct'][0]:+.0f}% on day 1 to "
            f"{t_vigo['H_contro_IFS_pct'][4]:+.0f}% on day 5: "
            f"{chi_vince(t_vigo['complessiva_ic'], t_vigo['complessiva_ic' + SUFFISSO_LUNGHI])}.",
        )
    )
    (CARTELLA_MEDIA / "confronto_ifs.json").write_text(
        json.dumps(risultato, indent=1), encoding="utf-8"
    )
    grafici(risultato)
    print(
        json.dumps(
            {k: risultato[k] for k in ("emissioni", "escluse", "stazioni_riquadro", "reti")},
            indent=1,
        )
    )
    print(risultato["sintesi_ampia"])
    print(risultato["sintesi_vigo"])
    for nome, gruppo in (("ampio", ampio), ("vigo", vicino)):
        for chiave, valori in gruppo.items():
            print(
                nome,
                chiave,
                {modello: v for modello, v in valori["per_modello"].items()},
                valori["H_contro_IFS_pct"],
                valori["coppie"],
            )


if __name__ == "__main__":
    main()
