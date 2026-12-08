"""Serie orarie UTC delle stazioni scaricate (ARPAV, Bolzano, GeoSphere, MeteoSvizzera, DWD).

Ogni serie ha indice orario UTC (fine dell'ora) e colonne `t2m_c` e `tp_mm` (somma dell'ora che
finisce all'indice). Convenzioni delle fonti:
- ARPAV: ora solare (UTC+1) a fine ora, `ORA` 01-24 (00 del giorno dopo), temperatura media
  oraria, `>>` dato mancante; l'archivio del tempo reale (`tempo_reale/`, scritto da
  `dwf.data.arpav_tempo_reale`) e' gia' orario in UTC e riempie le ore che l'archivio pubblicato
  non ha ancora (~8 giorni di ritardo);
- Bolzano: temperatura a 10 minuti e pioggia a 5 minuti, fuso CET/CEST esplicito; la
  temperatura e' il valore all'ora piena, la pioggia la somma dei valori in (h-1, h], solo per
  ore complete;
- GeoSphere `klima-v2-1h`: UTC, valore all'ora piena o somma dell'ora precedente; `rr` < 0
  (codice "nessuna precipitazione") vale 0;
- MeteoSvizzera SwissMetNet orario (`tre200h0`, `rre150h0`): UTC, ore (h-1 h, h] dal 2018; le ore
  prima del 2018 seguono l'orario SYNOP, (h-20', h+40'], e si riportano su (h-1 h, h]
  (`serie_meteoswiss`);
- DWD orario (`TT_TU`, `R1`): UTC, istanti come pubblicati.

Gli store d'ingresso del modello hanno i valori orari agli slot come li danno le fonti
(`valori_agli_slot`). Per le verifiche la temperatura vera e' quella all'istante dello slot,
stimata dalle due ore attorno per le fonti con medie orarie (`verita_agli_slot`).

Uso:
    serie = leggi_stazioni(Path("datasets/stazioni"))
    t2m, tp = valori_agli_slot(serie[stazione], istanti_slot)
    t2m_vera, tp = verita_agli_slot(serie[stazione], istanti_slot, stazione.fonte)
"""

from __future__ import annotations

import io
import json
import zipfile
from collections.abc import Collection
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ORE_PER_SLOT = 6
LIMITI_T2M_C = (-50.0, 45.0)
MAX_TP_ORARIA_MM = 150.0
_FUSI = {"CET": "+01:00", "CEST": "+02:00"}
CARTELLA_TEMPO_REALE_ARPAV = "tempo_reale"
# Sensori di temperatura dell'API ARPAV in tempo reale, dal preferito: le stazioni nivometriche
# hanno il termometro a 5 o 8 m.
TEMPERATURE_ARPAV = ("TARIA2M", "TARIA5M", "TARIA8M")
PIOGGIA_ARPAV = "PREC"
# MeteoSvizzera (opendatadocs.meteoswiss.ch/general/download, "Time stamps and time intervals"):
# l'ora con etichetta 16:00 e' fatta dai valori a 10 minuti 15:10-16:00, cioe' (15:00, 16:00];
# prima del 2018 da quelli 15:50-16:40 dell'orario SYNOP, cioe' (15:40, 16:40].
INIZIO_ORE_METEOSWISS = pd.Timestamp("2018-01-01")
RITARDO_ORE_SYNOP = pd.Timedelta(minutes=40)
# Fonti la cui temperatura oraria e' la media dell'ora che finisce all'indice, (h-1 h, h]: ARPAV
# (`TEMP_MED`; il tempo reale con `_per_ora`) e MeteoSvizzera (`tre200h0`). Le altre danno il
# valore all'ora piena: GeoSphere `tl` ("Stunden-Messwert"; le medie sono "Stunden-Mittelwert"),
# Bolzano (il valore a 10 minuti dell'ora piena), DWD (orari dai SYNOP dal 2001).
FONTI_CON_MEDIE_ORARIE = frozenset({"arpav", "meteoswiss"})


@dataclass(frozen=True)
class Stazione:
    fonte: str
    id: str
    nome: str
    lat: float
    lon: float
    quota_m: float


def _da_anagrafica(fonte: str, voci: list[dict]) -> dict[str, Stazione]:
    stazioni = {}
    for voce in voci:
        quota = voce.get("quota_m", voce.get("altitude"))
        if quota is None:
            # Senza quota (GeoSphere 11808, `altitude` null dal 02/12/2026) la temperatura non si
            # riporta alla stazione: si salta, come altrove le stazioni senza quota nota.
            print(f"{fonte} {voce['id']}: senza quota nell'anagrafica, saltata", flush=True)
            continue
        stazioni[str(voce["id"])] = Stazione(
            fonte,
            str(voce["id"]),
            voce.get("nome") or voce.get("name"),
            float(voce["lat"]),
            float(voce["lon"]),
            float(quota),
        )
    return stazioni


def leggi_arpav(
    cartella: Path, anni: Collection[int] | None = None
) -> dict[Stazione, pd.DataFrame]:
    """Archivio ARPAV in `cartella`: file orari pubblicati e tempo reale. Con `anni`, dei file
    pubblicati (`orari/<codice>_<anno>.csv`) solo quelli di quegli anni e quelli con un nome
    diverso; senza, tutti. Il tempo reale si legge sempre intero."""
    anagrafica = json.loads((cartella / "anagrafica.json").read_text(encoding="utf-8"))
    stazioni = _da_anagrafica("arpav", anagrafica["stazioni"])
    parti: dict[str, list[pd.DataFrame]] = {}
    for file in sorted((cartella / "orari").glob("*.csv")):
        anno = file.stem.rsplit("_", 1)[-1]
        if anni is not None and anno.isdigit() and int(anno) not in anni:
            continue
        tabella = pd.read_csv(file, sep=";", na_values=[">>"], dtype={"IDSTAZIONE": str})
        if tabella.empty:
            continue
        giorno = pd.to_datetime(
            dict(year=tabella["ANNO"], month=tabella["MESE"], day=tabella["GIORNO"])
        )
        tempo = giorno + pd.to_timedelta(tabella["ORA"], unit="h") - pd.Timedelta(hours=1)
        colonne = {"t2m_c": tabella.get("TEMP_MED"), "tp_mm": tabella.get("PREC")}
        parti.setdefault(file.stem.split("_")[0], []).append(
            pd.DataFrame(
                {
                    nome: (valori.to_numpy(dtype=float) if valori is not None else np.nan)
                    for nome, valori in colonne.items()
                },
                index=pd.DatetimeIndex(tempo),
            )
        )
    tempo_reale = {
        file.stem: tabella_tempo_reale_arpav(file)
        for file in sorted((cartella / CARTELLA_TEMPO_REALE_ARPAV).glob("*.csv"))
    }
    serie = {}
    for codice in sorted(set(parti) | set(tempo_reale)):
        if codice not in stazioni:
            continue
        pubblicato = unisci_serie(parti[codice]) if codice in parti else None
        reale = tempo_reale.get(codice)
        if pubblicato is None:
            tabella = reale
        elif reale is None:
            tabella = pubblicato
        else:
            # L'orario pubblicato prevale; il tempo reale riempie le ore che non ha.
            tabella = pubblicato.combine_first(reale)
        serie[stazioni[codice]] = unisci_serie([tabella])
    return serie


def tabella_tempo_reale_arpav(file: Path) -> pd.DataFrame:
    """Un file dell'archivio del tempo reale ARPAV: ore UTC a fine ora, `t2m_c` e `tp_mm`."""
    return pd.read_csv(file, index_col="tempo", parse_dates=["tempo"])


def _per_ora(valori: pd.Series, *, media: bool, quota_minima: float) -> pd.Series:
    """Valori sub-orari nell'ora che finisce in h, (h-1, h]: media o somma delle ore con almeno
    `quota_minima` dei valori attesi al passo della serie."""
    passo = pd.Series(valori.index).diff().median()
    valido = pd.notna(passo) and passo > pd.Timedelta(0)
    attesi = int(pd.Timedelta(hours=1) / passo) if valido else 1
    validi = valori.dropna()
    gruppi = validi.groupby(validi.index.ceil("h"))
    risultato = gruppi.mean() if media else gruppi.sum()
    return risultato[gruppi.count() >= quota_minima * attesi]


def serie_arpav_tempo_reale(righe: list[dict]) -> pd.DataFrame | None:
    """Tabella oraria UTC dalle righe di `meteo_meteogrammi_tabella` dell'API ARPAV.

    `dataora` e' in ora solare (UTC+1) a fine intervallo, come nell'archivio pubblicato. La
    temperatura e' la media dei valori a 10 minuti dell'ora (lo storico ha `TEMP_MED`), con
    almeno meta' dei valori; la pioggia la somma dei valori a 5 minuti, solo per ore complete.
    """
    tabella = pd.DataFrame(righe, columns=["tipo", "dataora", "valore"])
    if tabella.empty:
        return None
    tempo = pd.to_datetime(tabella["dataora"]) - pd.Timedelta(hours=1)
    valori = pd.to_numeric(tabella["valore"], errors="coerce")
    sensore = next((nome for nome in TEMPERATURE_ARPAV if (tabella["tipo"] == nome).any()), None)
    colonne = {}
    for nome, tipo, media, quota_minima in (
        ("t2m_c", sensore, True, 0.5),
        ("tp_mm", PIOGGIA_ARPAV, False, 1.0),
    ):
        scelte = (tabella["tipo"] == tipo).to_numpy()
        if tipo is None or not scelte.any():
            continue
        serie = pd.Series(
            valori[scelte].to_numpy(dtype=float), index=pd.DatetimeIndex(tempo[scelte])
        ).sort_index()
        colonne[nome] = _per_ora(serie, media=media, quota_minima=quota_minima)
    if not colonne:
        return None
    return unisci_serie([pd.DataFrame(colonne)])


def _tempo_bolzano(testo: pd.Series) -> pd.DatetimeIndex:
    fuso = testo.str.extract(r"(CEST|CET)$")[0].map(_FUSI)
    locale = testo.str.replace(r"(CEST|CET)$", "", regex=True)
    return pd.DatetimeIndex(pd.to_datetime(locale + fuso, utc=True).dt.tz_localize(None))


def leggi_bolzano(cartella: Path) -> dict[Stazione, pd.DataFrame]:
    anagrafica = json.loads((cartella / "anagrafica.json").read_text(encoding="utf-8"))
    stazioni = _da_anagrafica("bolzano", anagrafica["stazioni"])
    serie = {}
    for codice, stazione in stazioni.items():
        temperatura = cartella / "10min" / f"{codice}_LT.csv"
        pioggia = cartella / "10min" / f"{codice}_N.csv"
        tabella = serie_bolzano(
            pd.read_csv(temperatura, sep=";") if temperatura.exists() else None,
            pd.read_csv(pioggia, sep=";") if pioggia.exists() else None,
        )
        if tabella is not None:
            serie[stazione] = tabella
    return serie


def serie_bolzano(
    temperatura: pd.DataFrame | None, pioggia: pd.DataFrame | None
) -> pd.DataFrame | None:
    """Tabella oraria da `DATE`/`VALUE` del servizio di Bolzano (temperatura `LT`, pioggia `N`)."""
    colonne = {}
    if temperatura is not None and not temperatura.empty:
        valori = pd.Series(
            pd.to_numeric(temperatura["VALUE"], errors="coerce").to_numpy(dtype=float),
            index=_tempo_bolzano(temperatura["DATE"]),
        )
        colonne["t2m_c"] = valori[valori.index.minute == 0]
    if pioggia is not None and not pioggia.empty:
        valori = pd.Series(
            pd.to_numeric(pioggia["VALUE"], errors="coerce").to_numpy(dtype=float),
            index=_tempo_bolzano(pioggia["DATE"]),
        )
        # (h-1, h]: le etichette dopo h-1 fino a h appartengono all'ora che finisce in h.
        ora = valori.index.ceil("h")
        raggruppati = valori.groupby(ora)
        somme = raggruppati.sum()
        # La pioggia arriva a 5 minuti (12 valori per ora), non a 10 come la temperatura.
        passo = pd.Series(valori.index).diff().median()
        attesi = int(pd.Timedelta(hours=1) / passo) if pd.notna(passo) else 6
        colonne["tp_mm"] = somme[raggruppati.count() == attesi]
    if not colonne:
        return None
    return unisci_serie([pd.DataFrame(colonne)])


def leggi_geosphere(cartella: Path) -> dict[Stazione, pd.DataFrame]:
    anagrafica = json.loads((cartella / "anagrafica.json").read_text(encoding="utf-8"))
    # Le voci con `group_id` sono sotto-stazioni dello stesso sito: si tiene la principale.
    principali = [
        voce for voce in anagrafica["stazioni"]["klima-v2-1h"] if voce.get("group_id") is None
    ]
    stazioni = _da_anagrafica("geosphere", principali)
    serie = {}
    for codice, stazione in stazioni.items():
        file = cartella / "klima-v2-1h" / f"{codice}.csv"
        if not file.exists():
            continue
        dati = pd.read_csv(file, usecols=["time", "tl", "rr"])
        serie[stazione] = serie_geosphere(dati["time"], dati["tl"], dati["rr"])
    return serie


def serie_geosphere(tempo: pd.Series, tl: pd.Series, rr: pd.Series) -> pd.DataFrame:
    """Tabella oraria da `klima-v2-1h` (istanti con fuso, `tl` in C, `rr` in mm)."""
    indice = pd.DatetimeIndex(pd.to_datetime(tempo, utc=True).dt.tz_localize(None))
    return unisci_serie(
        [
            pd.DataFrame(
                {
                    "t2m_c": pd.to_numeric(tl, errors="coerce").to_numpy(dtype=float),
                    "tp_mm": pd.to_numeric(rr, errors="coerce").clip(lower=0).to_numpy(dtype=float),
                },
                index=indice,
            )
        ]
    )


def leggi_meteoswiss(cartella: Path) -> dict[Stazione, pd.DataFrame]:
    """SwissMetNet orario: `cartella` e' `meteoswiss/ogd-smn`, un CSV per periodo e stazione."""
    anagrafica = json.loads((cartella / "anagrafica.json").read_text(encoding="utf-8"))
    stazioni = _da_anagrafica("meteoswiss", anagrafica["stazioni"])
    serie = {}
    for codice, stazione in stazioni.items():
        file = sorted((cartella / codice).glob(f"ogd-smn_{codice}_h_*.csv"))
        if file:
            serie[stazione] = serie_meteoswiss([percorso.read_bytes() for percorso in file])
    return serie


def serie_meteoswiss(contenuti: list[bytes]) -> pd.DataFrame:
    """I CSV orari di una stazione (periodi storici e recente; per un'ora in piu' file vale
    l'ultimo) in una tabella oraria UTC con le ore (h-1 h, h]. Le ore prima del 2018 si
    riportano dopo l'unione, cosi' la prima ora di un file storico usa l'ultima del precedente."""
    tabelle = [_tabella_pubblicata_meteoswiss(contenuto) for contenuto in contenuti]
    return _ore_synop_a_fine_ora(unisci_serie(tabelle))


def tabella_meteoswiss(contenuto: bytes) -> pd.DataFrame:
    """Un CSV orario SwissMetNet (`;`, Windows-1252) in tabella oraria UTC con le ore (h-1 h, h],
    quelle prima del 2018 riportate dall'orario SYNOP (`_ore_synop_a_fine_ora`)."""
    return _ore_synop_a_fine_ora(_tabella_pubblicata_meteoswiss(contenuto))


def _tabella_pubblicata_meteoswiss(contenuto: bytes) -> pd.DataFrame:
    """Un CSV orario SwissMetNet con le etichette orarie come pubblicate."""
    colonne = {"t2m_c": "tre200h0", "tp_mm": "rre150h0"}
    tabella = pd.read_csv(
        io.BytesIO(contenuto), sep=";", encoding="latin-1",
        usecols=lambda nome: nome in {"reference_timestamp", *colonne.values()},
    )
    indice = pd.DatetimeIndex(
        pd.to_datetime(tabella["reference_timestamp"], format="%d.%m.%Y %H:%M")
    )
    return pd.DataFrame(
        {
            nome: (
                pd.to_numeric(tabella[colonna], errors="coerce").to_numpy(dtype=float)
                if colonna in tabella
                else np.nan
            )
            for nome, colonna in colonne.items()
        },
        index=indice,
    )


def _ore_synop_a_fine_ora(tabella: pd.DataFrame) -> pd.DataFrame:
    """Le ore prima del 2018, (h-20', h+40'], riportate su (h-1 h, h] come quelle dal 2018, che
    restano come sono: ogni ora e' la media delle due ore SYNOP che la coprono pesate per la
    sovrapposizione, 2/3 quella con etichetta h-1 h e 1/3 quella con etichetta h (temperatura
    media, e pioggia supposta uniforme dentro l'ora); NaN se una delle due manca."""
    synop = tabella.index < INIZIO_ORE_METEOSWISS
    if not synop.any():
        return tabella
    vecchie = unisci_serie([tabella.loc[synop]])
    precedenti = vecchie.reindex(vecchie.index - pd.Timedelta(hours=1)).to_numpy()
    peso = RITARDO_ORE_SYNOP / pd.Timedelta(hours=1)
    spostate = pd.DataFrame(
        peso * precedenti + (1.0 - peso) * vecchie.to_numpy(),
        index=vecchie.index,
        columns=vecchie.columns,
    )
    dal_2018 = tabella.loc[~synop]
    return pd.concat([spostate, dal_2018]) if len(dal_2018) else spostate


def leggi_dwd(cartella: Path, solo_pioggia_entro_km: float = 0.0) -> dict[Stazione, pd.DataFrame]:
    """DWD orario: `cartella` e' `dwd`, con `hourly_air_temperature` e `hourly_precipitation`.

    Le stazioni sono quelle con la temperatura; quelle di sola pioggia entrano se distano al piu'
    `solo_pioggia_entro_km` dal punto della loro anagrafica (0: nessuna).
    """
    temperature = cartella / "hourly_air_temperature"
    piogge = cartella / "hourly_precipitation"
    voci = json.loads((temperature / "anagrafica.json").read_text(encoding="utf-8"))["stazioni"]
    con_temperatura = {str(voce["id"]) for voce in voci}
    if solo_pioggia_entro_km > 0:
        anagrafica_piogge = json.loads((piogge / "anagrafica.json").read_text(encoding="utf-8"))
        voci = voci + [
            voce
            for voce in anagrafica_piogge["stazioni"]
            if str(voce["id"]) not in con_temperatura
            and voce["distanza_km"] <= solo_pioggia_entro_km
        ]
    stazioni = _da_anagrafica("dwd", voci)
    serie = {}
    for codice, stazione in stazioni.items():
        numero = str(int(codice)).zfill(5)
        colonne = {}
        for nome, prodotto, colonna in (("t2m_c", temperature, "TT_TU"), ("tp_mm", piogge, "R1")):
            pezzi = [
                serie_zip_dwd(file.read_bytes(), colonna)
                for file in sorted(prodotto.rglob(f"*_{numero}_*.zip"))
            ]
            if pezzi:
                unita = pd.concat(pezzi)
                colonne[nome] = unita[~unita.index.duplicated(keep="last")]
        if "t2m_c" in colonne or (codice not in con_temperatura and "tp_mm" in colonne):
            serie[stazione] = unisci_serie([pd.DataFrame(colonne)])
    return serie


def serie_zip_dwd(contenuto: bytes, colonna: str, formato: str = "%Y%m%d%H") -> pd.Series:
    """La `colonna` del file `produkt*` di uno zip DWD, indice UTC; -999 e' mancante."""
    with zipfile.ZipFile(io.BytesIO(contenuto)) as archivio:
        nome = next(n for n in archivio.namelist() if n.startswith("produkt"))
        testo = archivio.read(nome).decode("latin-1")
    tabella = pd.read_csv(io.StringIO(testo), sep=";", skipinitialspace=True)
    valori = pd.to_numeric(tabella[colonna], errors="coerce").where(lambda serie: serie > -999)
    valori.index = pd.to_datetime(tabella["MESS_DATUM"].astype(str).str.strip(), format=formato)
    return valori.astype(float)


def unisci_serie(blocchi: list[pd.DataFrame]) -> pd.DataFrame:
    """Tabelle orarie della stessa stazione in una, senza istanti doppi ne' valori impossibili.

    Per un istante presente in piu' tabelle vale l'ultima tabella della lista.
    """
    tabella = pd.concat(blocchi).sort_index(kind="mergesort")
    tabella = tabella[~tabella.index.duplicated(keep="last")]
    tabella = tabella.reindex(columns=["t2m_c", "tp_mm"]).astype(float)
    # Valori fisicamente impossibili (es. 332,7 C a Passo Poma nel 2022) diventano mancanti.
    tabella["t2m_c"] = tabella["t2m_c"].where(tabella["t2m_c"].between(*LIMITI_T2M_C))
    tabella["tp_mm"] = tabella["tp_mm"].where(tabella["tp_mm"].between(0.0, MAX_TP_ORARIA_MM))
    return tabella


def leggi_stazioni(radice: Path) -> dict[Stazione, pd.DataFrame]:
    """Tutte le stazioni vicine disponibili sotto `radice` (una sottocartella per fonte)."""
    lettori = {"arpav": leggi_arpav, "bolzano": leggi_bolzano, "geosphere": leggi_geosphere}
    serie = {}
    for fonte, lettore in lettori.items():
        if (radice / fonte / "anagrafica.json").exists():
            serie.update(lettore(radice / fonte))
    return serie


def valori_agli_slot(
    tabella: pd.DataFrame, istanti: list[datetime]
) -> tuple[np.ndarray, np.ndarray]:
    """Temperatura oraria degli `istanti` come la da' la fonte (per `FONTI_CON_MEDIE_ORARIE` la
    media dell'ora che finisce li') e pioggia nelle 6 ore precedenti; NaN se manca un'ora. Sono i
    valori degli store d'ingresso; la verita' delle verifiche e' `verita_agli_slot`."""
    indice = pd.DatetimeIndex(istanti)
    t2m = tabella["t2m_c"].reindex(indice).to_numpy()
    ore = [indice - timedelta(hours=passo) for passo in range(ORE_PER_SLOT)]
    pioggia = np.stack([tabella["tp_mm"].reindex(ora).to_numpy() for ora in ore])
    return t2m, pioggia.sum(axis=0)


def verita_agli_slot(
    tabella: pd.DataFrame, istanti: list[datetime], fonte: str
) -> tuple[np.ndarray, np.ndarray]:
    """Verita' delle verifiche agli `istanti` per una stazione di `fonte`: temperatura all'istante
    e pioggia nelle 6 ore precedenti (`valori_agli_slot`). Per `FONTI_CON_MEDIE_ORARIE` la
    temperatura all'istante t e' la media delle due medie orarie attorno, (m(t) + m(t + 1 h)) / 2,
    NaN se ne manca una (decisione dell'autore del 06/12/2026)."""
    t2m, pioggia = valori_agli_slot(tabella, istanti)
    if fonte in FONTI_CON_MEDIE_ORARIE:
        ora_dopo = pd.DatetimeIndex(istanti) + pd.Timedelta(hours=1)
        t2m = (t2m + tabella["t2m_c"].reindex(ora_dopo).to_numpy()) / 2.0
    return t2m, pioggia


__all__ = [
    "CARTELLA_TEMPO_REALE_ARPAV",
    "FONTI_CON_MEDIE_ORARIE",
    "Stazione",
    "leggi_arpav",
    "leggi_bolzano",
    "leggi_dwd",
    "leggi_geosphere",
    "leggi_meteoswiss",
    "leggi_stazioni",
    "serie_arpav_tempo_reale",
    "serie_bolzano",
    "serie_geosphere",
    "serie_meteoswiss",
    "serie_zip_dwd",
    "tabella_meteoswiss",
    "tabella_tempo_reale_arpav",
    "unisci_serie",
    "valori_agli_slot",
    "verita_agli_slot",
]
