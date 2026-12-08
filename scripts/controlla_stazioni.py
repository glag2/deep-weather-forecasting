"""Controlla le serie delle stazioni scaricate: copertura, valori impossibili e coerenza con ERA5.

Per ogni fonte oraria (ARPAV, Bolzano, GeoSphere, MeteoSvizzera SwissMetNet, DWD) legge
temperatura e pioggia oraria in UTC e riporta per stazione: primo e ultimo dato, completezza
oraria nel proprio periodo, anni 2002-2026 con almeno l'80% delle ore, valori fuori scala e
temperature bloccate (24 ore identiche). La coerenza si misura contro ERA5 alla cella piu'
vicina negli anni 2021-2022 (fuori validazione e fuori R): temperatura agli slot corretta di
6,5 C/km per la differenza di quota (correlazione e scarto), pioggia sulle 6 ore (correlazione).
Per le serie giornaliere di neve (MeteoSvizzera manuale, DWD) riporta solo la copertura.

Uso:
    python scripts/controlla_stazioni.py --config configs/h_6h_base.yaml
"""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from dwf.config import Config
from dwf.data.topography import quota_in_metri
from dwf.osservazioni import Stazione, leggi_stazioni
from dwf.registro import registra_esecuzione

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RADICE = PROJECT_ROOT / "datasets" / "stazioni"
GRADIENTE_C_PER_M = -0.0065
CONFRONTO = (pd.Timestamp("2021-01-01"), pd.Timestamp("2022-12-31 18:00"))
LIMITI_T = (-50.0, 45.0)
MAX_TP_ORARIA = 150.0


def _anagrafica(cartella: Path, fonte: str) -> dict[str, Stazione]:
    voci = json.loads((cartella / "anagrafica.json").read_text(encoding="utf-8"))["stazioni"]
    return {
        str(v["id"]): Stazione(fonte, str(v["id"]), v["nome"], float(v["lat"]), float(v["lon"]),
                               float(v["quota_m"]))
        for v in voci
    }


def leggi_meteoswiss() -> dict[Stazione, pd.DataFrame]:
    cartella = RADICE / "meteoswiss" / "ogd-smn"
    stazioni = _anagrafica(cartella, "meteoswiss")
    serie = {}
    for codice, stazione in stazioni.items():
        parti = []
        for file in sorted((cartella / codice).glob(f"ogd-smn_{codice}_h_*.csv")):
            tabella = pd.read_csv(file, sep=";", usecols=["reference_timestamp", "tre200h0",
                                                          "rre150h0"], encoding="latin-1")
            tabella.index = pd.to_datetime(tabella.pop("reference_timestamp"),
                                           format="%d.%m.%Y %H:%M")
            parti.append(tabella.rename(columns={"tre200h0": "t2m_c", "rre150h0": "tp_mm"}))
        if parti:
            unita = pd.concat(parti)
            serie[stazione] = unita[~unita.index.duplicated(keep="last")].sort_index()
    return serie


def _leggi_zip_dwd(file: Path, colonna: str) -> pd.Series:
    with zipfile.ZipFile(file) as archivio:
        nome = next(n for n in archivio.namelist() if n.startswith("produkt"))
        testo = archivio.read(nome).decode("latin-1")
    tabella = pd.read_csv(io.StringIO(testo), sep=";", skipinitialspace=True)
    valori = pd.to_numeric(tabella[colonna], errors="coerce").where(lambda s: s > -999)
    valori.index = pd.to_datetime(tabella["MESS_DATUM"].astype(str), format="%Y%m%d%H")
    return valori


def leggi_dwd() -> dict[Stazione, pd.DataFrame]:
    stazioni = _anagrafica(RADICE / "dwd" / "hourly_air_temperature", "dwd")
    pioggia_disponibile = _anagrafica(RADICE / "dwd" / "hourly_precipitation", "dwd")
    serie = {}
    for codice, stazione in stazioni.items():
        blocchi = {}
        for prodotto, colonna, nome in (("hourly_air_temperature", "TT_TU", "t2m_c"),
                                        ("hourly_precipitation", "R1", "tp_mm")):
            if nome == "tp_mm" and codice not in pioggia_disponibile:
                continue
            numero = str(int(codice)).zfill(5)
            pezzi = [_leggi_zip_dwd(f, colonna)
                     for f in sorted((RADICE / "dwd" / prodotto).rglob(f"*_{numero}_*.zip"))]
            if pezzi:
                unita = pd.concat(pezzi)
                blocchi[nome] = unita[~unita.index.duplicated(keep="last")].sort_index()
        if "t2m_c" in blocchi:
            serie[stazione] = pd.DataFrame(blocchi)
    return serie


def riepilogo_serie(stazione: Stazione, tabella: pd.DataFrame) -> dict[str, object]:
    temperatura = tabella["t2m_c"].dropna() if "t2m_c" in tabella else pd.Series(dtype=float)
    pioggia = tabella["tp_mm"].dropna() if "tp_mm" in tabella else pd.Series(dtype=float)
    riga: dict[str, object] = {"fonte": stazione.fonte, "id": stazione.id, "nome": stazione.nome,
                               "quota_m": stazione.quota_m}
    if temperatura.empty:
        return riga | {"t_dal": None}
    ore = pd.date_range(temperatura.index.min().floor("h"), temperatura.index.max().floor("h"),
                        freq="h")
    per_anno = temperatura.groupby(temperatura.index.year).size()
    anni_pieni = [int(a) for a, n in per_anno.items() if n >= 0.8 * 8760 and 2002 <= a <= 2026]
    bloccate = (temperatura.diff().eq(0).astype(int)
                .groupby(temperatura.diff().ne(0).cumsum()).transform("sum") >= 23).sum()
    return riga | {
        "t_dal": temperatura.index.min().date(), "t_al": temperatura.index.max().date(),
        "t_completezza": len(temperatura) / max(len(ore), 1),
        "anni_pieni": len(anni_pieni),
        "t_fuori_scala": int(((temperatura < LIMITI_T[0]) | (temperatura > LIMITI_T[1])).sum()),
        "t_bloccate_ore": int(bloccate),
        "tp_dal": pioggia.index.min().date() if not pioggia.empty else None,
        "tp_negativa": int((pioggia < 0).sum()),
        "tp_eccessiva": int((pioggia > MAX_TP_ORARIA).sum()),
    }


def coerenza_era5(serie: dict[Stazione, pd.DataFrame], config: Config) -> pd.DataFrame:
    store = xr.open_zarr(config.zarr_path, consolidated=True)
    tempi = pd.to_datetime(store["valid_time"].values)
    scelti = np.flatnonzero((tempi >= CONFRONTO[0]) & (tempi <= CONFRONTO[1]))
    latitudini, longitudini = store["latitude"].values, store["longitude"].values
    statici = xr.open_zarr(config.static_path, consolidated=True)
    quota_celle = quota_in_metri(np.asarray(statici["z"].values))
    celle = {
        s: (int(np.abs(latitudini - s.lat).argmin()), int(np.abs(longitudini - s.lon).argmin()))
        for s in serie
    }
    uniche = sorted(set(celle.values()))
    punti = {"latitude": xr.DataArray([c[0] for c in uniche], dims="cella"),
             "longitude": xr.DataArray([c[1] for c in uniche], dims="cella")}
    blocco = store[["t2m", "tp"]].isel(slot=scelti, **punti).load()
    t2m = blocco["t2m"].values
    t2m = t2m - 273.15 if np.nanmean(t2m) > 150 else t2m
    tp = blocco["tp"].values * 1000.0
    istanti = tempi[scelti]
    colonna = {cella: indice for indice, cella in enumerate(uniche)}
    righe = []
    for stazione, tabella in serie.items():
        indice = colonna[celle[stazione]]
        correzione = GRADIENTE_C_PER_M * (stazione.quota_m - float(quota_celle[celle[stazione]]))
        era5_t = pd.Series(t2m[:, indice] + correzione, index=istanti)
        oss_t = tabella["t2m_c"].reindex(istanti) if "t2m_c" in tabella else None
        riga = {"fonte": stazione.fonte, "id": stazione.id,
                "dquota_m": stazione.quota_m - float(quota_celle[celle[stazione]])}
        if oss_t is not None and oss_t.notna().sum() > 200:
            validi = oss_t.notna()
            riga |= {"t_coppie": int(validi.sum()),
                     "t_corr": float(np.corrcoef(oss_t[validi], era5_t[validi])[0, 1]),
                     "t_scarto": float((oss_t[validi] - era5_t[validi]).mean())}
        if "tp_mm" in tabella:
            somma_6h = tabella["tp_mm"].rolling("6h", min_periods=6).sum().reindex(istanti)
            validi = somma_6h.notna()
            if validi.sum() > 200:
                riga |= {"tp_coppie": int(validi.sum()),
                         "tp_corr": float(np.corrcoef(somma_6h[validi],
                                                      tp[validi.to_numpy(), indice])[0, 1])}
        righe.append(riga)
    return pd.DataFrame(righe)


def copertura_neve() -> list[str]:
    righe = []
    cartella = RADICE / "meteoswiss" / "ogd-nime"
    anni = []
    for file in sorted(cartella.glob("*/ogd-nime_*_d_*.csv")):
        tabella = pd.read_csv(file, sep=";", usecols=["reference_timestamp", "hns000d0"],
                              encoding="latin-1")
        date = pd.to_datetime(tabella.loc[tabella["hns000d0"].notna(), "reference_timestamp"],
                              format="%d.%m.%Y %H:%M")
        if not date.empty:
            anni.append((file.parent.name, date.min().year, date.max().date()))
    stazioni = {nome for nome, _, _ in anni}
    dal_2002 = {nome for nome, primo, ultimo in anni if primo <= 2002 and ultimo.year >= 2026}
    righe.append(f"MeteoSvizzera neve fresca manuale (hns000d0, 06-06 UTC): {len(stazioni)} "
                 f"stazioni, {len(dal_2002)} coprono 2002-2026")
    file_dwd = list((RADICE / "dwd" / "daily_more_precip").rglob("*.zip"))
    righe.append(f"DWD giornalieri con neve (more_precip): {len(file_dwd)} archivi")
    return righe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = Config.load(args.config, project_root=PROJECT_ROOT)

    serie = leggi_stazioni(RADICE) | leggi_meteoswiss() | leggi_dwd()
    print(f"{len(serie)} stazioni orarie lette", flush=True)
    riepilogo = pd.DataFrame([riepilogo_serie(s, t) for s, t in serie.items()])
    coerenza = coerenza_era5(serie, config)
    tabella = riepilogo.merge(coerenza, on=["fonte", "id"], how="left")
    uscita = RADICE / "controllo_stazioni.csv"
    tabella.to_csv(uscita, index=False)

    for fonte, parte in tabella.groupby("fonte"):
        con_t = parte[parte["t_dal"].notna()]
        print(f"\n== {fonte}: {len(parte)} stazioni, {len(con_t)} con temperatura oraria")
        print(f"  periodo: dal {con_t.t_dal.min()} al {con_t.t_al.max()}; completezza mediana "
              f"{con_t.t_completezza.median():.2f}; anni pieni (>= 80%) mediana "
              f"{con_t.anni_pieni.median():.0f}, massimo {con_t.anni_pieni.max():.0f}")
        print(f"  valori fuori scala T {int(con_t.t_fuori_scala.sum())}, ore bloccate "
              f"{int(con_t.t_bloccate_ore.sum())}, pioggia negativa "
              f"{int(parte.tp_negativa.fillna(0).sum())}, pioggia > {MAX_TP_ORARIA:.0f} mm/h "
              f"{int(parte.tp_eccessiva.fillna(0).sum())}")
        print(f"  contro ERA5 2021-22: T corr mediana {parte.t_corr.median():.3f} "
              f"(min {parte.t_corr.min():.3f}), scarto mediano {parte.t_scarto.median():+.2f} C; "
              f"pioggia 6 h corr mediana {parte.tp_corr.median():.2f}")
        sospette = parte[(parte.t_corr < 0.9) | (parte.t_scarto.abs() > 3)]
        for _, riga in sospette.iterrows():
            print(f"  SOSPETTA {riga['id']} {riga['nome']} ({riga['quota_m']:.0f} m, dquota "
                  f"{riga['dquota_m']:+.0f}): corr {riga['t_corr']:.3f}, scarto "
                  f"{riga['t_scarto']:+.2f} C")
    for riga in copertura_neve():
        print("\n" + riga)
    print(f"\ntabella completa in {uscita}")


if __name__ == "__main__":
    with registra_esecuzione("controlla_stazioni"):
        main()
