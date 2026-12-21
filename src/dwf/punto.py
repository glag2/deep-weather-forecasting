"""Previsione a un punto: interpolazione dalla griglia e correzione della quota reale.

La griglia a 0,25 gradi ha una quota media per cella che in montagna puo' differire di
centinaia di metri da quella del punto (PDI: cella 1463 m, paese 951 m). La
temperatura si riporta alla quota reale con un gradiente termico; le altre variabili si
interpolano senza correzione. La quota reale si legge da un tile DEM GeoTIFF 1x1 grado.

Uso:
    quota = quota_da_tile(percorso_tile, 46.5, 12.5)
    serie = previsione_al_punto(campi, latitudini, longitudini, quota_griglia,
                                46.5, 12.5, quota)
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np

from dwf.credentials import parse_env_file

# PDI = punto di interesse. Le coordinate esatte non stanno nel repository: si leggono dalla
# variabile DWF_PDI ("lat,lon"), nell'ambiente o nel `.env` della radice; senza, vale il centro
# arrotondato. Il punto di focus dell'addestramento (12,5308 E) e' un altro, su un rilievo vicino.
PDI_ARROTONDATO = (46.5, 12.5)
FILE_ENV = Path(__file__).resolve().parents[2] / ".env"


def centro_pdi(file_env: Path = FILE_ENV) -> tuple[float, float]:
    """Latitudine e longitudine del punto di interesse."""
    testo = os.environ.get("DWF_PDI")
    if not testo and file_env.exists():
        testo = parse_env_file(file_env).get("DWF_PDI")
    if not testo:
        return PDI_ARROTONDATO
    lat, lon = (float(parte) for parte in testo.split(","))
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        raise ValueError("DWF_PDI fuori dai limiti: attese latitudine e longitudine in gradi")
    return lat, lon


PDI_CENTRO = centro_pdi()

# Gradiente annuo medio nelle Alpi orientali italiane: -0,54...-0,58 °C/100 m secondo
# Rolland 2003 (J. Climate 16, 1032). Il ciclo stagionale e le inversioni invernali di
# fondovalle si stimeranno dalle stazioni; 6,5 K/km dell'atmosfera standard e' meno adatto.
GRADIENTE_TERMICO_K_PER_M = -0.0056

TAG_MODEL_PIXEL_SCALE = 33550
TAG_MODEL_TIEPOINT = 33922


def nome_tile_copernicus(lat: float, lon: float) -> str:
    """Nome del tile Copernicus DEM GLO-30 (1x1 grado, angolo sud-ovest) che contiene il punto."""
    sud, ovest = math.floor(lat), math.floor(lon)
    ns = f"{'N' if sud >= 0 else 'S'}{abs(sud):02d}"
    eo = f"{'E' if ovest >= 0 else 'W'}{abs(ovest):03d}"
    return f"Copernicus_DSM_COG_10_{ns}_00_{eo}_00_DEM.tif"


def quota_da_tile(percorso: Path, lat: float, lon: float) -> float:
    """Quota in metri del pixel che contiene il punto, da un GeoTIFF in coordinate geografiche."""
    from PIL import Image

    with Image.open(percorso) as immagine:
        scala = immagine.tag_v2.get(TAG_MODEL_PIXEL_SCALE)
        aggancio = immagine.tag_v2.get(TAG_MODEL_TIEPOINT)
        if scala is None or aggancio is None:
            raise ValueError(f"{percorso}: mancano i tag di georeferenziazione")
        passo_lon, passo_lat = float(scala[0]), float(scala[1])
        lon_origine, lat_origine = float(aggancio[3]), float(aggancio[4])
        colonna = math.floor((lon - lon_origine) / passo_lon)
        riga = math.floor((lat_origine - lat) / passo_lat)
        larghezza, altezza = immagine.size
        if not (0 <= riga < altezza and 0 <= colonna < larghezza):
            raise ValueError(f"Il punto {lat}, {lon} e' fuori dal tile {percorso.name}")
        valore = float(np.asarray(immagine, dtype=np.float32)[riga, colonna])
    if not math.isfinite(valore) or valore < -500.0:
        raise ValueError(f"Quota non valida nel tile: {valore}")
    return valore


def pesi_bilineari(
    latitudes: np.ndarray, longitudes: np.ndarray, lat: float, lon: float
) -> tuple[tuple[int, int], tuple[int, int], np.ndarray]:
    """Righe, colonne e pesi 2x2 dei quattro nodi attorno al punto; latitudini anche decrescenti."""
    latitudes = np.asarray(latitudes, dtype=np.float64)
    longitudes = np.asarray(longitudes, dtype=np.float64)
    if not (min(latitudes[0], latitudes[-1]) <= lat <= max(latitudes[0], latitudes[-1])):
        raise ValueError(f"Latitudine {lat} fuori dalla griglia")
    if not (longitudes[0] <= lon <= longitudes[-1]):
        raise ValueError(f"Longitudine {lon} fuori dalla griglia")
    crescenti = latitudes[::-1] if latitudes[0] > latitudes[-1] else latitudes
    sotto = int(np.clip(np.searchsorted(crescenti, lat) - 1, 0, crescenti.size - 2))
    frazione_lat = (lat - crescenti[sotto]) / (crescenti[sotto + 1] - crescenti[sotto])
    if latitudes[0] > latitudes[-1]:
        righe = (latitudes.size - 1 - sotto, latitudes.size - 2 - sotto)
    else:
        righe = (sotto, sotto + 1)
    sinistra = int(np.clip(np.searchsorted(longitudes, lon) - 1, 0, longitudes.size - 2))
    frazione_lon = (lon - longitudes[sinistra]) / (longitudes[sinistra + 1] - longitudes[sinistra])
    pesi = np.outer([1.0 - frazione_lat, frazione_lat], [1.0 - frazione_lon, frazione_lon])
    return righe, (sinistra, sinistra + 1), pesi


def interpola_al_punto(
    campo: np.ndarray, latitudes: np.ndarray, longitudes: np.ndarray, lat: float, lon: float
) -> np.ndarray:
    """Interpolazione bilineare sugli ultimi due assi (lat, lon)."""
    righe, colonne, pesi = pesi_bilineari(latitudes, longitudes, lat, lon)
    nodi = np.asarray(campo)[..., list(righe), :][..., list(colonne)]
    return np.einsum("...ij,ij->...", nodi, pesi)


def correggi_t2m_per_quota(
    t2m: np.ndarray,
    quota_griglia_m: float,
    quota_reale_m: float,
    gradiente_k_per_m: float = GRADIENTE_TERMICO_K_PER_M,
) -> np.ndarray:
    """Porta la temperatura dalla quota della griglia a quella reale."""
    return np.asarray(t2m) + gradiente_k_per_m * (quota_reale_m - quota_griglia_m)


def previsione_al_punto(
    campi: dict[str, np.ndarray],
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    quota_griglia_m: np.ndarray,
    lat: float,
    lon: float,
    quota_reale_m: float,
) -> dict[str, np.ndarray]:
    """Serie al punto per ogni campo (scadenza, lat, lon); `t2m` corretta, `t2m_griglia` grezza."""
    quota_interpolata = float(interpola_al_punto(quota_griglia_m, latitudes, longitudes, lat, lon))
    serie = {
        nome: interpola_al_punto(valori, latitudes, longitudes, lat, lon)
        for nome, valori in campi.items()
    }
    if "t2m" in serie:
        serie["t2m_griglia"] = serie["t2m"]
        serie["t2m"] = correggi_t2m_per_quota(serie["t2m"], quota_interpolata, quota_reale_m)
    serie["quota_griglia_m"] = np.array(quota_interpolata)
    return serie


__all__ = [
    "GRADIENTE_TERMICO_K_PER_M",
    "PDI_ARROTONDATO",
    "PDI_CENTRO",
    "centro_pdi",
    "correggi_t2m_per_quota",
    "interpola_al_punto",
    "nome_tile_copernicus",
    "pesi_bilineari",
    "previsione_al_punto",
    "quota_da_tile",
]
