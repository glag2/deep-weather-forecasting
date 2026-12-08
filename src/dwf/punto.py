"""Previsione a un punto: interpolazione dalla griglia e correzione della quota reale.

La griglia a 0,25 gradi ha una quota media per cella che in montagna puo' differire di
centinaia di metri da quella del punto (Vigo di Cadore: cella 1463 m, paese 951 m). La
temperatura si riporta alla quota reale con un gradiente termico; le altre variabili si
interpolano senza correzione. La quota reale si legge da un tile DEM GeoTIFF 1x1 grado.

Uso:
    quota = quota_da_tile(percorso_tile, 46.5004, 12.4726)
    serie = previsione_al_punto(campi, latitudini, longitudini, quota_griglia,
                                46.5004, 12.4726, quota)
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

# Centro del paese (it.wikipedia.org/wiki/Vigo_di_Cadore, 46°30'01.6"N 12°28'21.44"E, 951 m).
# Il punto di focus dell'addestramento (12,5308 E) e' circa 4 km piu' a est, su un rilievo.
VIGO_DI_CADORE = (46.5004, 12.4726)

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
    "VIGO_DI_CADORE",
    "correggi_t2m_per_quota",
    "interpola_al_punto",
    "nome_tile_copernicus",
    "pesi_bilineari",
    "previsione_al_punto",
    "quota_da_tile",
]
