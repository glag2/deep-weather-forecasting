# Genera heatmap ERA5 aggregate e salva PNG con nome automatico.
# Uso: python scripts/generate_era5_heatmap.py --variable tcc --start 2022-01-01 --end 2025-12-31
# Coordinate predefinite: 60N-30N, 17W-25E. Usa --describe e --list-colormaps.
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import xarray as xr

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STORE = PROJECT_ROOT / "datasets" / "era5_slots_2022_2026.zarr"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "image"

VARIABLE_INFO = {
    "t2m": ("Temperatura dell aria a 2 m", "K", "C"),
    "d2m": ("Temperatura di rugiada a 2 m", "K", "C"),
    "msl": ("Pressione media al livello del mare", "Pa", "hPa"),
    "tcc": ("Copertura nuvolosa totale", "frazione 0-1", "frazione 0-1"),
    "tp": ("Precipitazione totale accumulata nella finestra ERA5", "m", "mm"),
    "sf": ("Nevicata accumulata nella finestra ERA5", "m", "mm"),
    "sd": ("Profondita della neve", "m", "m"),
    "u10": ("Componente zonale del vento a 10 m", "m/s", "m/s"),
    "v10": ("Componente meridionale del vento a 10 m", "m/s", "m/s"),
    "t500": ("Temperatura al livello 500 hPa", "K", "C"),
    "t850": ("Temperatura al livello 850 hPa", "K", "C"),
    "q700": ("Umidita specifica al livello 700 hPa", "kg/kg", "g/kg"),
    "z500": ("Geopotenziale al livello 500 hPa", "m2/s2", "m"),
}

RECOMMENDED_COLORMAPS = (
    "cloud_blue_orange",
    "YlGnBu",
    "viridis",
    "cividis",
    "magma",
    "inferno",
    "plasma",
    "turbo",
    "RdYlBu_r",
    "coolwarm",
)
TEMPERATURE_VARIABLES = {"t2m", "d2m", "t500", "t850"}
CLOUD_BLUE_ORANGE = LinearSegmentedColormap.from_list(
    "cloud_blue_orange", ["#2166ac", "#f7f7f7", "#fdae61", "#b35806"]
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variable", help="Variabile ERA5; vedere --describe.")
    parser.add_argument("--start", help="Data iniziale YYYY-MM-DD.")
    parser.add_argument("--end", help="Data finale YYYY-MM-DD.")
    parser.add_argument("--hour", type=int, default=12, help="Ora UTC 0-23; default 12.")
    parser.add_argument("--north", type=float, default=60.0, help="Latitudine nord.")
    parser.add_argument("--south", type=float, default=30.0, help="Latitudine sud.")
    parser.add_argument("--west", type=float, default=-17.0, help="Longitudine ovest.")
    parser.add_argument("--east", type=float, default=25.0, help="Longitudine est.")
    parser.add_argument("--colormap", help="Codice matplotlib; default per variabile.")
    parser.add_argument("--vmin", type=float, help="Minimo esplicito della scala.")
    parser.add_argument("--vmax", type=float, help="Massimo esplicito della scala.")
    parser.add_argument("--percentiles", type=float, nargs=2, default=(2.0, 98.0))
    parser.add_argument("--statistic", choices=("mean", "min", "max"), default="mean")
    parser.add_argument("--store", type=Path, default=DEFAULT_STORE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--list-colormaps", action="store_true")
    return parser.parse_args()


def print_catalog() -> None:
    for name, (description, source_unit, display_unit) in VARIABLE_INFO.items():
        print(f"{name:5}  {description}; {source_unit} to {display_unit}")


def display_values(variable: str, values: xr.DataArray) -> tuple[xr.DataArray, str, str]:
    description, _, unit = VARIABLE_INFO.get(variable, (variable, "unita nativa", "unita nativa"))
    if variable in TEMPERATURE_VARIABLES:
        return values - 273.15, description, unit
    if variable == "msl":
        return values / 100.0, description, unit
    if variable in {"tp", "sf", "q700"}:
        return values * 1000.0, description, unit
    if variable == "z500":
        return values / 9.80665, description, unit
    return values, description, unit


def coordinate_tag(value: float, positive: str, negative: str) -> str:
    return f"{abs(value):g}{positive if value >= 0 else negative}"


def main() -> None:
    args = parse_args()
    if args.describe:
        print_catalog()
        return
    if args.list_colormaps:
        print("Mappe colore consigliate: " + ", ".join(RECOMMENDED_COLORMAPS))
        return
    if not args.variable or not args.start or not args.end:
        raise SystemExit("--variable, --start e --end sono obbligatori.")
    if args.hour not in range(24):
        raise SystemExit("--hour deve essere compreso fra 0 e 23.")
    if args.north <= args.south or args.east <= args.west:
        raise SystemExit(
            "Il bounding box richiede north maggiore di south ed east maggiore di west."
        )
    if (args.vmin is None) != (args.vmax is None):
        raise SystemExit("Specificare insieme --vmin e --vmax, oppure nessuno dei due.")
    low_percentile, high_percentile = args.percentiles
    if not 0 <= low_percentile < high_percentile <= 100:
        raise SystemExit("Percentili non validi.")

    dataset = xr.open_zarr(args.store, consolidated=True).sel(
        latitude=slice(args.north, args.south),
        longitude=slice(args.west, args.east),
    )
    if args.variable not in dataset.data_vars:
        available = ", ".join(sorted(dataset.data_vars))
        raise SystemExit(f"Variabile {args.variable!r} assente; disponibili: {available}")
    times = dataset.valid_time
    start = np.datetime64(args.start)
    end_exclusive = np.datetime64(args.end) + np.timedelta64(1, "D")
    selected = ((times.dt.hour == args.hour) & (times >= start) & (times < end_exclusive)).compute()
    sample_count = int(selected.sum())
    if sample_count == 0:
        raise SystemExit("Nessuno slot soddisfa ora e intervallo richiesti.")

    field = dataset[args.variable].where(selected, drop=True)
    aggregate = getattr(field, args.statistic)("slot").compute()
    display, description, unit = display_values(args.variable, aggregate)
    values = np.asarray(display.values)
    if args.vmin is None:
        vmin, vmax = np.percentile(values, (low_percentile, high_percentile))
    else:
        vmin, vmax = args.vmin, args.vmax
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin >= vmax:
        raise SystemExit("Scala colori non valida.")

    colormap_label = args.colormap or ("inferno_r" if args.variable == "tcc" else "turbo")
    colormap = CLOUD_BLUE_ORANGE if colormap_label == "cloud_blue_orange" else colormap_label
    longitude = dataset.longitude.values
    latitude = dataset.latitude.values
    extent = [
        float(longitude.min()),
        float(longitude.max()),
        float(latitude.min()),
        float(latitude.max()),
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(18, 14), constrained_layout=True)
    image = axis.imshow(
        values,
        extent=extent,
        origin="upper",
        cmap=colormap,
        vmin=vmin,
        vmax=vmax,
        aspect="equal",
        interpolation="nearest",
    )
    statistic_label = {"mean": "media", "min": "minimo", "max": "massimo"}[args.statistic]
    area_label = (
        f"{coordinate_tag(args.north, chr(78), chr(83))}"
            f"-{coordinate_tag(args.south, chr(78), chr(83))}, "
        f"{coordinate_tag(args.west, chr(69), chr(87))}"
            f"-{coordinate_tag(args.east, chr(69), chr(87))}"
    )
    axis.set_title(
        f"{description.capitalize()} {statistic_label}: ore {(args.hour + 2) % 24:02d}:00 CEST "
            f"({(args.hour + 1) % 24:02d}:00 CET in inverno)"
        + chr(10)
        + f"Periodo: {args.start} - {args.end} | Area: {area_label} | {sample_count} campioni ERA5",
        loc="left",
        fontsize=18,
        fontweight="bold",
    )
    axis.set(xlabel="Longitudine", ylabel="Latitudine")
    figure.text(
        0.5,
        0.015,
        f"Ogni cella mostra il {statistic_label} nel periodo selezionato; dati ERA5 alle "
            f"{args.hour:02d}:00 UTC; colorbar in {unit}.",
        ha="center",
        va="bottom",
        fontsize=10,
    )
    axis.grid(color="white", alpha=0.22, linewidth=0.55)
    figure.colorbar(
        image, ax=axis, fraction=0.035, pad=0.02, extend="both", label=f"{description} ({unit})"
    )

    start_tag = args.start.replace("-", "")
    end_tag = args.end.replace("-", "")
    filename = (
        f"heatmap_{args.variable}_{args.statistic}_{start_tag}_{end_tag}_{args.hour:02d}z_"
        f"lat{coordinate_tag(args.north, chr(78), chr(83))}"
            f"_{coordinate_tag(args.south, chr(78), chr(83))}_"
        f"lon{coordinate_tag(args.west, chr(69), chr(87))}"
            f"_{coordinate_tag(args.east, chr(69), chr(87))}.png"
    )
    destination = args.output_dir / filename
    figure.savefig(destination, dpi=args.dpi, facecolor="white")
    plt.close(figure)
    print(f"Heatmap salvata: {destination}")
    print(f"Campioni: {sample_count}; scala {colormap_label}: {vmin:.4g}-{vmax:.4g} {unit}")


if __name__ == "__main__":
    main()
