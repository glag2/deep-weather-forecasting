"""Costruisce la bozza OpenDocument della presentazione, che `esporta.ps1 -Pptx` salva in PowerPoint.

Scrive a mano l'ODF (zip con `mimetype` non compresso, `content.xml`, `styles.xml`, `meta.xml`,
manifest e immagini in `Pictures/`), senza dipendenze. A ogni diapositiva con titolo aggiunge la
cornice comune (sezione, titolo, piede, barra di avanzamento) con nomi "!!..." perche' Morph la
tenga ferma o la sposti fra una diapositiva e l'altra, e scrive accanto `transizioni.json`
(effetto e durata per diapositiva) per `esporta.ps1`. Il velo chiaro dietro al titolo di
copertina e' un PNG con trasparenza: sfuma senza le bande che avrebbe dentro una GIF.
L'ODP e' un passaggio intermedio in `docs/presentazione/anteprime/` (fuori da git); il file da
usare e' `docs/presentazione/deep_weather_forecasting.pptx`.

Uso:
    python scripts/presentazione/costruisci_presentazione.py
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts/presentazione/esporta.ps1 -Pptx -Diapositive
"""

# Testi ed etichette delle figure restano interi su una riga.
# ruff: noqa: E501
from __future__ import annotations

import json
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

import numpy as np
from contenuti import ALTEZZA_CM, DIAPOSITIVE, LARGHEZZA_CM, MARGINE, PIEDE, Diapositiva, Elemento
from grafica import (
    ACCENTO,
    ACCENTO_SCURO,
    BORDO,
    CARTELLA_MEDIA,
    LAGO,
    PANNELLO,
    PINO,
    PROJECT_ROOT,
    SFONDO,
    TESTO,
    TESTO_TENUE,
)
from PIL import Image

CARTELLA = PROJECT_ROOT / "docs" / "presentazione" / "anteprime"
USCITA = CARTELLA / "deep_weather_forecasting.odp"
TRANSIZIONI = CARTELLA / "transizioni.json"
VELO = "00_velo.png"
TIPI_IMMAGINE = {".gif": "image/gif", ".png": "image/png"}
Y_PIEDE, Y_AVANZAMENTO, ALTEZZA_AVANZAMENTO = 14.95, 15.63, 0.12

SPAZI = {
    "office": "urn:oasis:names:tc:opendocument:xmlns:office:1.0",
    "style": "urn:oasis:names:tc:opendocument:xmlns:style:1.0",
    "text": "urn:oasis:names:tc:opendocument:xmlns:text:1.0",
    "draw": "urn:oasis:names:tc:opendocument:xmlns:drawing:1.0",
    "fo": "urn:oasis:names:tc:opendocument:xmlns:xsl-fo-compatible:1.0",
    "xlink": "http://www.w3.org/1999/xlink",
    "dc": "http://purl.org/dc/elements/1.1/",
    "meta": "urn:oasis:names:tc:opendocument:xmlns:meta:1.0",
    "svg": "urn:oasis:names:tc:opendocument:xmlns:svg-compatible:1.0",
    "presentation": "urn:oasis:names:tc:opendocument:xmlns:presentation:1.0",
}
DICHIARAZIONI = " ".join(f'xmlns:{nome}="{uri}"' for nome, uri in SPAZI.items())
CARATTERI = (
    "<office:font-face-decls>"
    + "".join(
        f'<style:font-face style:name="{nome}" svg:font-family="&apos;{nome}&apos;" style:font-family-generic="swiss"/>'
        for nome in (
            "Segoe UI",
            "Segoe UI Semibold",
            "Segoe UI Light",
            "Bahnschrift",
            "Bahnschrift SemiBold",
        )
    )
    + "</office:font-face-decls>"
)
# Stili di paragrafo: (pt, colore, carattere, allineamento, interlinea %, spaziatura lettere cm, spazio sotto cm).
STILI_TESTO = {
    "sezione": (11, ACCENTO_SCURO, "Bahnschrift SemiBold", "start", 100, 0.06, 0.0),
    "titolo": (23, TESTO, "Segoe UI Semibold", "start", 98, 0.0, 0.0),
    "copertina": (44, TESTO, "Segoe UI Semibold", "start", 92, 0.0, 0.0),
    "copertina_accento": (44, ACCENTO, "Segoe UI Semibold", "start", 92, 0.0, 0.0),
    "sottotitolo": (19, TESTO, "Segoe UI Light", "start", 112, 0.0, 0.0),
    "autore": (13, TESTO_TENUE, "Bahnschrift", "start", 100, 0.03, 0.0),
    "corpo": (15, TESTO, "Segoe UI", "start", 118, 0.0, 0.12),
    "corpo_piccolo": (11.5, TESTO, "Segoe UI", "start", 115, 0.0, 0.1),
    "nota": (11, TESTO_TENUE, "Segoe UI", "start", 110, 0.0, 0.0),
    "didascalia": (11, TESTO_TENUE, "Segoe UI", "start", 108, 0.0, 0.0),
    "etichetta_accento": (11, ACCENTO_SCURO, "Bahnschrift SemiBold", "start", 100, 0.05, 0.0),
    "etichetta_lago": (11, LAGO, "Bahnschrift SemiBold", "start", 100, 0.05, 0.0),
    "etichetta_pino": (11, PINO, "Bahnschrift SemiBold", "start", 100, 0.05, 0.0),
    "numero": (34, ACCENTO, "Bahnschrift SemiBold", "start", 100, 0.0, 0.05),
    "numero_lago": (34, LAGO, "Bahnschrift SemiBold", "start", 100, 0.0, 0.05),
    "numero_tenue": (34, TESTO_TENUE, "Bahnschrift SemiBold", "start", 100, 0.0, 0.05),
    "numero_scheda": (22, ACCENTO, "Bahnschrift SemiBold", "start", 100, 0.0, 0.1),
    "scheda_titolo": (13, TESTO, "Segoe UI Semibold", "start", 100, 0.0, 0.1),
    "scheda_testo": (11, TESTO_TENUE, "Segoe UI", "start", 108, 0.0, 0.0),
    "piede": (11, TESTO_TENUE, "Bahnschrift", "start", 100, 0.03, 0.0),
    "piede_destra": (11, TESTO_TENUE, "Bahnschrift", "end", 100, 0.03, 0.0),
    "note": (11, "#000000", "Segoe UI", "start", 115, 0.0, 0.12),
}


def stili_paragrafo() -> str:
    parti = []
    for nome, (
        dimensione,
        colore,
        carattere,
        allineamento,
        interlinea,
        lettere,
        sotto,
    ) in STILI_TESTO.items():
        spaziatura = f' fo:letter-spacing="{lettere}cm"' if lettere else ""
        parti.append(
            f'<style:style style:name="P_{nome}" style:family="paragraph">'
            f'<style:paragraph-properties fo:text-align="{allineamento}" fo:line-height="{interlinea}%" '
            f'fo:margin-top="0cm" fo:margin-bottom="{sotto}cm"/>'
            f'<style:text-properties fo:font-size="{dimensione}pt" fo:color="{colore}" '
            f'style:font-name="{carattere}"{spaziatura} fo:language="en" fo:country="GB"/>'
            f"</style:style>"
        )
    parti.append(
        '<style:style style:name="T_accento" style:family="text">'
        f'<style:text-properties fo:color="{ACCENTO_SCURO}"/></style:style>'
        '<style:style style:name="T_grassetto" style:family="text">'
        '<style:text-properties style:font-name="Segoe UI Semibold"/></style:style>'
    )
    return "".join(parti)


def stile_riempimento(nome: str, colore: str) -> str:
    return (
        f'<style:style style:name="{nome}" style:family="graphic">'
        f'<style:graphic-properties draw:stroke="none" draw:fill="solid" draw:fill-color="{colore}"/></style:style>'
    )


def stile_scheda(nome: str, bordo: str, spessore: str) -> str:
    return (
        f'<style:style style:name="{nome}" style:family="graphic">'
        f'<style:graphic-properties draw:stroke="solid" svg:stroke-color="{bordo}" svg:stroke-width="{spessore}" '
        f'draw:fill="solid" draw:fill-color="{PANNELLO}" draw:textarea-vertical-align="top" '
        'draw:textarea-horizontal-align="justify" fo:padding-top="0.28cm" fo:padding-bottom="0.15cm" '
        'fo:padding-left="0.42cm" fo:padding-right="0.35cm" draw:auto-grow-height="false"/></style:style>'
    )


STILI_GRAFICI = (
    '<style:style style:name="dp1" style:family="drawing-page">'
    f'<style:drawing-page-properties draw:fill="solid" draw:fill-color="{SFONDO}" '
    'presentation:background-visible="true" presentation:background-objects-visible="true" '
    'presentation:display-footer="false" presentation:display-page-number="false" '
    'presentation:display-date-time="false"/></style:style>'
    '<style:style style:name="gr_immagine" style:family="graphic">'
    '<style:graphic-properties draw:stroke="none" draw:fill="none" style:protect="none"/></style:style>'
    '<style:style style:name="gr_testo" style:family="graphic">'
    '<style:graphic-properties draw:stroke="none" draw:fill="none" draw:auto-grow-height="false" '
    'draw:textarea-vertical-align="top" fo:padding-top="0cm" fo:padding-bottom="0cm" '
    'fo:padding-left="0cm" fo:padding-right="0cm" fo:wrap-option="wrap"/></style:style>'
    + stile_scheda("gr_scheda", BORDO, "0.025cm")
    + stile_scheda("gr_scheda_accento", ACCENTO, "0.045cm")
    + stile_riempimento("gr_traccia", BORDO)
    + stile_riempimento("gr_avanzamento", ACCENTO)
    + '<style:style style:name="gr_linea" style:family="graphic">'
    f'<style:graphic-properties draw:stroke="solid" svg:stroke-color="{ACCENTO}" svg:stroke-width="0.06cm" '
    'draw:fill="none"/></style:style>'
    '<style:style style:name="pr_note" style:family="presentation">'
    '<style:graphic-properties draw:fill="none" draw:stroke="none"/></style:style>'
)


def paragrafi(testo: str, stili: str) -> str:
    """Righe separate da \\n, ciascuna con lo stile di posto (l'ultimo vale per le restanti);
    **...** in semigrassetto, __...__ nel colore d'accento."""
    elenco = stili.split("|")
    risultato = []
    for numero, riga in enumerate(testo.split("\n")):
        pezzi, contenuto = riga.split("**"), []
        for indice, pezzo in enumerate(pezzi):
            for posizione, frammento in enumerate(pezzo.split("__")):
                frammento = escape(frammento)
                if posizione % 2:
                    frammento = f'<text:span text:style-name="T_accento">{frammento}</text:span>'
                contenuto.append(
                    f'<text:span text:style-name="T_grassetto">{frammento}</text:span>'
                    if indice % 2
                    else frammento
                )
        stile = elenco[min(numero, len(elenco) - 1)]
        risultato.append(f'<text:p text:style-name="P_{stile}">{"".join(contenuto)}</text:p>')
    return "".join(risultato)


def geometria(riquadro: tuple[float, float, float, float]) -> str:
    x, y, larghezza, altezza = riquadro
    return f'svg:x="{x:.3f}cm" svg:y="{y:.3f}cm" svg:width="{larghezza:.3f}cm" svg:height="{altezza:.3f}cm"'


def attributo_nome(nome: str) -> str:
    return f" draw:name={quoteattr(nome)}" if nome else ""


def xml_elemento(elemento: Elemento, immagini: dict[str, str]) -> str:
    nome = attributo_nome(elemento.nome)
    if elemento.tipo in ("immagine", "velo"):
        file = VELO if elemento.tipo == "velo" else elemento.contenuto
        percorso = CARTELLA_MEDIA / file
        if not percorso.exists():
            raise SystemExit(f"immagine mancante: {percorso}")
        interno = immagini.setdefault(file, f"Pictures/{file}")
        # Testo alternativo nella descrizione (svg:desc), quella che leggono PowerPoint e i lettori di schermo.
        return (
            f'<draw:frame draw:style-name="gr_immagine" draw:layer="layout"{nome} {geometria(elemento.riquadro)}>'
            f'<draw:image xlink:href="{interno}" xlink:type="simple" xlink:show="embed" xlink:actuate="onLoad">'
            f"<text:p/></draw:image><svg:desc>{escape(elemento.alternativo)}</svg:desc></draw:frame>"
        )
    if elemento.tipo == "testo":
        return (
            f'<draw:frame draw:style-name="gr_testo" draw:layer="layout"{nome} {geometria(elemento.riquadro)}>'
            f"<draw:text-box>{paragrafi(elemento.contenuto, elemento.stile)}</draw:text-box></draw:frame>"
        )
    if elemento.tipo in ("scheda", "scheda_accento"):
        stile = "gr_scheda" if elemento.tipo == "scheda" else "gr_scheda_accento"
        return (
            f'<draw:rect draw:style-name="{stile}" draw:layer="layout"{nome} draw:corner-radius="0.2cm" '
            f"{geometria(elemento.riquadro)}>{paragrafi(elemento.contenuto, elemento.stile)}</draw:rect>"
        )
    if elemento.tipo in ("traccia", "avanzamento"):
        return (
            f'<draw:rect draw:style-name="gr_{elemento.tipo}" draw:layer="layout"{nome} '
            f"{geometria(elemento.riquadro)}><text:p/></draw:rect>"
        )
    if elemento.tipo == "linea":
        x, y, larghezza, _ = elemento.riquadro
        return (
            f'<draw:line draw:style-name="gr_linea" draw:layer="layout"{nome} svg:x1="{x}cm" svg:y1="{y}cm" '
            f'svg:x2="{x + larghezza}cm" svg:y2="{y}cm"><text:p/></draw:line>'
        )
    raise SystemExit(f"tipo di elemento sconosciuto: {elemento.tipo}")


def cornice(diapositiva: Diapositiva, numero: int, totale: int) -> list[Elemento]:
    """Sezione, titolo, piede e avanzamento: stessi nomi su ogni diapositiva, cosi' Morph li lega."""
    if not diapositiva.titolo:
        return []
    avanzamento = LARGHEZZA_CM * (numero - 1) / (totale - 1)
    elementi = [
        Elemento(
            "testo", diapositiva.riquadro_sezione, diapositiva.sezione, "sezione", nome="!!sezione"
        ),
        Elemento(
            "testo", diapositiva.riquadro_titolo, diapositiva.titolo, "titolo", nome="!!titolo"
        ),
        Elemento(
            "testo",
            (LARGHEZZA_CM - MARGINE - 4.0, Y_PIEDE, 4.0, 0.5),
            f"{numero:02d} / {totale:02d}",
            "piede_destra",
            nome="!!numero",
        ),
        Elemento(
            "traccia", (0.0, Y_AVANZAMENTO, LARGHEZZA_CM, ALTEZZA_AVANZAMENTO), nome="!!traccia"
        ),
        Elemento(
            "avanzamento",
            (0.0, Y_AVANZAMENTO, avanzamento, ALTEZZA_AVANZAMENTO),
            nome="!!avanzamento",
        ),
    ]
    if diapositiva.piede_sinistro:
        elementi.append(
            Elemento("testo", (MARGINE, Y_PIEDE, 14.0, 0.5), PIEDE, "piede", nome="!!piede")
        )
    return elementi


def xml_note(numero: int, note: str) -> str:
    return (
        '<presentation:notes draw:style-name="dp1">'
        f'<draw:page-thumbnail draw:layer="layout" svg:width="18cm" svg:height="10.125cm" svg:x="1.5cm" '
        f'svg:y="1.5cm" draw:page-number="{numero}" presentation:class="page"/>'
        '<draw:frame presentation:style-name="pr_note" draw:layer="layout" svg:width="18cm" svg:height="15cm" '
        'svg:x="1.5cm" svg:y="12.5cm" presentation:class="notes" presentation:placeholder="false">'
        f"<draw:text-box>{paragrafi(note, 'note')}</draw:text-box></draw:frame>"
        "</presentation:notes>"
    )


def contenuto(diapositive: list[Diapositiva], immagini: dict[str, str]) -> str:
    pagine = []
    totale = len(diapositive)
    for numero, diapositiva in enumerate(diapositive, start=1):
        elementi = "".join(
            xml_elemento(elemento, immagini)
            for elemento in [*diapositiva.elementi, *cornice(diapositiva, numero, totale)]
        )
        pagine.append(
            f'<draw:page draw:name="{escape(diapositiva.nome)}" draw:style-name="dp1" '
            f'draw:master-page-name="Default">{elementi}{xml_note(numero, diapositiva.note_brevi)}</draw:page>'
        )
    return (
        f'<?xml version="1.0" encoding="UTF-8"?><office:document-content {DICHIARAZIONI} office:version="1.3">'
        f"{CARATTERI}<office:automatic-styles>{STILI_GRAFICI}{stili_paragrafo()}</office:automatic-styles>"
        f"<office:body><office:presentation>{''.join(pagine)}</office:presentation></office:body>"
        "</office:document-content>"
    )


def stili() -> str:
    return (
        f'<?xml version="1.0" encoding="UTF-8"?><office:document-styles {DICHIARAZIONI} office:version="1.3">'
        f'{CARATTERI}<office:styles><style:default-style style:family="graphic">'
        '<style:text-properties style:font-name="Segoe UI" fo:font-size="18pt" fo:language="en" fo:country="GB"/>'
        "</style:default-style></office:styles><office:automatic-styles>"
        f'<style:page-layout style:name="PM1"><style:page-layout-properties fo:margin-top="0cm" '
        f'fo:margin-bottom="0cm" fo:margin-left="0cm" fo:margin-right="0cm" fo:page-width="{LARGHEZZA_CM}cm" '
        f'fo:page-height="{ALTEZZA_CM}cm" style:print-orientation="landscape"/></style:page-layout>'
        '<style:page-layout style:name="PM2"><style:page-layout-properties fo:margin-top="0cm" '
        'fo:margin-bottom="0cm" fo:margin-left="0cm" fo:margin-right="0cm" fo:page-width="21cm" '
        'fo:page-height="29.7cm" style:print-orientation="portrait"/></style:page-layout>'
        '<style:style style:name="Mdp1" style:family="drawing-page"><style:drawing-page-properties '
        f'draw:fill="solid" draw:fill-color="{SFONDO}" draw:background-size="full"/></style:style>'
        "</office:automatic-styles><office:master-styles>"
        '<style:master-page style:name="Default" style:page-layout-name="PM1" draw:style-name="Mdp1">'
        '<presentation:notes style:page-layout-name="PM2">'
        '<draw:page-thumbnail presentation:class="page" svg:x="1.5cm" svg:y="1.5cm" svg:width="18cm" '
        'svg:height="10.125cm"/><draw:frame presentation:class="notes" svg:x="1.5cm" svg:y="12.5cm" '
        'svg:width="18cm" svg:height="15cm"><draw:text-box/></draw:frame></presentation:notes>'
        "</style:master-page></office:master-styles></office:document-styles>"
    )


def meta() -> str:
    adesso = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S")
    return (
        f'<?xml version="1.0" encoding="UTF-8"?><office:document-meta {DICHIARAZIONI} office:version="1.3">'
        "<office:meta><meta:generator>deep-weather-forecasting scripts/presentazione</meta:generator>"
        "<dc:title>Deep Weather Forecasting - WindowGist</dc:title>"
        "<meta:initial-creator>Gabriele Laguna</meta:initial-creator><dc:creator>Gabriele Laguna</dc:creator>"
        f"<meta:creation-date>{adesso}</meta:creation-date><dc:date>{adesso}</dc:date>"
        "<dc:language>en-GB</dc:language></office:meta></office:document-meta>"
    )


def manifesto(immagini: dict[str, str]) -> str:
    voci = [
        '<manifest:file-entry manifest:full-path="/" manifest:version="1.3" '
        'manifest:media-type="application/vnd.oasis.opendocument.presentation"/>',
        *(
            f'<manifest:file-entry manifest:full-path="{nome}" manifest:media-type="text/xml"/>'
            for nome in ("content.xml", "styles.xml", "meta.xml")
        ),
        *(
            f'<manifest:file-entry manifest:full-path="{interno}" '
            f'manifest:media-type="{TIPI_IMMAGINE[Path(interno).suffix]}"/>'
            for interno in immagini.values()
        ),
    ]
    return (
        '<?xml version="1.0" encoding="UTF-8"?><manifest:manifest '
        'xmlns:manifest="urn:oasis:names:tc:opendocument:xmlns:manifest:1.0" manifest:version="1.3">'
        f"{''.join(voci)}</manifest:manifest>"
    )


def scrivi_velo() -> None:
    """Velo del colore di fondo: pieno al 92% fino al 45% della larghezza, poi sfuma a zero."""
    larghezza, altezza = 1200, 600
    posizione = np.linspace(0.0, 1.0, larghezza)
    sfumatura = np.clip((posizione - 0.45) / 0.55, 0.0, 1.0)
    alfa = 0.92 * (1.0 - sfumatura**2 * (3.0 - 2.0 * sfumatura))
    rgb = np.array([int(SFONDO[indice : indice + 2], 16) for indice in (1, 3, 5)], dtype=np.uint8)
    pixel = np.empty((altezza, larghezza, 4), dtype=np.uint8)
    pixel[..., :3] = rgb
    pixel[..., 3] = np.round(255 * alfa).astype(np.uint8)[None, :]
    Image.fromarray(pixel, "RGBA").save(CARTELLA_MEDIA / VELO)


def main() -> None:
    scrivi_velo()
    immagini: dict[str, str] = {}
    corpo = contenuto(DIAPOSITIVE, immagini)
    CARTELLA.mkdir(parents=True, exist_ok=True)
    temporaneo = USCITA.with_suffix(".tmp")
    with zipfile.ZipFile(temporaneo, "w") as archivio:
        # `mimetype` per primo e non compresso: e' cosi' che i lettori riconoscono il formato.
        archivio.writestr(
            zipfile.ZipInfo("mimetype"),
            "application/vnd.oasis.opendocument.presentation",
            compress_type=zipfile.ZIP_STORED,
        )
        for nome, testo in (
            ("content.xml", corpo),
            ("styles.xml", stili()),
            ("meta.xml", meta()),
            ("META-INF/manifest.xml", manifesto(immagini)),
        ):
            archivio.writestr(nome, testo.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)
        for originale, interno in immagini.items():
            # Le GIF sono gia' compresse: si archiviano senza ricomprimerle.
            archivio.write(CARTELLA_MEDIA / originale, interno, compress_type=zipfile.ZIP_STORED)
    temporaneo.replace(USCITA)
    TRANSIZIONI.write_text(
        json.dumps(
            [
                {
                    "diapositiva": numero,
                    "effetto": diapositiva.transizione,
                    "durata": diapositiva.durata,
                }
                for numero, diapositiva in enumerate(DIAPOSITIVE, start=1)
            ],
            indent=1,
        ),
        encoding="utf-8",
    )
    print(
        f"{USCITA}: {len(DIAPOSITIVE)} diapositive, {len(immagini)} immagini, "
        f"{USCITA.stat().st_size / 1e6:.1f} MB"
    )


if __name__ == "__main__":
    main()
