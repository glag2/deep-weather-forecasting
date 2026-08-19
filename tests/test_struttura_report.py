"""Test della struttura del report: capitoli, indice e pagine su ingresso e uscita.

Il rischio qui non e' l'eccezione: e' un indice che rimanda a pagine sbagliate, una
numerazione che si sfalsa quando qualcuno aggiunge una sezione, o una tabella dei canali
scritta a mano che si scolla dalla configurazione. I test guardano quindi le decisioni che
precedono il disegno, e sul PDF verificano che il numero di pagine sia esattamente quello
dichiarato dall'indice.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from dwf.config import Config
from dwf.data.features import InputLayout
from dwf.documentation import (
    SEZIONI_TECNICHE,
    DocSection,
    measured_section,
    precipitation_section,
)
from dwf.models.heads import OutputLayout
from dwf.predict import Forecast
from dwf.report import (
    DOC_LINE_WIDTH,
    ModelContext,
    architecture_blocks,
    document_plan,
    index_entries,
    index_lines,
    index_page_count,
    input_composition,
    output_composition,
    text_chapters,
    wrap_section,
    write_report,
)
from dwf.train import build_network

RADICE = Path(__file__).resolve().parents[1]
CONFIG_ESTESO = RADICE / "configs" / "esteso.yaml"

N_LEAD = 9

# Capitolo grafico minimo usato dai test sul piano: una pagina sola, come nel documento.
CAPITOLI_GRAFICI = (("Sintesi della previsione", ("Riepilogo della previsione",)),)

# Su un dominio ridotto la cella di Vigo di Cadore non esiste: il focus va spostato.
FOCUS_DI_PROVA = {"focus_row": 2, "focus_column": 3, "focus_place": "cella di prova"}


@pytest.fixture(scope="module")
def config_esteso() -> Config:
    return Config.load(CONFIG_ESTESO, project_root=RADICE)


@pytest.fixture(scope="module")
def input_layout(config_esteso: Config) -> InputLayout:
    return InputLayout.from_config(config_esteso)


@pytest.fixture(scope="module")
def output_layout(config_esteso: Config) -> OutputLayout:
    return OutputLayout.from_targets(
        config_esteso.targets, config_esteso.windows.output_slots
    )


@pytest.fixture
def sezioni() -> tuple[DocSection, ...]:
    return (*SEZIONI_TECNICHE, measured_section(None), precipitation_section(None))


@pytest.fixture
def previsione() -> Forecast:
    """Previsione sintetica piccola: qui conta la struttura, non la meteorologia."""
    generatore = np.random.default_rng(3)
    n_lat, n_lon = 12, 16
    forma = (N_LEAD, n_lat, n_lon)
    probabilita = generatore.uniform(size=forma).astype(np.float32)
    inizio = datetime(2026, 1, 15, 18, tzinfo=UTC)
    return Forecast(
        init_time=inizio,
        valid_times=tuple(inizio + timedelta(hours=6 * (passo + 1)) for passo in range(N_LEAD)),
        latitudes=np.linspace(75.0, 10.0, n_lat).astype(np.float32),
        longitudes=np.linspace(-40.0, 60.0, n_lon).astype(np.float32),
        t2m_mean=generatore.normal(loc=5.0, size=forma).astype(np.float32),
        t2m_std=np.full(forma, 1.5, dtype=np.float32),
        precip_probability=probabilita,
        precip_amount=(probabilita * 4.0).astype(np.float32),
        snow_probability=(probabilita * 0.5).astype(np.float32),
    )


def numero_pagine(percorso: Path) -> int:
    """Pagine di un PDF contate sugli oggetti pagina, senza dipendenze aggiuntive."""
    contenuto = percorso.read_bytes()
    return contenuto.count(b"/Type /Page\n") + contenuto.count(b"/Type /Page ")


# --------------------------------------------------------------------------- #
# Numerazione
# --------------------------------------------------------------------------- #


def test_i_capitoli_sono_numerati_progressivamente(sezioni: tuple[DocSection, ...]) -> None:
    piano = document_plan(CAPITOLI_GRAFICI, text_chapters(sezioni))
    assert [capitolo.number for capitolo in piano] == list(range(1, len(piano) + 1))


def test_i_sottocapitoli_seguono_il_numero_del_capitolo(
    sezioni: tuple[DocSection, ...],
) -> None:
    """La numerazione deriva dall'ordine: nessun numero e' scritto a mano nei testi."""
    piano = document_plan(CAPITOLI_GRAFICI, text_chapters(sezioni))
    for capitolo in piano:
        attesi = [f"{capitolo.number}.{indice}" for indice in range(1, len(capitolo.sections) + 1)]
        assert [sezione.number for sezione in capitolo.sections] == attesi


def test_i_titoli_delle_sezioni_non_contengono_numeri(
    sezioni: tuple[DocSection, ...],
) -> None:
    """Se i testi numerassero da soli, aggiungerne uno in mezzo sfalserebbe tutti."""
    for sezione in sezioni:
        assert not sezione.title.strip()[0].isdigit()


def test_una_sezione_sconosciuta_segue_il_capitolo_precedente(
    sezioni: tuple[DocSection, ...],
) -> None:
    """Aggiungere domani una sezione non deve rompere nulla ne' spedirla in fondo."""
    aggiunta = DocSection("Una sezione mai vista prima", ("Corpo qualunque.",))
    ampliate = (*sezioni, aggiunta)
    capitoli = text_chapters(ampliate)
    ultimo, contenuto = capitoli[-1]
    assert aggiunta in contenuto
    assert ultimo == text_chapters(sezioni)[-1][0]

    piano = document_plan(CAPITOLI_GRAFICI, capitoli)
    numeri = {
        sezione.title: sezione.number for capitolo in piano for sezione in capitolo.sections
    }
    assert numeri[aggiunta.title].count(".") == 1


def test_una_sezione_sconosciuta_isolata_finisce_nel_capitolo_di_ripiego() -> None:
    solitaria = DocSection("Nessun capitolo la reclama", ("Corpo qualunque.",))
    capitoli = text_chapters((solitaria,))
    assert len(capitoli) == 1
    assert capitoli[0][1] == [solitaria]


# --------------------------------------------------------------------------- #
# Indice
# --------------------------------------------------------------------------- #


def test_l_indice_elenca_tutte_le_sezioni(sezioni: tuple[DocSection, ...]) -> None:
    piano = document_plan(CAPITOLI_GRAFICI, text_chapters(sezioni))
    voci = index_entries(piano, first_page=index_page_count(piano) + 1)
    titoli = {voce.title for voce in voci}
    assert {sezione.title for sezione in sezioni} <= titoli
    assert len(voci) == sum(1 + len(capitolo.sections) for capitolo in piano)


def test_le_pagine_dell_indice_crescono(sezioni: tuple[DocSection, ...]) -> None:
    piano = document_plan(CAPITOLI_GRAFICI, text_chapters(sezioni))
    voci = index_entries(piano, first_page=index_page_count(piano) + 1)
    pagine = [voce.page for voce in voci]
    assert pagine == sorted(pagine)
    assert pagine[0] == index_page_count(piano) + 1
    # Ogni sottocapitolo occupa almeno una pagina: due sottocapitoli non possono iniziare
    # sulla stessa, altrimenti l'indice rimanderebbe alla pagina sbagliata.
    solo_sezioni = [voce.page for voce in voci if "." in voce.number]
    assert len(set(solo_sezioni)) == len(solo_sezioni)


def test_le_righe_dell_indice_stanno_nella_larghezza(sezioni: tuple[DocSection, ...]) -> None:
    piano = document_plan(CAPITOLI_GRAFICI, text_chapters(sezioni))
    voci = index_entries(piano, first_page=index_page_count(piano) + 1)
    assert all(len(riga) <= DOC_LINE_WIDTH for riga in index_lines(voci))


def test_il_testo_impaginato_sta_nella_larghezza(sezioni: tuple[DocSection, ...]) -> None:
    """I blocchi verbatim restano intatti per scelta: qui si controllano i paragrafi."""
    for sezione in sezioni:
        for blocco in sezione.body:
            if blocco.startswith("|"):
                continue
            righe = wrap_section(DocSection(sezione.title, (blocco,)))
            assert all(len(riga) <= DOC_LINE_WIDTH for riga in righe)


# --------------------------------------------------------------------------- #
# Ingresso e uscita ricavati dai layout
# --------------------------------------------------------------------------- #


def test_la_composizione_dei_canali_somma_al_totale_del_layout(
    input_layout: InputLayout,
) -> None:
    """357 canali: se la tabella non li ricontasse, la pagina mentirebbe."""
    tabella = input_composition(input_layout)
    assert int(tabella.get_column("canali").sum()) == input_layout.n_channels
    assert input_layout.n_channels == 357


def test_la_composizione_distingue_le_famiglie(input_layout: InputLayout) -> None:
    famiglie = set(input_composition(input_layout).get_column("famiglia").to_list())
    assert {
        "istantanei di superficie",
        "accumulati di superficie",
        "livelli di pressione",
        "invarianti statici",
        "codifica del tempo",
    } <= famiglie


def test_i_canali_di_uscita_sono_nove_per_componente(output_layout: OutputLayout) -> None:
    tabella = output_composition(output_layout)
    assert set(tabella.get_column("canali").to_list()) == {output_layout.output_slots}
    assert int(tabella.get_column("canali").sum()) == output_layout.total_channels
    assert set(tabella.get_column("componente").to_list()) == {
        "mean", "log_var", "occurrence_logit", "amount", "fraction_logit",
    }


# --------------------------------------------------------------------------- #
# Schema dell'architettura
# --------------------------------------------------------------------------- #


def test_lo_schema_conta_i_parametri_veri(
    config_esteso: Config, input_layout: InputLayout, output_layout: OutputLayout
) -> None:
    """I numeri dello schema vengono dal modello costruito, non da costanti."""
    rete = build_network(config_esteso, output_layout, input_layout.n_channels)
    blocchi = architecture_blocks(rete, height=261, width=401)
    assert sum(int(voce["parameters"]) for voce in blocchi) == rete.n_parameters
    assert sum(float(voce["share"]) for voce in blocchi) == pytest.approx(1.0)
    per_nome = {str(voce["name"]): voce for voce in blocchi}
    # to_tokens e' la proiezione densa 8x8: e' il blocco su cui sta la quota piu' grande
    # dopo i blocchi globali, ed e' l'informazione utile dello schema.
    assert per_nome["to_tokens"]["shape"] == (
        rete.spec.embed_channels, 264 // 8, 408 // 8,
    )
    assert float(per_nome["blocks"]["share"]) > float(per_nome["stem"]["share"])


def test_una_rete_senza_spec_non_fa_fallire_lo_schema() -> None:
    from dwf.report import ReportError

    with pytest.raises(ReportError, match="spec"):
        architecture_blocks(object(), height=10, width=10)


# --------------------------------------------------------------------------- #
# Documento
# --------------------------------------------------------------------------- #


def test_il_pdf_ha_esattamente_le_pagine_dichiarate_dall_indice(
    tmp_path: Path, previsione: Forecast, sezioni: tuple[DocSection, ...]
) -> None:
    """L'indice e' vero solo se il conteggio previsto coincide con il PDF prodotto."""
    percorso = write_report(
        previsione, tmp_path / "report.pdf", documentation=True, **FOCUS_DI_PROVA
    )
    piano = document_plan(
        (
            ("Sintesi della previsione", ("Riepilogo della previsione",)),
            ("Campi previsti sul dominio", ("a", "b", "c", "d", "e")),
            ("Andamenti e focus locale", ("f", "g")),
        ),
        text_chapters(sezioni),
    )
    attese = index_page_count(piano) + sum(capitolo.pages for capitolo in piano)
    assert numero_pagine(percorso) == attese


def test_un_contesto_vuoto_produce_pagine_che_dichiarano_il_dato_mancante(
    tmp_path: Path,
    previsione: Forecast,
    input_layout: InputLayout,
    output_layout: OutputLayout,
) -> None:
    """Senza store ne' checkpoint il report nasce comunque, con le pagine dichiarate."""
    senza_dati = write_report(
        previsione,
        tmp_path / "senza_dati.pdf",
        documentation=False,
        model=ModelContext(input_layout=input_layout, output_layout=output_layout),
        **FOCUS_DI_PROVA,
    )
    solo_mappe = write_report(
        previsione, tmp_path / "solo_mappe.pdf", documentation=False, **FOCUS_DI_PROVA
    )
    # Otto pagine in piu': tre sull'ingresso, una sull'architettura, quattro sull'uscita.
    assert numero_pagine(senza_dati) == numero_pagine(solo_mappe) + 8


def test_le_pagine_su_ingresso_e_uscita_usano_i_dati_forniti(
    tmp_path: Path,
    previsione: Forecast,
    input_layout: InputLayout,
    output_layout: OutputLayout,
) -> None:
    forma = previsione.t2m_mean.shape[1:]
    contesto = ModelContext(
        input_layout=input_layout,
        output_layout=output_layout,
        input_fields={
            "t2m": np.full(forma, 4.0, dtype=np.float32),
            "tp": np.full(forma, 0.001, dtype=np.float32),
            "z500": np.full(forma, 54000.0, dtype=np.float32),
        },
        static_fields={"lsm": np.zeros(forma, dtype=np.float32)},
        input_times=tuple(
            previsione.init_time - timedelta(hours=6 * passo)
            for passo in reversed(range(input_layout.input_slots))
        ),
        observed_t2m=previsione.t2m_mean + 0.5,
    )
    percorso = write_report(
        previsione, tmp_path / "con_dati.pdf", documentation=False, model=contesto,
        **FOCUS_DI_PROVA,
    )
    assert percorso.stat().st_size > 20_000
