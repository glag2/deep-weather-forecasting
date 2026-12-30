"""`scripts/presentazione/rete_numpy.py`: stesse uscite e stesse attenzioni della rete torch."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE / "scripts" / "presentazione"))

from rete_numpy import GRIGLIE, ReteNumpy  # noqa: E402

from dwf.models.heads import OutputLayout  # noqa: E402
from dwf.models.window_gist.griglia_globale import GlobaleSpec  # noqa: E402
from dwf.models.window_gist.innesto import InnestoSpec  # noqa: E402
from dwf.models.window_gist.rete import WindowGistNet, WindowGistSpec  # noqa: E402

# Lati non multipli del patch ne' della finestra, per provare riempimento e ritaglio.
FORMA = (45, 58)
FORMA_INCA, FORMA_GLOBALE = (18, 23), (11, 21)
CANALI, CANALI_INCA, CANALI_GLOBALI = 6, 5, 7
ISTANTI, STAZIONI = 3, 40
CARATTERISTICHE = 3 + 10 + 4 * ISTANTI
FINESTRA, TESTE, STAZIONE_VUOTA = 4, 4, 5
GUARDA = [("regionale", 3, 6), ("inca", 1, 4), ("globale", 2, 2), ("regionale", 11, 14)]


def _geometrie() -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    inca = np.meshgrid(
        np.linspace(17.0, 21.0, FORMA_INCA[0]),
        np.linspace(24.0, 30.0, FORMA_INCA[1]),
        indexing="ij",
    )
    globale = np.meshgrid(
        np.linspace(-30.0, 90.0, FORMA_GLOBALE[0]),
        np.linspace(-60.0, 150.0, FORMA_GLOBALE[1]),
        indexing="ij",
    )
    return tuple(inca), tuple(globale)


def _rete_torch(generatore: torch.Generator) -> WindowGistNet:
    inca, globale = _geometrie()
    canali = [
        SimpleNamespace(group="stato", source_variable=f"v{indice // 3}", lag=indice % 3)
        for indice in range(CANALI)
    ]
    bersagli = [SimpleNamespace(name=nome, head="gaussian") for nome in ("t2m", "tcc")]
    rete = WindowGistNet(
        WindowGistSpec(
            in_channels=CANALI,
            token_channels=32,
            patch=4,
            blocks=2,
            heads=TESTE,
            window=FINESTRA,
            temporal_mixer=True,
            gated_attention=True,
            stazioni_caratteristiche=CARATTERISTICHE,
        ),
        OutputLayout.from_targets(bersagli, output_slots=2),
        input_layout=SimpleNamespace(channels=canali, n_channels=CANALI),
        innesto=InnestoSpec(
            in_channels=CANALI_INCA,
            out_channels=4,
            channels=32,
            patch=4,
            heads=TESTE,
            integrato=True,
            raggruppamento_chiavi=1,
        ),
        geometria_innesto=(*inca, 0.7),
        globale=GlobaleSpec(in_channels=CANALI_GLOBALI, patch=4, compressione=1),
        geometria_globale=globale,
    ).eval()
    # Pesi casuali ovunque: molti nascono a zero e nasconderebbero gli errori.
    with torch.no_grad():
        for nome, parametro in rete.named_parameters():
            if not nome.endswith(("log_scala", "norm.weight")):
                parametro.normal_(std=0.3 if parametro.ndim < 2 else 0.08, generator=generatore)
    return rete


@pytest.fixture(scope="module")
def coppia() -> dict[str, object]:
    generatore = torch.Generator().manual_seed(7)
    rete = _rete_torch(generatore)
    stazioni = torch.randn(1, STAZIONI, CARATTERISTICHE, generator=generatore)
    stazioni[..., 0] = torch.rand(1, STAZIONI, generator=generatore) * FORMA[0]
    stazioni[..., 1] = torch.rand(1, STAZIONI, generator=generatore) * FORMA[1]
    stazioni[..., 2] = 0.7
    stazioni[..., -2 * ISTANTI :] = (stazioni[..., -2 * ISTANTI :] > 0).float()
    stazioni[:, STAZIONE_VUOTA, -2 * ISTANTI :] = 0.0
    ingressi = {
        "features": torch.randn(1, CANALI, *FORMA, generator=generatore),
        "stazioni": stazioni,
        "inca": torch.randn(1, CANALI_INCA, *FORMA_INCA, generator=generatore),
        "globale": torch.randn(1, CANALI_GLOBALI, *FORMA_GLOBALE, generator=generatore),
    }
    inca, globale = _geometrie()
    leggera = ReteNumpy(
        {nome: valori.numpy() for nome, valori in rete.state_dict().items()},
        forma=FORMA,
        geometria_inca=inca,
        geometria_globale=globale,
        teste=TESTE,
        finestra=FINESTRA,
        pezzo=50,
    )
    return {"torch": rete, "numpy": leggera, "ingressi": ingressi}


def _calcola(rete: ReteNumpy, ingressi: dict[str, torch.Tensor], guarda: list) -> tuple:
    vettori = {nome: valori[0].numpy() for nome, valori in ingressi.items()}
    # Due gruppi di canali in ordine sparso: il risultato non dipende da come si dividono.
    gruppi = [(indici, vettori["features"][indici]) for indici in ([4, 1], [0, 2, 3, 5])]
    token = rete.token_regionali(gruppi, rete.nucleo_regionale()) + rete.termine_noto
    token, sulle_stazioni = rete.stazioni(
        token, vettori["stazioni"], [(r, c) for griglia, r, c in guarda if griglia == "regionale"]
    )
    griglie = {
        "regionale": token,
        "inca": rete.incorpora("inca", vettori["inca"]),
        "globale": rete.incorpora("globale", vettori["globale"]),
    }
    per_blocco = []
    for numero in range(rete.blocchi):
        griglie, dettagli = rete.blocco(numero, griglie, guarda)
        per_blocco.append(dettagli)
    return griglie, sulle_stazioni, per_blocco


def test_uscite_uguali_alla_rete_torch(coppia: dict[str, object]) -> None:
    with torch.no_grad():
        attese = coppia["torch"](**coppia["ingressi"])
    rete = coppia["numpy"]
    griglie, _, _ = _calcola(rete, coppia["ingressi"], [])
    for griglia, attesa in zip(("regionale", "inca"), attese, strict=True):
        attesa = attesa[0].numpy()
        ottenuta = rete.uscita(griglia, griglie[griglia], range(len(attesa)))
        assert ottenuta.shape == attesa.shape
        np.testing.assert_allclose(ottenuta, attesa, atol=1e-4 * float(np.abs(attesa).max()))


def test_pesi_sommano_a_uno_dentro_la_finestra(coppia: dict[str, object]) -> None:
    rete = coppia["numpy"]
    _, sulle_stazioni, per_blocco = _calcola(rete, coppia["ingressi"], GUARDA)
    assert len(sulle_stazioni) == 2
    for pesi in sulle_stazioni:
        assert pesi.shape == (TESTE, STAZIONI + 1)
        np.testing.assert_allclose(pesi.sum(axis=1), 1.0, rtol=1e-5)
        assert pesi[:, STAZIONE_VUOTA].max() == 0.0
    for numero, dettagli in enumerate(per_blocco):
        for (griglia, riga, colonna), voce in zip(GUARDA, dettagli, strict=True):
            np.testing.assert_allclose(voce["locale"].sum(axis=(1, 2)), 1.0, rtol=1e-5)
            np.testing.assert_allclose(voce["globale"].sum(axis=1), 1.0, rtol=1e-5)
            assert voce["globale"].shape[1] == sum(rete.chiavi_per_sorgente)
            r0, c0 = voce["origine"]
            assert r0 <= riga < r0 + FINESTRA and c0 <= colonna < c0 + FINESTRA
            alto, largo = rete.token[griglia]
            # Blocchi dispari: finestre spostate di mezzo lato, dove ce n'e' piu' d'una.
            mossa = FINESTRA // 2 if numero % 2 and min(alto, largo) > FINESTRA else 0
            assert (r0 % FINESTRA, c0 % FINESTRA) == (mossa, mossa)
            righe, colonne = np.arange(r0, r0 + FINESTRA), np.arange(c0, c0 + FINESTRA)
            dentro = np.outer((righe >= 0) & (righe < alto), (colonne >= 0) & (colonne < largo))
            assert voce["locale"][:, ~dentro].sum() < 1e-6


def test_token_e_chiavi_della_configurazione_a_tre_griglie() -> None:
    inca = np.meshgrid(
        np.linspace(108.0, 114.0, 172), np.linspace(205.0, 213.0, 203), indexing="ij"
    )
    globale = np.meshgrid(np.arange(91) * 8.0, np.arange(180) * 8.0, indexing="ij")
    pesi = {
        "patch_embed.weight": np.zeros((256, 1, 4, 4)),
        "blocks.3.ffn_norm.weight": np.zeros(256),
    }
    rete = ReteNumpy(pesi, forma=(261, 401), geometria_inca=inca, geometria_globale=globale)
    assert rete.token == {"regionale": (66, 101), "inca": (43, 51), "globale": (23, 45)}
    assert tuple(rete.token) == GRIGLIE
    # Riassunto regionale 4 x 4, regionali attorno a INCA, tutti i token INCA e globali.
    assert rete.chiavi_per_sorgente == (442, 4 * 5, 2193, 1035)
