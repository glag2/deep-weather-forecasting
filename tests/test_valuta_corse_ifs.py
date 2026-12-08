"""Prova unica D41 (`scripts/valuta_corse_ifs.py`): esito delle 4 condizioni, intervallo
jackknife-t a blocchi, prodotto al punto di IFS col gradiente dall'orografia di IFS (rifiutata se
manca o non ha i nodi delle corse), rifiuti del test unico (anche senza una correzione IFS stimata
fuori dai suoi ingressi), controllo ERA5 sempre nel test, scelta delle finestre, chiavi delle
cache, verita' alle stazioni all'istante (con l'ora dopo lo slot), esito scritto prima dei numeri
e metadati riletti durante un salvataggio. Offline, con dati sintetici."""

import ast
import json
import math
import os
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import psutil
import pytest
import torch
from scipy.special import stdtrit

import dwf.data.features as features
import scripts.rifinisci_corse_ifs as rifinisci
import scripts.scarica_orografia_ifs as scarica_orografia
import scripts.valuta_corse_ifs as valuta
import scripts.valuta_per_quota as valuta_per_quota
from dwf.checkpoint import save_training_state
from dwf.config import Config
from dwf.data.corse_ifs import SCADENZE_ORE, LettoreCorseIfs, nome_corsa
from dwf.data.features import NormStats
from dwf.data.ingressi_ifs import correzione_ifs_per_variabili
from dwf.data.operational import GRAVITY_M_S2
from dwf.models.window_gist.corse_ifs import CHIAVE_CORSE_IFS
from dwf.osservazioni import Stazione
from dwf.persistence import METADATA_NAME, load_metadata, save_model
from dwf.punto import GRADIENTE_TERMICO_K_PER_M
from dwf.valutazione_quota import blocchi_di_giorni, intervallo_variazione_relativa
from scripts.train_model import NOME_BLOCCO, blocca_destinazione

# Griglia dell'archivio delle corse: latitudini da nord a sud, longitudini da ovest a est.
LAT_IFS = np.round(np.arange(48.0, 45.2, -0.25), 2).astype(np.float32)
LON_IFS = np.round(np.arange(10.5, 14.6, 0.25), 2).astype(np.float32)
GIORNO = date(2026, 4, 10)


def _t2m_lineare(lat, lon):
    return 20.0 - 2.0 * (np.asarray(lat, np.float64) - 46.0) + 0.5 * (np.asarray(lon) - 12.0)


def _quota_lineare(lat, lon):
    return 1000.0 + 400.0 * (np.asarray(lat, np.float64) - 46.0) - 100.0 * (np.asarray(lon) - 12.0)


def _stats() -> NormStats:
    nomi = ("t2m", "u10", "v10", "tp")
    return NormStats(
        mean={nome: 0.0 for nome in nomi},
        std={nome: 1.0 for nome in nomi},
        transform={nome: "identity" for nome in nomi},
        scale={nome: 1.0 for nome in nomi},
        computed_on_split="train",
    )


def _scrivi_corsa(cartella: Path) -> None:
    """Corsa con t2m lineare in lat/lon (la bilineare la rida' esatta) piu' 1 C per scadenza."""
    forma = (len(SCADENZE_ORE), LAT_IFS.size, LON_IFS.size)
    t2m = (
        _t2m_lineare(LAT_IFS[:, None], LON_IFS[None, :])[None] + np.arange(forma[0])[:, None, None]
    )
    np.savez_compressed(
        cartella / nome_corsa(GIORNO),
        latitudini=LAT_IFS,
        longitudini=LON_IFS,
        t2m=t2m.astype(np.float32),
        u10=np.full(forma, 3.0, np.float32),
        v10=np.full(forma, -4.0, np.float32),
        tp=np.cumsum(np.full(forma, 0.001, np.float32), axis=0),
        tcc=np.full(forma, np.nan, np.float32),
        sf=np.full(forma, np.nan, np.float32),
    )


def _quattro(alto: float) -> dict:
    return {
        (verita, rivale): {"variazione": alto - 0.01, "basso": alto - 0.02, "alto": alto}
        for verita in valuta.VERITA
        for rivale in valuta.RIVALI
    }


def test_esito_vince_solo_con_le_quattro_condizioni_sotto_zero():
    assert valuta.esito_d41(_quattro(-0.001)) == (True, [])
    assert valuta.riga_esito(True, []) == "ESITO D41: VINCE"
    # Limite superiore esattamente a zero: non basta; l'esito dice quale condizione manca.
    zero = {**_quattro(-0.05), ("stazioni", "ifs"): {"variazione": -0.02, "alto": 0.0}}
    vince, mancate = valuta.esito_d41(zero)
    assert not vince and mancate == ["contro IFS alle stazioni ARPAV: limite superiore +0.0%"]
    riga = valuta.riga_esito(vince, mancate)
    assert riga == f"ESITO D41: NON VINCE ({mancate[0]})"
    # NaN o None (nessuna coppia, valore letto da JSON) e condizioni assenti non passano mai.
    for vuoto in (math.nan, None):
        senza = {
            **_quattro(-0.05),
            ("pixel", "versione_inca"): {"variazione": vuoto, "alto": vuoto},
        }
        vince, mancate = valuta.esito_d41(senza)
        assert not vince
        assert mancate == ["contro la versione con INCA ai pixel INCA: non valutabile"]
    meno_una = _quattro(-0.05)
    del meno_una[("pixel", "ifs")]
    assert valuta.esito_d41(meno_una) == (False, ["contro IFS ai pixel INCA: non valutabile"])
    vince, mancate = valuta.esito_d41({})
    assert not vince and len(mancate) == 4
    assert valuta.esito_d41(_quattro(-0.001), {"td2m": True, "vento": True}) == (True, [])
    assert valuta.esito_d41(_quattro(-0.001), {"td2m": False, "vento": None}) == (
        False,
        ["guardia td2m violata", "guardia vento non valutabile"],
    )
    vince, mancate = valuta.esito_d41(_quattro(0.01))
    assert not vince and len(mancate) == 4 and "; " in valuta.riga_esito(vince, mancate)
    # Guardia delle secondarie: al piu' +2% sulla versione con INCA, stima puntuale.
    assert valuta.guardia_rispettata(0.02) is True
    assert valuta.guardia_rispettata(0.0201) is False
    assert valuta.guardia_rispettata(math.nan) is None


def test_confronto_appaiato_col_jackknife_a_blocchi_di_dieci_giorni():
    # T0 delle 80 finestre del test, 15/04-03/07/2026: 8 blocchi di 10 giorni (D44).
    t0 = [datetime(2026, 4, 15) + timedelta(days=giorno) for giorno in range(80)]
    blocchi = blocchi_di_giorni(t0, valuta.GIORNI_PER_BLOCCO)
    assert t0[-1] == datetime(2026, 7, 3) and blocchi.tolist() == (np.arange(80) // 10).tolist()
    generatore = np.random.default_rng(3)
    coppie = generatore.integers(50, 100, size=80).astype(np.float64)
    rivale = np.zeros((80, 4))
    rivale[:, 0], rivale[:, 3] = coppie * generatore.uniform(1.0, 3.0, 80), coppie
    # Stesso rapporto in ogni finestra: ogni ripetizione appaiata da' esattamente -10%.
    esatta = rivale.copy()
    esatta[:, 0] *= 0.9
    confronto = valuta.confronta(esatta, rivale, blocchi)
    assert confronto["variazione"] == pytest.approx(-0.1)
    assert confronto["basso"] == pytest.approx(-0.1) and confronto["alto"] == pytest.approx(-0.1)
    assert confronto["coppie"] == int(coppie.sum())
    assert valuta.condizione_rispettata(confronto)
    # Rumore per finestra: intervallo jackknife-t sui blocchi (decisione del 05/12/2026) dalle
    # somme di |errore| e coppie, come `dwf.valutazione_quota.intervallo_variazione_relativa`.
    rumorosa = rivale.copy()
    rumorosa[:, 0] *= generatore.uniform(0.7, 1.1, 80)
    confronto = valuta.confronta(rumorosa, rivale, blocchi)
    basso, alto = intervallo_variazione_relativa(rumorosa[:, [0, 3]], rivale[:, [0, 3]], blocchi)
    assert confronto["basso"] == pytest.approx(float(basso))
    assert confronto["alto"] == pytest.approx(float(alto))
    # Lo stesso a mano: log del rapporto dei MAE senza un blocco alla volta, t con 7 gradi.
    somme = [
        np.stack([valori[blocchi == blocco][:, [0, 3]].sum(axis=0) for blocco in range(8)])
        for valori in (rumorosa, rivale)
    ]

    def log_rapporto(candidata, riferimento):
        return np.log(candidata[..., 0] / candidata[..., 1]) - np.log(
            riferimento[..., 0] / riferimento[..., 1]
        )

    stima = log_rapporto(*(parte.sum(axis=0) for parte in somme))
    repliche = log_rapporto(*(parte.sum(axis=0) - parte for parte in somme))
    margine = stdtrit(7, 0.975) * np.sqrt(7 / 8 * ((repliche - repliche.mean()) ** 2).sum())
    assert confronto["basso"] == pytest.approx(np.expm1(stima - margine))
    assert confronto["alto"] == pytest.approx(np.expm1(stima + margine))
    assert confronto["basso"] < confronto["variazione"] < confronto["alto"]
    puntuale = rumorosa[:, 0].sum() / rivale[:, 0].sum() - 1.0
    assert confronto["variazione"] == pytest.approx(puntuale)
    # Senza coppie tutto NaN, e la condizione non passa.
    vuota = np.zeros((80, 4))
    confronto = valuta.confronta(vuota, vuota, blocchi)
    assert math.isnan(confronto["variazione"]) and math.isnan(confronto["alto"])
    assert confronto["coppie"] == 0 and not valuta.condizione_rispettata(confronto)


def test_prodotto_al_punto_di_ifs_col_gradiente_dalla_quota_della_griglia(tmp_path):
    _scrivi_corsa(tmp_path)
    orografia = _quota_lineare(LAT_IFS[:, None], LON_IFS[None, :]).astype(np.float32)
    lat, lon = np.array([46.51, 46.13, 47.02]), np.array([12.37, 11.81, 12.94])
    griglia = _quota_lineare(lat, lon)
    # Vigo a 951 m, una stazione alla quota della griglia, una 1000 m sopra.
    quote = np.array([951.0, griglia[1], griglia[2] + 1000.0])
    stazioni = valuta.IfsAlPunto(LettoreCorseIfs(tmp_path, lat, lon, _stats()), orografia, quote)
    campi = stazioni.campi(datetime(2026, 4, 10, 0))
    attesa = _t2m_lineare(lat, lon) + GRADIENTE_TERMICO_K_PER_M * (quote - griglia)
    np.testing.assert_allclose(campi["t2m"][0], attesa, atol=1e-3)
    np.testing.assert_allclose(campi["t2m"][19] - campi["t2m"][0], 19.0, atol=1e-4)
    assert campi["t2m"][0, 1] == pytest.approx(_t2m_lineare(lat[1], lon[1]), abs=1e-3)
    assert campi["t2m"][0, 2] - _t2m_lineare(lat[2], lon[2]) == pytest.approx(-5.6, abs=1e-3)
    assert campi["t2m"][0, 0] > _t2m_lineare(lat[0], lon[0])
    np.testing.assert_allclose(campi["vento"], 5.0, rtol=1e-6)
    # Sui pixel (y, x) gli stessi conti verso la quota di ogni pixel; senza corsa None.
    pixel_lat, pixel_lon = np.meshgrid(
        np.linspace(45.9, 47.4, 4), np.linspace(11.2, 13.9, 5), indexing="ij"
    )
    pixel = valuta.IfsAlPunto(
        LettoreCorseIfs(tmp_path, pixel_lat, pixel_lon, _stats()),
        orografia,
        np.full(pixel_lat.shape, 1500.0),
    )
    attesa = _t2m_lineare(pixel_lat, pixel_lon) + GRADIENTE_TERMICO_K_PER_M * (
        1500.0 - _quota_lineare(pixel_lat, pixel_lon)
    )
    np.testing.assert_allclose(pixel.campi(datetime(2026, 4, 10))["t2m"][0], attesa, atol=1e-3)
    assert pixel.campi(datetime(2026, 4, 11)) is None
    assert pixel.campi(datetime(2026, 4, 10, 6)) is None
    with pytest.raises(valuta.ValutazioneError):
        valuta.IfsAlPunto(LettoreCorseIfs(tmp_path, lat, lon, _stats()), orografia[1:], quote)


def _orografia(percorso: Path, **cambi) -> None:
    """Orografia IFS dei nodi delle corse finte nel formato di `scripts/scarica_orografia_ifs.py`;
    `cambi` sostituisce delle voci o, con None, le toglie."""
    voci = {
        "latitudini": LAT_IFS,
        "longitudini": LON_IFS,
        "quota_m": _quota_lineare(LAT_IFS[:, None], LON_IFS[None, :]),
        **{chiave: np.array(f"{chiave} di prova") for chiave in scarica_orografia.PROVENIENZA},
        **cambi,
    }
    contenuto = {chiave: valore for chiave, valore in voci.items() if valore is not None}
    percorso.write_bytes(scarica_orografia.npz_riproducibile(contenuto))


def test_la_quota_della_griglia_di_ifs_e_la_sua_orografia_o_la_prova_non_parte(tmp_path):
    # Decisione dell'autore del 06/12/2026, prima del test unico: il rivale IFS parte
    # dall'orografia di IFS, non dalla z di ERA5; il file e' quello di scarica_orografia_ifs.py,
    # con esattamente i nodi delle corse.
    quota = _quota_lineare(LAT_IFS[:, None], LON_IFS[None, :])
    salvata = scarica_orografia.Orografia(
        np.zeros(3, np.float32), (quota * GRAVITY_M_S2).astype(np.float32), None, "a" * 64
    )
    controllo = salvata._replace(sha256="b" * 64)
    contenuto = scarica_orografia.contenuto_del_file(LAT_IFS, LON_IFS, salvata, controllo)
    file = tmp_path / scarica_orografia.NOME_OROGRAFIA
    file.write_bytes(contenuto)
    letta, provenienza = valuta.orografia_ifs(file, LAT_IFS, LON_IFS)
    np.testing.assert_allclose(letta, quota, atol=1e-3)
    assert set(provenienza) == {"file", "sha256", *scarica_orografia.PROVENIENZA}
    assert provenienza["file"] == file.name
    assert provenienza["sha256"] == valuta.sha256_del_file(file)
    assert provenienza["sha256_messaggio"] == "a" * 64
    assert "b" * 64 in provenienza["controllo"]
    # File assente o rotto, o senza una delle sue voci: la prova non parte.
    (tmp_path / "rotto.npz").write_bytes(b"non e' un npz")
    for nome in ("manca.npz", "rotto.npz"):
        with pytest.raises(valuta.ValutazioneError, match="assente o illeggibile"):
            valuta.orografia_ifs(tmp_path / nome, LAT_IFS, LON_IFS)
    for voce in ("quota_m", "latitudini", "sha256_messaggio"):
        _orografia(file, **{voce: None})
        with pytest.raises(valuta.ValutazioneError, match="assente o illeggibile"):
            valuta.orografia_ifs(file, LAT_IFS, LON_IFS)
    # Nodi diversi da quelli delle corse: spostati, uno in meno, in un altro ordine.
    for cambi in (
        {"latitudini": LAT_IFS + np.float32(0.25)},
        {"longitudini": LON_IFS[:-1]},
        {"latitudini": LAT_IFS[::-1]},
    ):
        _orografia(file, **cambi)
        with pytest.raises(valuta.ValutazioneError, match="nodi diversi"):
            valuta.orografia_ifs(file, LAT_IFS, LON_IFS)
    # Quota non finita o di un'altra forma.
    buco = quota.copy()
    buco[3, 4] = np.nan
    for cambi in ({"quota_m": buco}, {"quota_m": quota[:, :-1]}):
        _orografia(file, **cambi)
        with pytest.raises(valuta.ValutazioneError, match="non finita o fuori dai nodi"):
            valuta.orografia_ifs(file, LAT_IFS, LON_IFS)
    _orografia(file)
    np.testing.assert_array_equal(valuta.orografia_ifs(file, LAT_IFS, LON_IFS)[0], quota)


def test_somme_appaiate_alle_stazioni_e_ai_pixel():
    quote = np.array([500.0, 1200.0, 2000.0])
    maschere = valuta.maschere_delle_fasce(quote)
    assert maschere.sum(axis=1).tolist() == [3, 1, 1, 1]
    osservate = np.array([[1.0, 2.0, np.nan], [1.0, 2.0, 3.0]])
    previste = np.stack([osservate + 1.0, osservate - 2.0, osservate + 0.5])
    # Manca IFS alla prima stazione della seconda scadenza: quella coppia esce per tutti.
    previste[2, 1, 0] = np.nan
    somme = valuta.somme_alle_stazioni(previste, osservate, maschere)
    assert somme.shape == (2, 4, 3, 4)
    np.testing.assert_allclose(somme[:, 0, :, 3], 2.0)
    np.testing.assert_allclose(somme[:, 0, 1, 0], 4.0)
    np.testing.assert_allclose(somme[1, 3, :, 3], 1.0)
    np.testing.assert_allclose(somme[0, 3, :, 3], 0.0)
    # Ai pixel la rugiada si confronta senza IFS, la t2m solo dove ci sono tutte e tre.
    vero = {nome: np.zeros((2, 2, 2)) for nome in valuta.VARIABILI}
    vero["t2m"][0, 0, 0] = np.nan
    sorgenti = {
        "nuovo": {nome: np.ones((2, 2, 2)) for nome in valuta.VARIABILI},
        "versione_inca": {nome: np.full((2, 2, 2), 2.0) for nome in valuta.VARIABILI},
        "ifs": {"t2m": np.full((2, 2, 2), -3.0), "vento": np.full((2, 2, 2), 0.5)},
    }
    sorgenti["ifs"]["t2m"][1, 1, 1] = np.nan
    pixel = valuta.somme_ai_pixel(sorgenti, vero)
    t2m, td2m = valuta.VARIABILI.index("t2m"), valuta.VARIABILI.index("td2m")
    np.testing.assert_allclose(pixel[:, :, t2m, 3], [[3.0, 3.0, 3.0], [3.0, 3.0, 3.0]])
    np.testing.assert_allclose(pixel[:, 2, t2m, 0], [9.0, 9.0])
    np.testing.assert_allclose(pixel[:, :, td2m, 3], [[4.0, 4.0, 0.0], [4.0, 4.0, 0.0]])


def _limiti() -> dict:
    """Limiti del piano: quelli della configurazione della rifinitura, dal cambio del 04/12."""
    config = Config.load(rifinisci.CONFIG, project_root=rifinisci.RADICE)
    return rifinisci.limiti_della_config(config)


def _rifinitura(
    cartella: Path,
    perdite: tuple[float, ...] = (0.5, 0.4, 0.3, *([0.35] * 30)),
    *,
    completata: bool = True,
    impronta: str = "finestre del piano",
    ottimizzatore: dict | None = None,
) -> None:
    """Una rifinitura finta come la scrive `rifinisci_corse_ifs.py`: latest (metadati coi limiti
    registrati, di default quelli del piano col cambio dell'autore del 04/12, e stato),
    cronologia a fine corsa e best coi pesi medi dell'epoca migliore."""
    storia = [{"epoch": epoca, "val_1km": valore} for epoca, valore in enumerate(perdite)]
    migliore = int(np.argmin(perdite))
    if ottimizzatore is None:
        piano = _limiti()
        prima = {"passo": 3e-4, "epoche_massime": 30, "pazienza": 6}
        ottimizzatore = rifinisci.descrizione_del_passo(3e-4, 1e-5, 0.999, piano, piano["epoche"])
        ottimizzatore["cambio"] = rifinisci.cambio_dell_autore(piano, 7, prima)
    metadati_latest = {
        "checkpoint_kind": "latest",
        "epoch": len(perdite) - 1,
        "completed": completata,
        "ottimizzatore": ottimizzatore,
    }
    save_model(cartella / "latest", {"peso": np.zeros(1, np.float32)}, metadati_latest)
    save_training_state(
        cartella / "latest",
        epoch=len(perdite) - 1,
        best_epoch=migliore,
        best_val_loss=float(min(perdite)),
        history=storia,
        completed=completata,
        optimizer=torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))]),
        scheduler=None,
        media=None,
    )
    (cartella / "history.json").write_text(json.dumps(storia), encoding="utf-8")
    metadati = {
        "checkpoint_kind": "best",
        "weights": "media_esponenziale",
        "epoch": migliore,
        CHIAVE_CORSE_IFS: {"finestre": {"impronta": impronta}},
    }
    save_model(cartella / "best", {"peso": np.zeros(1, np.float32)}, metadati)


def test_test_unico_rifiutato_senza_rifinitura_finita_o_con_esito_gia_scritto(tmp_path):
    # Piano dal cambio dell'autore del 04/12: al piu' 200 epoche, arresto dopo 30 senza
    # miglioramento, plateau come train.py; migliore e arresto sulla perdita a 1 km.
    limiti = _limiti()
    assert (limiti["epoche"], limiti["pazienza"]) == (200, 30)
    esito = tmp_path / "esito_test.json"
    vuota = tmp_path / "vuota"
    vuota.mkdir()
    with pytest.raises(valuta.ValutazioneError, match="nessuna rifinitura"):
        valuta.controlla_test_unico(vuota, esito, limiti)
    # Arresto anticipato dopo 30 epoche senza miglioramento: finita come da piano.
    finita = tmp_path / "finita"
    _rifinitura(finita)
    assert valuta.problemi_della_rifinitura(finita, limiti, "finestre del piano") == []
    valuta.controlla_test_unico(finita, esito, limiti, "finestre del piano")
    with pytest.raises(valuta.ValutazioneError, match="max-finestre"):
        valuta.controlla_test_unico(finita, esito, limiti, "altre finestre")
    # Una corsa ancora viva tiene il blocco della cartella; uno orfano non conta.
    (finita / NOME_BLOCCO).write_text(str(os.getpid()), encoding="utf-8")
    with pytest.raises(valuta.ValutazioneError, match="in corso"):
        valuta.controlla_test_unico(finita, esito, limiti)
    morto = next(pid for pid in range(4_000_000, 4_100_000, 4) if not psutil.pid_exists(pid))
    (finita / NOME_BLOCCO).write_text(str(morto), encoding="utf-8")
    valuta.controlla_test_unico(finita, esito, limiti)
    # L'esito del test si scrive una volta sola: dopo, ogni nuovo tentativo e' rifiutato.
    valuta.scrivi_esito(esito, {"esito": "primo"}, una_volta=True)
    with pytest.raises(valuta.ValutazioneError, match="gia' stato letto"):
        valuta.controlla_test_unico(finita, esito, limiti)
    with pytest.raises(FileExistsError):
        valuta.scrivi_esito(esito, {"esito": "secondo"}, una_volta=True)
    assert json.loads(esito.read_text(encoding="utf-8")) == {"esito": "primo"}
    altro = tmp_path / "altro_esito.json"
    # Non completata; completata senza arresto ne' ultima epoca; da una prova con --max-epoche
    # (alla sua ultima epoca, ma coi limiti registrati diversi dal piano); coi limiti del passo
    # costante di prima del 04/12 (30 epoche, arresto dopo 6).
    piano = rifinisci.descrizione_del_passo(3e-4, 1e-5, 0.999, limiti, limiti["epoche"])
    prova = rifinisci.descrizione_del_passo(3e-4, 1e-5, 0.999, limiti, 2)
    costante = {"costante": True, "passo": 3e-4, "epoche_massime": 30, "pazienza": 6}
    for nome, perdite, completata, ottimizzatore in (
        ("in_corso", (0.5, 0.4, 0.3), False, piano),
        ("ferma", (0.5, 0.4, 0.3), True, piano),
        ("prova", (0.5, 0.4, 0.3), True, prova),
        ("costante", (0.5, 0.4, 0.3, *([0.35] * 6)), True, costante),
    ):
        cartella = tmp_path / nome
        _rifinitura(cartella, perdite, completata=completata, ottimizzatore=ottimizzatore)
        with pytest.raises(valuta.ValutazioneError, match="rifinitura finita"):
            valuta.controlla_test_unico(cartella, altro, limiti)
    assert valuta.problemi_della_rifinitura(tmp_path / "prova", limiti) == [
        "limiti registrati in latest diversi dal piano: epoche_massime 2 e non 200"
    ]
    # Tutte le 200 epoche del piano senza arresto anticipato: finita anche cosi'.
    duecento = tmp_path / "duecento"
    _rifinitura(duecento, tuple(1.0 - 0.001 * epoca for epoca in range(201)))
    assert valuta.problemi_della_rifinitura(duecento, limiti) == []
    # Senza history.json (la corsa non e' arrivata in fondo) o senza best.
    (finita / NOME_BLOCCO).unlink()
    (finita / "history.json").unlink()
    with pytest.raises(valuta.ValutazioneError, match=r"history\.json"):
        valuta.controlla_test_unico(finita, altro, limiti)
    _rifinitura(finita)
    for file in (finita / "best").iterdir():
        file.unlink()
    (finita / "best").rmdir()
    with pytest.raises(valuta.ValutazioneError, match="Metadati assenti"):
        valuta.controlla_test_unico(finita, altro, limiti)


def test_il_blocco_della_rifinitura_si_legge_come_in_train_model(tmp_path):
    # Blocco di train_model.py, "pid avvio": vale solo per il processo nato in quell'istante.
    limiti = _limiti()
    esito = tmp_path / "esito_test.json"
    finita = tmp_path / "finita"
    _rifinitura(finita)
    blocco = finita / NOME_BLOCCO
    with blocca_destinazione(finita):
        pid, avvio = blocco.read_text(encoding="utf-8").split()
        assert int(pid) == os.getpid()
        assert valuta.rifinitura_in_corso(finita) == os.getpid()
        with pytest.raises(valuta.ValutazioneError, match="in corso"):
            valuta.controlla_test_unico(finita, esito, limiti)
        # Stesso PID nato in un altro istante (riusato dopo un arresto forzato): non e' in corso.
        blocco.write_text(f"{pid} {float(avvio) - 3600.0!r}", encoding="utf-8")
        assert valuta.rifinitura_in_corso(finita) is None
        valuta.controlla_test_unico(finita, esito, limiti)
        # Formato di prima, solo il PID: in corso finche' il PID esiste, come prima.
        blocco.write_text(pid, encoding="utf-8")
        assert valuta.rifinitura_in_corso(finita) == os.getpid()
        with pytest.raises(valuta.ValutazioneError, match="in corso"):
            valuta.controlla_test_unico(finita, esito, limiti)
    assert not blocco.exists() and valuta.rifinitura_in_corso(finita) is None


def test_riga_di_comando_del_test_unico(monkeypatch):
    def argomenti(*valori: str):
        monkeypatch.setattr(sys, "argv", ["valuta_corse_ifs.py", *valori])
        return valuta.analizza_argomenti()

    # Il blocco test solo insieme a --test-unico, con tutte le finestre e la rifinitura del piano.
    for rifiutati in (
        ("--blocco", "test"),
        ("--test-unico",),
        ("--blocco", "test", "--test-unico", "--max-finestre", "3"),
        ("--blocco", "test", "--test-unico", "--cartella", "prova"),
        ("--max-finestre", "0"),
    ):
        with pytest.raises(SystemExit):
            argomenti(*rifiutati)
    # Il controllo con ingressi ERA5 sta dentro il test unico (D41): c'e' anche senza il flag.
    for valori in (("--blocco", "test", "--test-unico"), ("--test-unico", "--blocco", "test")):
        test = argomenti(*valori)
        assert (test.blocco, test.test_unico, test.ingressi_era5) == ("test", True, True)
    test = argomenti("--blocco", "test", "--test-unico", "--ingressi-era5")
    assert (test.blocco, test.test_unico, test.ingressi_era5) == ("test", True, True)
    prova = argomenti("--max-finestre", "3")
    assert (prova.blocco, prova.test_unico, prova.max_finestre) == ("val", False, 3)
    assert prova.ingressi_era5 is False and argomenti("--ingressi-era5").ingressi_era5 is True


def test_test_unico_e_prove_a_secco_a_blocchi_di_dieci_giorni_di_t0(monkeypatch, capsys):
    # D44: 10 giorni di T0 fissati dalla regola, nel test unico e nelle prove a secco.
    for valori in (
        ("--blocco", "test", "--test-unico"),
        ("--blocco", "val"),
        ("--max-finestre", "3"),
    ):
        monkeypatch.setattr(sys, "argv", ["valuta_corse_ifs.py", *valori])
        assert valuta.analizza_argomenti().giorni_per_blocco == 10
    # Le stampe dicono la lunghezza dei blocchi accanto agli intervalli.
    generatore = np.random.default_rng(4)
    quantita = len(valuta.QUANTITA)
    pixel = valuta.Somme(
        generatore.uniform(1.0, 2.0, (80, 5, 1, 3, 3, quantita)), ("riquadro",), valuta.VARIABILI
    )
    stazioni = valuta.Somme(
        generatore.uniform(1.0, 2.0, (80, 5, 4, 3, 1, quantita)), valuta.GRUPPI_STAZIONI, ("t2m",)
    )
    valuta.stampa(valuta.analizza(pixel, stazioni, np.arange(80) // 10), None, 10)
    assert capsys.readouterr().out.count("[IC 95% jackknife-t, blocchi di 10 giorni di T0]") == 2


def _correzione(percorso: Path, *escluso: str) -> None:
    """File come lo scrive `scripts/stima_correzione_ifs.py`, coi giorni esclusi `escluso`."""
    forma = (1, 4, 2, 3)
    np.savez_compressed(
        percorso,
        variabili=np.array(["t2m"]),
        ore=np.array([0, 6, 12, 18]),
        scarto=np.zeros(forma, np.float32),
        conteggi=np.ones(forma, np.int32),
        escluso=np.array(escluso),
    )


def test_il_test_unico_vuole_la_correzione_stimata_fuori_dai_suoi_ingressi(tmp_path):
    # Ingressi delle 80 finestre del test D41: dal primo slot della prima (10/04 00 UTC) all'ultimo
    # T0 (03/07 00 UTC), ogni 6 ore.
    istanti = [datetime(2026, 4, 10) + timedelta(hours=6 * passo) for passo in range(337)]
    assert istanti[-1] == datetime(2026, 7, 3)
    variabili = ["t2m", "u850"]
    config = SimpleNamespace(
        data_root=tmp_path, ifs_correction_path=tmp_path / "correzione_ifs_era5.npz"
    )
    # Prove a secco: la correzione di P, senza controlli.
    assert valuta.correzione_degli_ingressi(config, variabili, istanti, test_unico=False) == (
        config.ifs_correction_path,
        None,
    )
    # Test unico: senza il file stimato senza il blocco di test non parte.
    file = tmp_path / "correzione_ifs_era5_senza_test_d41_quota.npz"
    with pytest.raises(valuta.ValutazioneError, match="senza_test_d41_quota"):
        valuta.correzione_degli_ingressi(config, variabili, istanti, test_unico=True)
    # Il blocco di test intero, o i soli giorni degli ingressi: il lettore apre il `_quota`.
    for escluso in (("2026-04-10", "2026-07-08"), ("2026-04-10", "2026-07-03")):
        _correzione(file, *escluso)
        correzione, periodo = valuta.correzione_degli_ingressi(
            config, variabili, istanti, test_unico=True
        )
        assert correzione_ifs_per_variabili(correzione, variabili) == file
        assert periodo == tuple(date.fromisoformat(giorno) for giorno in escluso)
    # La correzione di P (esclude il val) o un giorno d'ingresso dentro la stima: rifiutate.
    for escluso in (
        ("2026-01-26", "2026-04-04"),
        ("2026-04-11", "2026-07-08"),
        ("2026-04-10", "2026-07-02"),
    ):
        _correzione(file, *escluso)
        with pytest.raises(valuta.ValutazioneError, match="escludendo"):
            valuta.correzione_degli_ingressi(config, variabili, istanti, test_unico=True)
    # Senza giorni esclusi registrati non si sa su cosa e' stimata.
    np.savez_compressed(file, scarto=np.zeros(1, np.float32))
    with pytest.raises(valuta.ValutazioneError, match="periodo escluso"):
        valuta.correzione_degli_ingressi(config, variabili, istanti, test_unico=True)
    # Con la config della rifinitura il file e' quello `_quota` nella radice dei dati.
    vera = Config.load(rifinisci.CONFIG, project_root=rifinisci.RADICE)
    nome = correzione_ifs_per_variabili(
        vera.data_root / valuta.CORREZIONE_DEL_TEST, vera.variables.dynamic_short_names
    ).name
    assert nome == "correzione_ifs_era5_senza_test_d41_quota.npz"


class _Lettore:
    def valid_time(self, slot: int) -> datetime:
        return datetime(2026, 1, 1) + timedelta(hours=6 * slot)


class _Corse:
    def percorso(self, riferimento: datetime) -> Path | None:
        return Path(nome_corsa(riferimento.date())) if riferimento.hour == 0 else None


def test_le_finestre_del_test_solo_col_test_unico(monkeypatch):
    blocchi = {
        "train": list(range(80)),
        "val": list(range(100, 140)),
        "test": list(range(200, 240)),
    }
    chiesti = []

    def inizi(config, fold, nome):
        chiesti.append(nome)
        return blocchi[nome]

    monkeypatch.setattr(rifinisci, "sample_starts", inizi)
    monkeypatch.setattr(
        valuta, "split_bounds", lambda config, fold, nome: (200, 280) if nome == "test" else None
    )
    config = SimpleNamespace(windows=SimpleNamespace(input_slots=21, output_slots=20))
    val = valuta.finestre_del_blocco(config, "val", _Lettore(), _Corse())
    # T0 (ultimo slot d'ingresso) alle 00 UTC: inizio + 20 multiplo di 4.
    assert val == [inizio for inizio in blocchi["val"] if (inizio + 20) % 4 == 0]
    assert "test" not in chiesti and not set(val) & set(range(200 - 41, 280))
    with pytest.raises(valuta.ValutazioneError, match="test-unico"):
        valuta.finestre_del_blocco(config, "test", _Lettore(), _Corse())
    assert "test" not in chiesti
    test = valuta.finestre_del_blocco(config, "test", _Lettore(), _Corse(), test_unico=True)
    assert test == [inizio for inizio in blocchi["test"] if (inizio + 20) % 4 == 0]
    with pytest.raises(valuta.ValutazioneError, match="fuori"):
        valuta.finestre_del_blocco(config, "train", _Lettore(), _Corse())
    # Una finestra di validazione che con le scadenze arriva negli slot del test: rifiutata.
    blocchi["val"] = [*blocchi["val"], 164]
    with pytest.raises(valuta.ValutazioneError, match="toccano gli slot del test"):
        valuta.finestre_del_blocco(config, "val", _Lettore(), _Corse())


def test_con_meno_di_due_blocchi_nessun_intervallo_e_nessuna_vittoria():
    # Il nuovo sempre il 10% meglio: con un blocco solo ogni ripetizione darebbe -10% esatto.
    rivale = np.tile([[2.0, 0.0, 0.0, 1.0]], (4, 1))
    nuovo = rivale * np.array([0.9, 1.0, 1.0, 1.0])
    for blocchi in (np.array([], dtype=np.int64), np.zeros(4, dtype=np.int64)):
        confronto = valuta.confronta(nuovo[: blocchi.size], rivale[: blocchi.size], blocchi)
        assert math.isnan(confronto["basso"]) and math.isnan(confronto["alto"])
        assert not valuta.condizione_rispettata(confronto)
    assert confronto["variazione"] == pytest.approx(-0.1)
    vince, mancate = valuta.esito_d41(dict.fromkeys(_quattro(-0.1), confronto))
    assert not vince and len(mancate) == 4
    assert all(voce.endswith("non valutabile") for voce in mancate)
    # Due blocchi: l'intervallo si stima, qui -10% in ogni ripetizione.
    due = valuta.confronta(nuovo, rivale, np.array([0, 0, 1, 1]))
    assert due["alto"] == pytest.approx(-0.1) and valuta.condizione_rispettata(due)


def _stazioni(quota_m: float = 951.0) -> valuta.StazioniArpav:
    """Due stazioni ARPAV della prova, la prima alla quota `quota_m`."""
    return valuta.StazioniArpav(
        ids=np.array(["100", "101"]),
        nomi=np.array(["Domegge", "Cortina"]),
        lat=np.array([46.46, 46.54]),
        lon=np.array([12.41, 12.13]),
        quota_m=np.array([quota_m, 1240.0]),
        righe=np.array([80, 91]),
        colonne=np.array([101, 79]),
        km=np.array([0.3, 0.4]),
        osservate=np.zeros((2, 1)),
        istanti=np.array([datetime(2026, 4, 10)], dtype="datetime64[ns]"),
    )


def test_la_chiave_delle_finestre_segue_dipendenze_store_corse_stazioni_e_versione(
    tmp_path, monkeypatch
):
    base = Config.load(valuta.RADICE / "configs" / "default.yaml", project_root=tmp_path)
    config = base.model_copy(
        update={"features": base.features.model_copy(update={"include_inca": True})}
    )
    cartella = config.fold_dir(valuta.FOLD)
    cartella.mkdir(parents=True)
    statistiche = cartella / "norm_stats.parquet"
    statistiche.write_bytes(b"statistiche A")
    for store in (config.zarr_path, config.inca_path):
        (store / "t2m").mkdir(parents=True)
        (store / ".zmetadata").write_text("{}", encoding="utf-8")
        (store / "t2m" / "0.0.0").write_bytes(b"blocco")
    config.inca_raccordo_path.write_bytes(b"raccordo A")
    ifs = tmp_path / "ifs.zarr"
    ifs.mkdir()
    (ifs / ".zmetadata").write_text("{}", encoding="utf-8")
    (tmp_path / "ifs_manifest.json").write_text("{}", encoding="utf-8")
    corse = [tmp_path / nome_corsa(GIORNO + timedelta(days=giorno)) for giorno in range(2)]
    for corsa in corse:
        corsa.write_bytes(b"corsa")
    impronte = {"nuovo": "a", "versione_inca": "b", "correzione": None, "orografia_ifs": "c"}

    def chiave(con=config, lette=(*corse, None), quota_m=951.0):
        dipendenze = valuta.dipendenze_numeriche(con, valuta.FOLD)
        stazioni = _stazioni(quota_m)
        return valuta.chiave_delle_finestre(con, dipendenze, impronte, ifs, lette, stazioni)

    prima = chiave()
    assert chiave() == prima
    seme = config.training.seed + 1
    altra = config.model_copy(
        update={"training": config.training.model_copy(update={"seed": seme})}
    )
    assert chiave(con=altra) != prima
    # Una dipendenza alla volta: statistiche, raccordo INCA v2 -> v1, store INCA (verita' e
    # ingresso a 1 km) e corse IFS lette; col contenuto di prima la chiave torna com'era.
    for file, altro in (
        (statistiche, b"statistiche B"),
        (config.inca_raccordo_path, b"raccordo B"),
        (config.inca_path / "t2m" / "0.0.0", b"blocco riscritto"),
        (config.inca_path / ".zmetadata", b'{"t2m": 1}'),
        (corse[1], b"corsa corretta"),
    ):
        contenuto = file.read_bytes()
        file.write_bytes(altro)
        assert chiave() != prima, file.name
        file.write_bytes(contenuto)
        assert chiave() == prima, file.name
    # Store delle analisi IFS: metadati consolidati e manifest accanto, non il solo nome.
    for file in (ifs / ".zmetadata", tmp_path / "ifs_manifest.json"):
        file.write_text('{"istanti": 2}', encoding="utf-8")
        assert chiave() != prima, file.name
        prima = chiave()
    # L'elenco esatto delle stazioni: un'altra quota cambia la previsione alla stazione.
    assert chiave(quota_m=952.0) != prima
    # L'orografia IFS del rivale (06/12/2026): un'altra cambia le previsioni di IFS in cache.
    impronte["orografia_ifs"] = "d"
    assert chiave() != prima
    impronte["orografia_ifs"] = "c"
    assert chiave() == prima
    # Una corsa nuova per una finestra del blocco cambia la chiave; una fuori dal blocco no.
    assert chiave(lette=(*corse, corse[0])) != prima
    (tmp_path / nome_corsa(date(2026, 12, 1))).write_bytes(b"corsa di dicembre")
    assert chiave() == prima
    # Una versione nuova (cosi' le cache della versione 1) non riusa le cartelle.
    for nome in ("VERSIONE_METRICHE", "VERSIONE_CACHE"):
        with monkeypatch.context() as versione:
            versione.setattr(valuta, nome, getattr(valuta, nome) + 1)
            assert chiave() != prima, nome
    # La versione della sola cache delle stazioni (verita' all'istante, 06/12) non tocca le
    # previsioni in cache.
    with monkeypatch.context() as versione:
        versione.setattr(valuta, "VERSIONE_CACHE_STAZIONI", valuta.VERSIONE_CACHE_STAZIONI + 1)
        assert chiave() == prima


def test_la_chiave_delle_stazioni_segue_anagrafica_e_dati_degli_istanti(tmp_path):
    arpav = tmp_path / "arpav"
    (arpav / "orari").mkdir(parents=True)
    (arpav / "tempo_reale").mkdir()
    (arpav / "anagrafica.json").write_text('{"stazioni": []}', encoding="utf-8")
    for nome in ("100_2025.csv", "100_2026.csv"):
        (arpav / "orari" / nome).write_text(f"{nome}\n", encoding="utf-8")
    reale = arpav / "tempo_reale" / "100.csv"
    reale.write_text(
        "tempo,t2m_c,tp_mm\n2026-04-10 06:00:00,5.0,0.0\n2026-11-12 00:00:00,1.0,0.0\n",
        encoding="utf-8",
    )
    istanti = [datetime(2026, 4, 10, 0), datetime(2026, 4, 10, 6)]
    lat, lon = np.meshgrid(np.linspace(46.0, 46.5, 3), np.linspace(12.0, 12.6, 4), indexing="ij")

    def chiave(con_istanti=istanti, lat_pixel=lat):
        return valuta.chiave_delle_stazioni(arpav, con_istanti, lat_pixel, lon)

    prima = chiave()
    assert chiave() == prima
    # Fuori dagli istanti nulla conta: le righe che il tempo reale aggiunge ogni 6 ore, i file
    # pubblicati di altri anni, un file del tempo reale senza righe negli istanti.
    with reale.open("a", encoding="utf-8") as file:
        file.write("2026-12-05 12:00:00,2.0,0.0\n")
    (arpav / "orari" / "100_2025.csv").write_text("corretto\n", encoding="utf-8")
    (arpav / "orari" / "101_2024.csv").write_text("nuovo\n", encoding="utf-8")
    (arpav / "tempo_reale" / "101.csv").write_text(
        "tempo,t2m_c,tp_mm\n2026-11-12 00:00:00,1.0,0.0\n", encoding="utf-8"
    )
    assert chiave() == prima
    # Contano anagrafica, file pubblicati dell'anno degli istanti e righe del tempo reale negli
    # istanti (nei byte, non nei nomi), poi istanti e posizione dei pixel INCA.
    for file, testo in (
        (arpav / "anagrafica.json", '{"stazioni": [{"id": "100"}]}'),
        (arpav / "orari" / "100_2026.csv", "corretto\n"),
        (reale, reale.read_text(encoding="utf-8").replace("5.0", "5.5")),
    ):
        vecchio = file.read_text(encoding="utf-8")
        file.write_text(testo, encoding="utf-8")
        assert chiave() != prima, file.name
        file.write_text(vecchio, encoding="utf-8")
    assert chiave() == prima
    (arpav / "orari" / "102_2026.csv").write_text("nuova stazione\n", encoding="utf-8")
    assert chiave() != prima
    assert chiave(con_istanti=[*istanti, datetime(2026, 4, 10, 12)]) != chiave()
    assert chiave(lat_pixel=lat + 0.01) != chiave()


def test_i_metadati_si_rileggono_se_la_rifinitura_li_sta_salvando(tmp_path, monkeypatch):
    limiti = _limiti()
    finita = tmp_path / "finita"
    _rifinitura(finita)
    best = finita / "best"
    nuovi = {**load_metadata(best), "val_1km": 0.3}
    # A meta' pubblicazione di un best (la gara della revisione R11): i metadati nuovi sono gia'
    # al loro posto, il manifesto e' ancora quello vecchio. Letta una volta sola, la rifinitura
    # sembrerebbe guasta.
    (best / METADATA_NAME).write_text(json.dumps(nuovi), encoding="utf-8")
    with monkeypatch.context() as una_volta:
        una_volta.setattr(valuta_per_quota, "TENTATIVI_CHECKPOINT", 1)
        problemi = valuta.problemi_della_rifinitura(finita, limiti, "finestre del piano")
    assert len(problemi) == 1 and "generazione" in problemi[0]
    pause = []

    def aspetta(secondi):
        pause.append(secondi)
        save_model(best, {"peso": np.zeros(1, np.float32)}, nuovi)

    monkeypatch.setattr(valuta_per_quota, "time", SimpleNamespace(sleep=aspetta))
    assert valuta.problemi_della_rifinitura(finita, limiti, "finestre del piano") == []
    assert pause == [1.0]


def test_la_verita_all_istante_usa_anche_l_ora_dopo_l_ultimo_slot():
    # La t2m vera a uno slot usa anche l'ora dopo (decisione dell'autore del 06/12/2026), la
    # pioggia le 6 ore prima: ore e anni dell'archivio da leggere, anche a cavallo d'anno.
    slot = [datetime(2026, 4, 15, 6), datetime(2026, 7, 3, 18)]
    assert valuta.ore_della_verita(slot) == (datetime(2026, 4, 15, 0), datetime(2026, 7, 3, 19))
    assert list(valuta.anni_della_verita(slot)) == [2026]
    assert list(valuta.anni_della_verita([datetime(2026, 12, 31, 23)])) == [2026, 2027]
    assert list(valuta.anni_della_verita([datetime(2027, 1, 1, 0)])) == [2026, 2027]


def test_le_stazioni_della_prova_hanno_la_t2m_all_istante():
    # Verita' ARPAV = (m(t) + m(t+1 h)) / 2; senza l'ora dopo la t2m manca e la stazione, senza
    # altre t2m, resta fuori. Le altre reti non entrano.
    lat, lon = np.meshgrid(np.linspace(46.0, 46.5, 3), np.linspace(12.0, 12.6, 4), indexing="ij")
    ore = pd.date_range("2026-04-15 05:00", periods=3, freq="h")

    def tabella(valori):
        return pd.DataFrame({"t2m_c": valori, "tp_mm": 0.0}, index=ore)

    domegge = Stazione("arpav", "100", "Domegge", 46.25, 12.2, 822.0)
    senza_ora_dopo = Stazione("arpav", "101", "Lozzo", 46.25, 12.4, 900.0)
    altra_rete = Stazione("bolzano", "102", "Sesto", 46.5, 12.2, 900.0)
    serie = {
        domegge: tabella([1.0, 2.0, 4.0]),
        senza_ora_dopo: tabella([1.0, 2.0, np.nan]),
        altra_rete: tabella([1.0, 2.0, 4.0]),
    }
    scelte = valuta.scegli_stazioni_arpav(serie, lat, lon, [datetime(2026, 4, 15, 6)])
    assert scelte.ids.tolist() == ["100"]
    assert scelte.osservate.tolist() == [[3.0]]


def test_la_chiave_delle_stazioni_segue_l_ora_dopo_e_la_sua_versione(tmp_path, monkeypatch):
    # Con la verita' all'istante conta anche l'ora dopo l'ultimo istante (a cavallo d'anno nel file
    # pubblicato dell'anno dopo); la versione della cache delle stazioni e' solo sua.
    arpav = tmp_path / "arpav"
    (arpav / "orari").mkdir(parents=True)
    (arpav / "tempo_reale").mkdir()
    (arpav / "anagrafica.json").write_text('{"stazioni": []}', encoding="utf-8")
    reale = arpav / "tempo_reale" / "100.csv"
    righe = "tempo,t2m_c,tp_mm\n2026-12-31 18:00:00,5.0,0.0\n"
    reale.write_text(righe, encoding="utf-8")
    lat, lon = np.meshgrid(np.linspace(46.0, 46.5, 3), np.linspace(12.0, 12.6, 4), indexing="ij")

    def chiave(istanti=(datetime(2026, 12, 31, 18),)):
        return valuta.chiave_delle_stazioni(arpav, list(istanti), lat, lon)

    prima = chiave()
    reale.write_text(righe + "2026-12-31 20:00:00,4.0,0.0\n", encoding="utf-8")
    assert chiave() == prima
    reale.write_text(righe + "2026-12-31 19:00:00,4.0,0.0\n", encoding="utf-8")
    assert chiave() != prima
    reale.write_text(righe, encoding="utf-8")
    tardi = (datetime(2026, 12, 31, 23),)
    senza_gennaio = chiave(tardi)
    (arpav / "orari" / "100_2027.csv").write_text("gennaio\n", encoding="utf-8")
    assert chiave(tardi) != senza_gennaio
    assert chiave() == prima
    with monkeypatch.context() as versione:
        versione.setattr(valuta, "VERSIONE_CACHE", valuta.VERSIONE_CACHE + 1)
        assert chiave() == prima
    with monkeypatch.context() as versione:
        versione.setattr(valuta, "VERSIONE_CACHE_STAZIONI", valuta.VERSIONE_CACHE_STAZIONI + 1)
        assert chiave() != prima


def test_i_numeri_si_stampano_solo_dopo_aver_scritto_l_esito(tmp_path, monkeypatch, capsys):
    # Prima l'esito (scrittura esclusiva), poi i numeri: un errore prima della scrittura non ne
    # mostra nessuno e il test unico non si rilegge dopo averli visti.
    generatore = np.random.default_rng(5)
    quantita = len(valuta.QUANTITA)
    pixel = valuta.Somme(
        generatore.uniform(1.0, 2.0, (80, 5, 1, 3, 3, quantita)), ("riquadro",), valuta.VARIABILI
    )
    stazioni = valuta.Somme(
        generatore.uniform(1.0, 2.0, (80, 5, 4, 3, 1, quantita)), valuta.GRUPPI_STAZIONI, ("t2m",)
    )
    analisi = valuta.analizza(pixel, stazioni, np.arange(80) // 10)
    contenuto = {"esito": {"riga": "ESITO D41: NON VINCE (prova)"}}
    esito = tmp_path / "esito_test.json"
    esito.write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError):
        valuta.concludi(esito, contenuto, analisi, None, 10, una_volta=True)
    assert capsys.readouterr().out == ""
    esito.unlink()
    letti = []
    stampa = valuta.stampa

    def stampa_dopo_l_esito(*argomenti):
        letti.append(json.loads(esito.read_text(encoding="utf-8")))
        stampa(*argomenti)

    monkeypatch.setattr(valuta, "stampa", stampa_dopo_l_esito)
    valuta.concludi(esito, contenuto, analisi, None, 10, una_volta=True)
    assert letti == [contenuto]
    uscita = capsys.readouterr().out
    assert "verita' alle stazioni: t2m all'istante dello slot" in uscita
    assert uscita.rstrip().endswith("ESITO D41: NON VINCE (prova)")


def test_main_scrive_l_esito_prima_di_stampare_i_numeri():
    # Nel programma i numeri passano solo da `concludi`, dopo la provenienza (chiamate a git).
    albero = ast.parse(Path(valuta.__file__).read_text(encoding="utf-8"))
    main = next(
        nodo for nodo in albero.body if isinstance(nodo, ast.FunctionDef) and nodo.name == "main"
    )
    righe = {
        nodo.func.id: nodo.lineno
        for nodo in ast.walk(main)
        if isinstance(nodo, ast.Call) and isinstance(nodo.func, ast.Name)
    }
    assert "stampa" not in righe and "scrivi_esito" not in righe
    assert righe["provenienza"] < righe["concludi"]


def test_main_porta_ifs_dalla_sua_orografia_che_entra_nella_chiave_della_cache():
    # La quota della griglia di IFS viene da `orografia_ifs`, non dalla z statica di ERA5 del
    # lettore, ed entra nelle impronte della chiave della cache delle previsioni (con IFS).
    albero = ast.parse(Path(valuta.__file__).read_text(encoding="utf-8"))
    main = next(
        nodo for nodo in albero.body if isinstance(nodo, ast.FunctionDef) and nodo.name == "main"
    )
    chiamate = {
        nodo.func.id
        for nodo in ast.walk(main)
        if isinstance(nodo, ast.Call) and isinstance(nodo.func, ast.Name)
    }
    attributi = {nodo.attr for nodo in ast.walk(main) if isinstance(nodo, ast.Attribute)}
    assert "orografia_ifs" in chiamate
    assert not {"static", "static_path"} & attributi
    (impronte,) = (
        nodo.value
        for nodo in ast.walk(main)
        if isinstance(nodo, ast.Assign)
        and [getattr(bersaglio, "id", None) for bersaglio in nodo.targets] == ["impronte"]
    )
    assert "orografia_ifs" in [chiave.value for chiave in impronte.keys]


def test_l_esito_unico_si_ritenta_se_un_altro_processo_lo_blocca(tmp_path, monkeypatch):
    # Un blocco all'apertura e uno a meta' scrittura (OneDrive, antivirus): si ritenta, e il file
    # lasciato a meta' si toglie prima del nuovo tentativo, cosi' l'esito resta uno e intero.
    esito = tmp_path / "esito_test.json"
    apri = Path.open
    tentativi = []

    class ScritturaInterrotta:
        def __init__(self, file):
            self.file = file

        def __enter__(self):
            return self

        def __exit__(self, *errore):
            self.file.close()

        def write(self, testo):
            self.file.write(testo[:5])
            raise PermissionError(13, "file bloccato a meta' scrittura")

    def apri_con_blocchi(percorso, *argomenti, **opzioni):
        modo = argomenti[0] if argomenti else opzioni.get("mode", "r")
        if percorso == esito and modo == "x":
            tentativi.append(percorso.exists())
            if len(tentativi) == 1:
                raise PermissionError(13, "file bloccato all'apertura")
            if len(tentativi) == 2:
                return ScritturaInterrotta(apri(percorso, *argomenti, **opzioni))
        return apri(percorso, *argomenti, **opzioni)

    pause = []
    monkeypatch.setattr(features, "time", SimpleNamespace(sleep=pause.append))
    monkeypatch.setattr(Path, "open", apri_con_blocchi)
    valuta.scrivi_esito(esito, {"esito": "unico"}, una_volta=True)
    assert tentativi == [False, False, False] and pause == [0.5, 1.0]
    assert json.loads(esito.read_text(encoding="utf-8")) == {"esito": "unico"}
    with pytest.raises(FileExistsError):
        valuta.scrivi_esito(esito, {"esito": "secondo"}, una_volta=True)
