"""Test di `scripts/presentazione/confronto_ifs.py`: vincitore e intervalli contro IFS."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE))
sys.path.insert(0, str(RADICE / "scripts" / "presentazione"))

from dwf.valutazione_quota import intervallo_variazione_relativa  # noqa: E402
from scripts.presentazione import confronto_ifs  # noqa: E402

NOMI = ("H", "sicurezza", "IFS", "persistenza", "climatologia")


def test_vince_solo_chi_ha_l_intervallo_tutto_dalla_sua_parte():
    # Il caso del 05/12 (giorno 1, 423 stazioni): +0,3% [-4,3; +5,0] non da' ragione a IFS.
    assert confronto_ifs.chi_vince([-4.3, 5.0]) == "no clear difference"
    assert confronto_ifs.chi_vince([-15.1, 6.9]) == "no clear difference"
    assert confronto_ifs.chi_vince([-5.7, -0.4]) == "WindowGist better"
    assert confronto_ifs.chi_vince([0.2, 12.0]) == "IFS better"
    assert confronto_ifs.chi_vince([float("nan"), float("nan")]) == "no clear difference"


def _coppie(rapporto_h: np.ndarray, stazioni: int = 3) -> SimpleNamespace:
    """Errori (previsione, emissione, scadenza, stazione) con osservazioni nulle: H ha l'errore di
    IFS per `rapporto_h` (emissione,), gli altri errori casuali."""
    generatore = np.random.default_rng(11)
    forma = (len(NOMI), rapporto_h.size, 20, stazioni)
    t2m = generatore.uniform(0.5, 3.0, size=forma)
    t2m[0] = t2m[2] * rapporto_h[:, None, None]
    return SimpleNamespace(
        nomi=NOMI,
        t2m=t2m,
        t2m_oss=np.zeros(forma[1:]),
        prob=generatore.uniform(0.0, 1.0, size=forma),
        occorrenza=(generatore.random(forma[1:]) < 0.3).astype(np.float64),
    )


def test_variazioni_contro_ifs_con_l_intervallo_jackknife_condiviso():
    blocchi = np.arange(20) // 5
    # H con l'80% dell'errore di IFS in ogni emissione: -20% e intervallo di larghezza zero.
    t2m = confronto_ifs.misure(_coppie(np.full(20, 0.8)), np.arange(3), blocchi)["t2m_mae"]
    assert t2m["H_contro_IFS_pct"] == [-20.0] * 5 and t2m["complessiva_pct"] == -20.0
    assert t2m["H_contro_IFS_ic"] == [[-20.0] * 5, [-20.0] * 5]
    assert t2m["complessiva_ic"] == [-20.0, -20.0]
    assert confronto_ifs.chi_vince(t2m["complessiva_ic"]) == "WindowGist better"
    # Rapporti diversi per emissione: gli intervalli di `intervallo_variazione_relativa`.
    coppie = _coppie(np.random.default_rng(12).uniform(0.6, 1.4, size=20))
    colonne = np.array([0, 2])
    t2m = confronto_ifs.misure(coppie, colonne, blocchi)["t2m_mae"]
    somme = confronto_ifs.somme_per_giorno(np.abs(coppie.t2m - coppie.t2m_oss[None]), colonne)
    per_giorno = intervallo_variazione_relativa(somme[0], somme[2], blocchi)
    insieme = intervallo_variazione_relativa(somme[0].sum(axis=1), somme[2].sum(axis=1), blocchi)
    assert t2m["H_contro_IFS_ic"] == (100.0 * np.stack(per_giorno)).round(1).tolist()
    assert t2m["complessiva_ic"] == (100.0 * np.stack(insieme)).round(1).tolist()
    assert t2m["coppie"] == 20 * 20 * colonne.size


def test_netta_solo_se_esclude_lo_zero_con_blocchi_di_5_e_di_10_giorni():
    # Il caso del 06/12 (D44, Alpi orientali, giorni 1-5): temperatura [+1,5; +29,2] a blocchi di
    # 5 giorni ma [-6,9; +40,8] a blocchi di 10; pioggia [+5,1; +25,7] e [+4,8; +26,2].
    assert confronto_ifs.chi_vince([1.5, 29.2], [-6.9, 40.8]) == "no clear difference"
    assert confronto_ifs.chi_vince([5.1, 25.7], [4.8, 26.2]) == "IFS better"
    assert confronto_ifs.chi_vince([-5.7, -0.4], [-8.0, 1.0]) == "no clear difference"
    assert confronto_ifs.chi_vince([-5.7, -0.4], [-6.1, -0.2]) == "WindowGist better"


def test_intervalli_a_blocchi_di_10_giorni_accanto_a_quelli_pubblicati():
    coppie = _coppie(np.random.default_rng(13).uniform(0.6, 1.4, size=40))
    colonne = np.array([0, 2])
    corti, lunghi = np.arange(40) // 5, np.arange(40) // 10
    pubblicati = confronto_ifs.misure(coppie, colonne, corti)["t2m_mae"]
    t2m = confronto_ifs.misure(coppie, colonne, corti, lunghi)["t2m_mae"]
    suffisso = confronto_ifs.SUFFISSO_LUNGHI
    assert suffisso == "_blocchi_10_giorni"
    # Le chiavi di prima restano identiche; le nuove usano gli stessi errori con i blocchi lunghi.
    assert {chiave: t2m[chiave] for chiave in pubblicati} == pubblicati
    somme = confronto_ifs.somme_per_giorno(np.abs(coppie.t2m - coppie.t2m_oss[None]), colonne)
    per_giorno = intervallo_variazione_relativa(somme[0], somme[2], lunghi)
    insieme = intervallo_variazione_relativa(somme[0].sum(axis=1), somme[2].sum(axis=1), lunghi)
    assert t2m["H_contro_IFS_ic" + suffisso] == (100.0 * np.stack(per_giorno)).round(1).tolist()
    assert t2m["complessiva_ic" + suffisso] == (100.0 * np.stack(insieme)).round(1).tolist()
