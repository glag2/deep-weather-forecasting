"""Quadro del supervisore (`scripts/supervisore.ps1`): validazione delle corse con monitor a 1 km,
sezione della giornata di P (inizio dal manifesto del congelamento, due giri al giorno, giri
lunghi), scarichi periodici rifiutati per disco e ore in UTC con l'ora legale della macchina.

Le funzioni dello script si caricano dal sorgente col parser di PowerShell; righe del quadro e
segnali finiscono in un file. Nessun processo, attivita' pianificata o log vero si tocca.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pytest

SUPERVISORE = Path(__file__).resolve().parents[1] / "scripts" / "supervisore.ps1"
POWERSHELL = shutil.which("powershell")
pytestmark = pytest.mark.skipif(POWERSHELL is None, reason="serve Windows PowerShell")

ARMATURA = r"""
$ErrorActionPreference = 'Stop'
$token = $null
$errori = $null
$analizzatore = [System.Management.Automation.Language.Parser]
$albero = $analizzatore::ParseFile('@SUPERVISORE@', [ref]$token, [ref]$errori)
if ($errori.Count -gt 0) { throw "supervisore.ps1 non si analizza: $($errori[0])" }
$funzioni = $albero.FindAll({
        param($nodo)
        $nodo -is [System.Management.Automation.Language.FunctionDefinitionAst]
    }, $false)
foreach ($funzione in $funzioni) { . ([scriptblock]::Create($funzione.Extent.Text)) }
# Anche i lavori periodici veri dello script, che StatoPeriodici legge da $periodici.
$assegnazioni = $albero.FindAll({
        param($nodo)
        $nodo -is [System.Management.Automation.Language.AssignmentStatementAst] -and
        $nodo.Left.Extent.Text -eq '$periodici'
    }, $false)
foreach ($assegnazione in $assegnazioni) { . ([scriptblock]::Create($assegnazione.Extent.Text)) }
$script:righe = [System.Collections.Generic.List[string]]::new()
function Riga([string]$Etichetta, [string]$Testo, [string]$Colore) {
    $script:righe.Add("$Testo|$Colore")
}
function Segnala([string]$Tipo, [string]$Testo) { $script:righe.Add("segnale ${Tipo}: $Testo") }
# Niente Utilita' di pianificazione vera: l'attivita' della giornata risulta mancante.
function New-Object { throw 'niente COM nelle prove' }
@CHIAMATA@
[System.IO.File]::WriteAllLines('@USCITA@', $script:righe)
"""


def _quadro(tmp_path: Path, chiamata: str) -> list[str]:
    """Righe del quadro ("testo|colore") e segnali di `chiamata` con le funzioni dello script."""
    uscita = tmp_path / "quadro.txt"
    testo = (
        ARMATURA.replace("@SUPERVISORE@", str(SUPERVISORE).replace("'", "''"))
        .replace("@USCITA@", str(uscita).replace("'", "''"))
        .replace("@CHIAMATA@", chiamata)
    )
    armatura = tmp_path / "armatura.ps1"
    armatura.write_text(testo, encoding="utf-8")
    comando = [POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass"]
    esito = subprocess.run(
        [*comando, "-File", str(armatura)], capture_output=True, text=True, timeout=120, check=False
    )
    assert esito.returncode == 0, esito.stdout + esito.stderr
    return uscita.read_text(encoding="utf-8").splitlines()


# Parte grossa congelata come nella rifinitura D41: fra le epoche cambiano solo le voci a 1 km.
GROSSA = {"t2m_nll": -0.817, "u10_nll": 0.638, "v10_nll": 0.669, "tcc_nll": 1.045}
GROSSA |= {"tp_occurrence": 0.352, "tp_amount": 0.467, "sf_fraction": 0.145, "sf_soglia_0": 0.1}
GROSSA |= {"t2m_mae_celsius": 1.5057, "wind_speed_mae_m_s": 2.3, "tcc_mae_percentage_points": 24.1}
GROSSA |= {"tp_brier": 0.1271, "sf_fraction_mae": 0.0829}


def _voce(epoca: int, val_1km: float, t2m_1km: float) -> dict:
    """Voce della cronologia di training_state.json come la scrive la rifinitura D41."""
    voce = {"epoch": epoca, "train_loss": 1.33, "val_loss": 2.38 + val_1km, "val_1km": val_1km}
    return voce | {"seconds": 3000.0, "val_components": GROSSA | {"t2m_mae_1km_celsius": t2m_1km}}


@pytest.mark.parametrize(
    ("monitor", "migliore", "titolo", "temperatura", "ultima_voce"),
    [
        # Prima la colonna T era la MAE della parte grossa, uguale a ogni epoca, e lo scarto era
        # tutto "0": la parte a 1 km, che decide la rifinitura, non compariva.
        ("val_1km", 0.0326, " T1km ", " 1.562 ", "neve 0, 1 km +0.103|"),
        # Le altre corse restano come prima.
        ("val_loss", 2.4126, "  T C ", " 1.51 ", "nuvole 0, pioggia 0, neve 0|"),
    ],
)
def test_col_monitor_a_1_km_la_validazione_mostra_la_parte_a_1_km(
    tmp_path: Path, monitor: str, migliore: float, titolo: str, temperatura: str, ultima_voce: str
) -> None:
    stato = tmp_path / "training_state.json"
    storia = [_voce(0, 0.0905, 1.6511), _voce(1, 0.0326, 1.5513), _voce(2, 0.1359, 1.5617)]
    stato.write_text(json.dumps({"history": storia}), encoding="utf-8")
    chiamata = "\n".join(
        [
            f"$stato = Get-Content -Raw -LiteralPath '{stato}' | ConvertFrom-Json",
            "$pesi = @{ gaussian = 1.0; precip_occurrence = 1.0; precip_amount = 1.0 }",
            "$pesi += @{ snow_fraction = 1.0; snow_thresholds = 1.0 }",
            f"$migliore = [pscustomobject]@{{ Epoca = 1; Val = {migliore} }}",
            f"MostraValidazione @($stato.history) $migliore $pesi 3000 '{monitor}'",
        ]
    )
    righe = _quadro(tmp_path, chiamata)
    # Intestazione, epoche 0-2, confronto con la migliore e scomposizione per voce.
    assert len(righe) == 6
    assert titolo in righe[0]
    assert temperatura in righe[3]
    assert righe[-1].endswith(ultima_voce)


def test_le_voci_della_perdita_seguono_forma_e_pesi_per_bersaglio(tmp_path: Path) -> None:
    config = tmp_path / "prova.yaml"
    config.write_text(
        "    gaussian: 1.0\n    gaussian_form: crps\n"
        "    gaussian_per_target: {t2m: 10.0, u10: 2.0}  # v10: 7\n    innesto: 1.0\n",
        encoding="utf-8",
    )
    blocco = tmp_path / "blocco.yaml"
    blocco.write_text(
        "    gaussian: 1.0\n    gaussian_per_target:\n      t2m: 3.0\n    innesto: 1.0\n",
        encoding="utf-8",
    )
    chiamata = "\n".join(
        [
            "$voci = [pscustomobject]@{ t2m_crps = 0.5; u10_crps = 0.25; v10_crps = 0.125 }",
            f"$ora = VociPerdita $voci (PesiPerdita '{config}')",
            "Riga '' ('{0:0.000} {1:0.000}' -f $ora.T, $ora.vento)",
            "$voci = [pscustomobject]@{ t2m_nll = -0.5; u10_nll = 0.25; v10_nll = 0.125 }",
            f"$ora = VociPerdita $voci (PesiPerdita '{blocco}')",
            "Riga '' ('{0:0.000} {1:0.000}' -f $ora.T, $ora.vento)",
        ]
    )
    righe = [riga.replace(",", ".") for riga in _quadro(tmp_path, chiamata)]
    assert righe == ["5.000 0.625|", "-1.500 0.375|"]


MATTINO = [
    r"2026-12-07 09:30:05 giornata P, emissioni alle 00 UTC: configs\h_6h_5g_finale.yaml",
    "2026-12-07 09:40:12 aggiornamento delle stazioni d'ingresso: uscita 3 (mancanti o errore, "
    "dettagli sopra); le previsioni girano lo stesso e registrano gli ingressi mancanti",
    "  stazioni nell'ultimo slot: temperatura in 1134 celle, pioggia in 1354",
    "2026-12-07 09:45:09 fine: 3 previsioni calcolate, 0 fallite, 0 non tentate, "
    "0 con ingressi incompleti",
]
STAZIONI_DEL_MATTINO = (
    "aggiornamento uscita 3 (mancanti o errore, dettagli sopra); nell'ultimo slot temperatura in "
    "1134 celle, pioggia in 1354|Yellow"
)


# Attivita' della giornata finta per StatoP: due config di P, ultimo avvio (@ULTIMA@, ora della
# macchina) con esito @ESITO@ (1 = uscita 1, 267009 = in corso).
ATTIVITA_FINTA = r"""
function New-Object {
    $argomenti = '-Config configs\h_6h_5g_finale.yaml'
    $argomenti += ' -ConfigSicurezza configs\h_6h_5g_base40.yaml'
    $azioni = [pscustomobject]@{ Prima = [pscustomobject]@{ Arguments = $argomenti } }
    $azioni | Add-Member ScriptMethod Item { param($numero) $this.Prima }
    $attivita = [pscustomobject]@{
        LastTaskResult = @ESITO@; State = 3; Definition = [pscustomobject]@{ Actions = $azioni }
        LastRunTime = [datetime]'@ULTIMA@'; NextRunTime = [datetime]'2026-12-09 09:30:00'
    }
    $cartella = [pscustomobject]@{ Attivita = $attivita }
    $cartella | Add-Member ScriptMethod GetTask { param($nome) $this.Attivita }
    $servizio = [pscustomobject]@{ Cartella = $cartella }
    $servizio | Add-Member ScriptMethod Connect { }
    $servizio | Add-Member ScriptMethod GetFolder { param($percorso) $this.Cartella }
    $servizio
}
"""

# La giornata di P in corso, fra i processi che StatoP riceve.
GIORNATA_IN_CORSO = r"@([pscustomobject]@{ CommandLine = 'powershell scripts\giornata_p.ps1' })"


def _stato_p(
    tmp_path: Path,
    log: list[str],
    *,
    adesso: str | None = None,
    congelato: str | None = None,
    attivita: str | None = None,
    esito: int = 1,
    processi: str = "@()",
) -> list[str]:
    """Sezione P del quadro col log della giornata `log`: `adesso` ("AAAA-MM-GG hh:mm", ora della
    macchina) fissa l'ora, `congelato` scrive il manifesto del congelamento (senza, il manifesto
    manca), con `attivita` (ultimo avvio, "AAAA-MM-GG hh:mm:ss") l'attivita' della giornata e'
    quella finta, con esito `esito`; `processi` sono i processi vivi (espressione di PowerShell)."""
    (tmp_path / "giornata_p.log").write_text("\n".join(log) + "\n", encoding="utf-8")
    manifesto = tmp_path / "congelamento_p.json"
    manifesto.unlink(missing_ok=True)
    if congelato is not None:
        manifesto.write_text(json.dumps({"congelato_utc": congelato}), encoding="utf-8")
    banco = str(tmp_path).replace("'", "''")
    percorso = str(manifesto).replace("'", "''")
    finta = ATTIVITA_FINTA.replace("@ULTIMA@", attivita or "").replace("@ESITO@", str(esito))
    # StatoP decide in UTC, all'istante in cui la macchina segna `adesso`.
    istante = f" ([datetime]'{adesso}').ToUniversalTime()" if adesso else ""
    chiamata = "\n".join(
        [
            f"$banco = '{banco}'; $cartellaPrevisioni = '{banco}'",
            f"$manifestoCongelamento = '{percorso}'",
            "$fineP = [datetime]::new(2027, 4, 30)",
            r"$cartellaAttivitaP = '\dwf\'; $nomeAttivitaP = 'giornata_p'",
            f"function Get-Date {{ [datetime]'{adesso}' }}" if adesso else "",
            finta if attivita else "",
            f"StatoP {processi}{istante}",
        ]
    )
    return _quadro(tmp_path, chiamata)


def _ultimo_giro(righe: list[str]) -> str:
    (riga,) = [riga for riga in righe if riga.startswith("ultimo giro ")]
    return riga


def test_le_stazioni_vengono_dall_ultimo_giro_che_le_ha_aggiornate(tmp_path: Path) -> None:
    # Il giro delle 13:30 trova gia' salvate le previsioni del giorno e non tocca le stazioni:
    # prima il quadro perdeva la riga delle stazioni (e il suo avviso) fino al giorno dopo.
    pomeriggio = [
        r"2026-12-07 13:30:04 giornata P, emissioni alle 00 UTC: configs\h_6h_5g_finale.yaml",
        "2026-12-07 13:31:10 fine: 0 previsioni calcolate, 0 fallite, 0 non tentate, "
        "0 con ingressi incompleti",
    ]
    righe = _stato_p(tmp_path, [*MATTINO, *pomeriggio])
    fine = "0 previsioni calcolate, 0 fallite, 0 non tentate, 0 con ingressi incompleti|"
    assert _ultimo_giro(righe).endswith(f"13:30-13:31: {fine}")
    assert f"stazioni (giro del 07/12 09:30): {STAZIONI_DEL_MATTINO}" in righe
    # Con il solo giro del mattino la riga resta quella di prima.
    assert f"stazioni: {STAZIONI_DEL_MATTINO}" in _stato_p(tmp_path, MATTINO)


def test_un_giro_senza_l_emissione_di_oggi_e_un_avviso(tmp_path: Path) -> None:
    esito = (
        "0 previsioni calcolate, 0 fallite, 0 non tentate, 3 con ingressi incompleti, "
        "emissione di oggi 2026-12-07T00 di h_6h_5g_finale non calcolata"
    )
    righe = _stato_p(tmp_path, [MATTINO[0], f"2026-12-07 09:33:24 fine: {esito}"])
    assert _ultimo_giro(righe).endswith(f": {esito}|Yellow")
    segnali = [riga for riga in righe if riga.startswith("segnale Avvisi: giornata di P del ")]
    assert len(segnali) == 1
    assert segnali[0].endswith(esito)


def _segnali(righe: list[str], tipo: str) -> list[str]:
    """Testi dei segnali di tipo `tipo` ("Problemi", "Avvisi"), in ordine alfabetico."""
    prefisso = f"segnale {tipo}: "
    return sorted(riga.removeprefix(prefisso) for riga in righe if riga.startswith(prefisso))


STAZIONI_DEL_06 = [
    r"2026-12-06 09:30:06 giornata P, emissioni alle 00 UTC: configs\h_6h_5g_finale.yaml",
    "2026-12-06 09:40:12 aggiornamento delle stazioni d'ingresso: completo",
    "  stazioni nell'ultimo slot: temperatura in 1162 celle, pioggia in 1353",
    "2026-12-06 09:45:09 fine: 3 previsioni calcolate, 0 fallite, 0 non tentate, "
    "0 con ingressi incompleti",
]
NON_CALCOLATA = (
    "0 previsioni calcolate, 0 fallite, 0 non tentate, 3 con ingressi incompleti, "
    "emissione di oggi 2026-12-07T00 di h_6h_5g_finale non calcolata"
)
# Il 07/12 i due giri trovano incompleta l'emissione di oggi: piano vuoto, stazioni non aggiornate.
SENZA_OGGI = [
    r"2026-12-07 09:30:05 giornata P, emissioni alle 00 UTC: configs\h_6h_5g_finale.yaml",
    f"2026-12-07 09:33:24 fine: {NON_CALCOLATA}",
    r"2026-12-07 13:30:04 giornata P, emissioni alle 00 UTC: configs\h_6h_5g_finale.yaml",
    f"2026-12-07 13:33:10 fine: {NON_CALCOLATA}",
]


def test_p_comincia_dalla_prima_emissione_dopo_il_congelamento(tmp_path: Path) -> None:
    # Prima il quadro aveva P dal 21/12 scritto a mano: col ricongelamento del 06/12 sera, il 07/12
    # la giornata senza la previsione di oggi era solo da tenere d'occhio e "manca la previsione"
    # taceva. Ora P comincia come per piano e verifiche (inizio_di_p).
    for modello in ("finale", "base40"):
        (tmp_path / f"2026120600_h_6h_5g_{modello}.json").write_text("{}", encoding="utf-8")
    congelato = "2026-12-06T21:40:12+00:00"
    righe = _stato_p(
        tmp_path,
        SENZA_OGGI,
        adesso="2026-12-07 14:00",
        congelato=congelato,
        attivita="2026-12-07 13:30:02",
    )
    assert "P al giorno 1 di 145 (dal 07/12 al 30/04, congelato il 06/12 21:40 UTC)|" in righe
    assert _segnali(righe, "Problemi") == [
        f"giornata di P del 07/12: {NON_CALCOLATA}",
        "manca la previsione di oggi di 5g_base40",
        "manca la previsione di oggi di 5g_finale",
        "ultima giornata di P uscita con 1 (log giornata_p.log)",
    ]
    assert _segnali(righe, "Avvisi") == []
    # La sera del congelamento le giornate sono ancora prove a secco.
    righe = _stato_p(
        tmp_path,
        STAZIONI_DEL_06,
        adesso="2026-12-06 22:00",
        congelato=congelato,
        attivita="2026-12-06 09:30:01",
    )
    assert "congelato il 06/12 21:40 UTC; P dal 07/12 al 30/04, prima prove a secco|" in righe
    assert _segnali(righe, "Problemi") == []
    assert _segnali(righe, "Avvisi") == ["ultima giornata di P uscita con 1 (log giornata_p.log)"]
    # La notte del 07/12, prima del giro delle 09:30, l'ultimo giro e' ancora quello del 06/12:
    # resta prova a secco, come l'ultimo avvio dell'attivita' e le stazioni di quel giro.
    secco = "3 previsioni calcolate, 0 fallite, 0 non tentate, impronte del congelamento cambiate"
    del_06 = [
        *STAZIONI_DEL_06[:3],
        "  ATTENZIONE: nessuna stazione nell'ultimo slot",
        f"2026-12-06 09:45:09 fine: {secco}",
    ]
    righe = _stato_p(
        tmp_path,
        del_06,
        adesso="2026-12-07 08:00",
        congelato=congelato,
        attivita="2026-12-06 09:30:01",
    )
    assert "P al giorno 1 di 145 (dal 07/12 al 30/04, congelato il 06/12 21:40 UTC)|" in righe
    assert _segnali(righe, "Problemi") == []
    assert _segnali(righe, "Avvisi") == [
        f"giornata di P del 06/12: {secco}",
        "l'ultima giornata di P ha previsto senza stazioni in alcuni slot (log giornata_p.log)",
        "ultima giornata di P uscita con 1 (log giornata_p.log)",
    ]
    # Senza manifesto ogni giornata e' prova a secco, anche dopo il 21/12 (riserva del piano).
    righe = _stato_p(
        tmp_path, SENZA_OGGI, adesso="2026-12-22 14:00", attivita="2026-12-22 13:30:02"
    )
    senza = r"P non congelato (manca configs\congelamento_p.json): ogni giornata e' prova a secco"
    assert f"{senza}|Yellow" in righe
    assert _segnali(righe, "Problemi") == []
    # Manifesto illeggibile: inizio_di_p esce e il piano si ferma, quindi e' un problema.
    righe = _stato_p(tmp_path, SENZA_OGGI, adesso="2026-12-07 14:00", congelato="stasera")
    rotto = r"configs\congelamento_p.json illeggibile (congelato_utc): il piano di P si ferma"
    assert f"{rotto}|Red" in righe
    assert _segnali(righe, "Problemi") == [
        "manifesto del congelamento di P illeggibile "
        r"(configs\congelamento_p.json): il piano si ferma"
    ]


def test_l_inizio_di_p_e_quello_di_piano_e_verifiche(tmp_path: Path) -> None:
    from scripts.controlla_archivi import inizio_di_p

    congelamenti = [
        "2026-12-16T21:40:12+00:00",
        "2026-12-17T00:00:00+00:00",  # alle 00 UTC in punto vale gia' l'emissione di quell'ora
        "2026-12-16T23:30:00-01:00",  # 17/12 00:30 UTC
        "2026-12-17T00:30:00+01:00",  # 16/12 23:30 UTC
        "2026-12-16T21:40:12",  # senza fuso orario: UTC
    ]
    attesi, chiamata = [], []
    for numero, congelato in enumerate(congelamenti):
        manifesto = tmp_path / f"congelamento_{numero}.json"
        manifesto.write_text(json.dumps({"congelato_utc": congelato}), encoding="utf-8")
        attesi.append(inizio_di_p(manifesto)[0].isoformat())
        percorso = str(manifesto).replace("'", "''")
        chiamata.append(
            f"$script:righe.Add((InizioDiP '{percorso}').Inizio.ToString('yyyy-MM-dd'))"
        )
    assert attesi == ["2026-12-17", "2026-12-17", "2026-12-18", "2026-12-17", "2026-12-17"]
    assert _quadro(tmp_path, "\n".join(chiamata)) == attesi


def test_le_stazioni_di_un_giro_di_ieri_ne_dicono_la_data(tmp_path: Path) -> None:
    # Il 07/12 i due giri senza l'emissione di oggi non aggiornano le stazioni: la riga e' del giro
    # del 06/12, che prima il quadro chiamava "giro delle 09:30" come se fosse di oggi.
    righe = _stato_p(tmp_path, [*STAZIONI_DEL_06, *SENZA_OGGI])
    stazioni = "aggiornamento completo; nell'ultimo slot temperatura in 1162 celle, pioggia in 1353"
    assert f"stazioni (giro del 06/12 09:30): {stazioni}|" in righe


def test_un_giro_lungo_non_nasconde_ultimo_giro_e_stazioni(tmp_path: Path) -> None:
    # Recupero di tre giorni con tre modelli: ~500 righe, piu' delle 400 che il quadro leggeva.
    # Prima mancava "ultimo giro" e, dopo il giro delle 13:30, la riga delle stazioni.
    previsioni = [f"  riga {numero} delle nove previsioni" for numero in range(500)]
    fine = "9 previsioni calcolate, 0 fallite, 0 non tentate, 0 con ingressi incompleti"
    recupero = [*MATTINO[:3], *previsioni, f"2026-12-07 10:21:40 fine: {fine}"]
    righe = _stato_p(tmp_path, [*STAZIONI_DEL_06, *recupero])
    assert _ultimo_giro(righe) == f"ultimo giro 07/12 09:30-10:21: {fine}|"
    assert f"stazioni: {STAZIONI_DEL_MATTINO}" in righe
    ritorno = "0 previsioni calcolate, 0 fallite, 0 non tentate, 0 con ingressi incompleti"
    pomeriggio = [
        r"2026-12-07 13:30:04 giornata P, emissioni alle 00 UTC: configs\h_6h_5g_finale.yaml",
        f"2026-12-07 13:31:10 fine: {ritorno}",
    ]
    righe = _stato_p(tmp_path, [*STAZIONI_DEL_06, *recupero, *pomeriggio])
    assert _ultimo_giro(righe) == f"ultimo giro 07/12 13:30-13:31: {ritorno}|"
    assert f"stazioni (giro del 07/12 09:30): {STAZIONI_DEL_MATTINO}" in righe


def _ora_della_macchina(utc: str) -> str:
    """Ora della macchina ("AAAA-MM-GG hh:mm:ss") all'istante UTC `utc`, come la scrivono il log
    della giornata e l'Utilita' di pianificazione: il fuso del PC, GMT Standard Time, dal
    28/03/2027 e' in ora legale (UTC+1)."""
    istante = datetime.fromisoformat(utc).replace(tzinfo=UTC)
    return f"{istante.astimezone():%Y-%m-%d %H:%M:%S}"


# Ricongelamento del 06/12 (configs/congelamento_p.json): P dal 07/12.
CONGELAMENTO = "2026-12-06T19:35:01+00:00"
INTESTAZIONE = r"giornata P, emissioni alle 00 UTC: configs\h_6h_5g_finale.yaml"


def test_con_l_ora_legale_manca_la_previsione_di_oggi_dalle_11_utc(tmp_path: Path) -> None:
    # Dal 28/03/2027 la macchina e' un'ora avanti: alle 10 UTC il quadro, che guardava l'ora della
    # macchina (le 11), segnalava "manca la previsione di oggi" con la giornata delle 09:30 UTC
    # ancora in corso (il 01/12 un giro delle 09:30 e' finito alle 11:46).
    for modello in ("finale", "base40"):
        (tmp_path / f"2027040700_h_6h_5g_{modello}.json").write_text("{}", encoding="utf-8")
    log = [f"{_ora_della_macchina('2027-04-08 09:30:05')} {INTESTAZIONE}"]
    mancano = [f"manca la previsione di oggi di 5g_{modello}" for modello in ("base40", "finale")]
    for ora, attesi in (("10:00", []), ("10:59", []), ("11:00", mancano)):
        righe = _stato_p(
            tmp_path,
            log,
            adesso=_ora_della_macchina(f"2027-04-08 {ora}:00"),
            congelato=CONGELAMENTO,
            attivita=_ora_della_macchina("2027-04-08 09:30:02"),
            esito=267009,
            processi=GIORNATA_IN_CORSO,
        )
        assert _segnali(righe, "Problemi") == attesi, ora


def test_con_l_ora_legale_il_giorno_di_p_e_quello_utc(tmp_path: Path) -> None:
    # Alle 23:30 UTC la macchina segna gia' le 00:30 del giorno dopo: il quadro contava un giorno di
    # P in piu' e il 30/04, ultimo giorno di P, diceva "P finita" dalle 23 UTC.
    for utc, giorno in (("2027-04-08 23:30:00", 123), ("2027-04-30 23:30:00", 145)):
        righe = _stato_p(tmp_path, [], adesso=_ora_della_macchina(utc), congelato=CONGELAMENTO)
        attesa = f"P al giorno {giorno} di 145 (dal 07/12 al 30/04, congelato il 06/12 19:35 UTC)|"
        assert attesa in righe, utc


def test_con_l_ora_legale_un_giro_conta_nel_suo_giorno_utc(tmp_path: Path) -> None:
    # Ricongelamento il 14/04/2027 alle 21:40 UTC, P dal 15/04: un giro partito alle 23:30 UTC del
    # 14/04 (00:30 del 15/04 per la macchina) resta prova a secco, come l'avvio che lo ha lanciato.
    secco = "3 previsioni calcolate, 0 fallite, 0 non tentate, impronte del congelamento cambiate"
    partenza = _ora_della_macchina("2027-04-14 23:30:05")
    fine = _ora_della_macchina("2027-04-14 23:45:09")
    righe = _stato_p(
        tmp_path,
        [f"{partenza} {INTESTAZIONE}", f"{fine} fine: {secco}"],
        adesso=_ora_della_macchina("2027-04-15 08:00:00"),
        congelato="2027-04-14T21:40:00+00:00",
        attivita=_ora_della_macchina("2027-04-14 23:30:01"),
    )
    assert "P al giorno 1 di 16 (dal 15/04 al 30/04, congelato il 14/04 21:40 UTC)|" in righe
    assert _segnali(righe, "Problemi") == []
    assert _segnali(righe, "Avvisi") == [
        f"giornata di P del {partenza[8:10]}/{partenza[5:7]}: {secco}",
        "ultima giornata di P uscita con 1 (log giornata_p.log)",
    ]


# Code vere di imerg_recente.log e quota_ifs.log del 06/12 sera, col disco sotto i 3 GB.
IMERG_RIFIUTATO = [
    "  2026-12: 1 slot in 0.4 min, errori 4, liberi 3.0 GB",
    "scritti 1, errori 4",
    "  errore 2026-12-06 00:00:00: 10 mezz'ore assenti nel catalogo",
    "  errore 2026-12-06 18:00:00: 12 mezz'ore assenti nel catalogo",
    "Meno di 3.0 GB liberi: download non avviato",
]
QUOTA_FERMA = [
    "analisi archiviate 1522, gia' complete 1521, da scaricare 1; disco libero 1.5 GB",
    "FERMO: disco libero 1.5 GB < 3 GB, fermo prima di 20261206/06z/0h",
]
PERIODICI = r"""
$banco = '@BANCO@'
$stato = Join-Path $banco 'supervisore'
$flagImerg = Join-Path $banco 'imerg_fatto.flag'
Set-Content -LiteralPath $flagImerg -Value ok
foreach ($nome in 'IMERG recente', 'Quota IFS') {
    $flag = Join-Path $stato "$nome.ok"
    Set-Content -LiteralPath $flag -Value ok
    (Get-Item -LiteralPath $flag).LastWriteTime = [datetime]'@SUCCESSO@'
}
foreach ($log in 'imerg_recente.log', 'quota_ifs.log') {
    (Get-Item -LiteralPath (Join-Path $banco $log)).LastWriteTime = [datetime]'2026-12-06 18:06'
}
function Get-Date { [datetime]'@ADESSO@' }
StatoPeriodici @() ([datetime]'@ADESSO@').ToUniversalTime()
"""
ULTIMO = "ultimo 06/12 10:03, prossimo al prossimo giro del supervisore"


def _periodici(
    tmp_path: Path,
    imerg: list[str],
    quota: list[str],
    *,
    successo: str = "2026-12-06 10:03",
    adesso: str = "2026-12-06 18:30",
) -> list[str]:
    """Righe e segnali dei lavori periodici veri del supervisore quando la macchina segna `adesso`
    (StatoPeriodici decide all'istante UTC corrispondente): IMERG e quota riusciti l'ultima volta
    a `successo` (ora della macchina), i log `imerg` e `quota` scritti il 06/12 alle 18:06."""
    banco = tmp_path / "banco"
    (banco / "supervisore").mkdir(parents=True, exist_ok=True)
    for nome, righe in (("imerg_recente.log", imerg), ("quota_ifs.log", quota)):
        (banco / nome).write_text("\n".join(righe) + "\n", encoding="utf-8")
    testo = PERIODICI.replace("@BANCO@", str(banco).replace("'", "''"))
    return _quadro(tmp_path, testo.replace("@SUCCESSO@", successo).replace("@ADESSO@", adesso))


def _lavoro(righe: list[str], nome: str) -> str:
    (riga,) = [riga for riga in righe if riga.startswith(f"{nome} ")]
    return riga


def test_uno_scarico_rifiutato_per_disco_lo_dice(tmp_path: Path) -> None:
    # Prima IMERG mostrava i "4 slot non ancora pubblicati" dell'ultimo scarico riuscito e la quota
    # niente, mentre il supervisore se li vedeva rifiutare per disco a ogni tentativo.
    righe = _periodici(tmp_path, IMERG_RIFIUTATO, QUOTA_FERMA)
    imerg = "rifiutato per disco il 06/12 18:06: meno di 3.0 GB liberi"
    quota = "fermato per disco il 06/12 18:06: 1.5 GB liberi, soglia 3 GB"
    assert _lavoro(righe, "IMERG recente") == f"{'IMERG recente':<15} {ULTIMO}; {imerg}|Yellow"
    assert _lavoro(righe, "Quota IFS") == f"{'Quota IFS':<15} {ULTIMO}; {quota}|Yellow"
    successo = "ultimo successo il 06/12 10:03"
    assert _segnali(righe, "Avvisi") == [
        f"IMERG recente {imerg}, {successo} (log imerg_recente.log)",
        f"Quota IFS {quota}, {successo} (log quota_ifs.log)",
    ]


def test_dopo_un_rifiuto_conta_l_ultimo_scarico(tmp_path: Path) -> None:
    # Un rifiuto seguito da uno scarico riuscito non conta piu': restano gli slot non pubblicati.
    riuscito = [IMERG_RIFIUTATO[-1], *IMERG_RIFIUTATO[:-1]]
    completo = [*QUOTA_FERMA, "completato: scaricate 1, errori 0, ancora da scaricare 0"]
    righe = _periodici(tmp_path, riuscito, completo)
    pubblicati = f"{ULTIMO}, 4 slot non ancora pubblicati"
    assert _lavoro(righe, "IMERG recente") == f"{'IMERG recente':<15} {pubblicati}|"
    assert _lavoro(righe, "Quota IFS") == f"{'Quota IFS':<15} {ULTIMO}|"
    assert _segnali(righe, "Avvisi") == []
    # scarica_imerg.py fermato a meta' per disco scrive "fermo: ..." subito prima di "scritti".
    a_meta = ["fermo: meno di 3.0 GB liberi", "scritti 0, errori 1", *IMERG_RIFIUTATO[2:3]]
    righe = _periodici(tmp_path, a_meta, completo)
    fermato = "fermato per disco il 06/12 18:06: meno di 3.0 GB liberi"
    assert _lavoro(righe, "IMERG recente") == f"{'IMERG recente':<15} {ULTIMO}; {fermato}|Yellow"


def test_con_l_ora_legale_l_eta_dei_flag_e_in_utc(tmp_path: Path) -> None:
    # Il 28/03/2027 alle 01 UTC la macchina passa all'ora legale. Alle 12:15 UTC IMERG e quota,
    # riusciti alle 00:30 UTC, hanno l'ultimo successo di 11 h 45 min fa (l'orologio della
    # macchina, alle 13:15, ne contava 12 h 45 min) e non sono in ritardo (oltre due giri da 6 h);
    # alle 12:45 UTC si'.
    imerg = [IMERG_RIFIUTATO[-1], *IMERG_RIFIUTATO[:-1]]
    quota = [*QUOTA_FERMA, "completato: scaricate 1, errori 0, ancora da scaricare 0"]
    successo = _ora_della_macchina("2027-03-28 00:30:00")
    quando = f"{successo[8:10]}/{successo[5:7]} {successo[11:16]}"
    in_ritardo = [
        f"IMERG recente: ultimo successo il {quando} (log imerg_recente.log)",
        f"Quota IFS: ultimo successo il {quando} (log quota_ifs.log)",
    ]
    for utc, attesi in (("2027-03-28 12:15:00", []), ("2027-03-28 12:45:00", in_ritardo)):
        adesso = _ora_della_macchina(utc)
        righe = _periodici(tmp_path, imerg, quota, successo=successo, adesso=adesso)
        assert _segnali(righe, "Avvisi") == attesi, utc
