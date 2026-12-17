import json
import socket
import sys
from pathlib import Path

import pytest

RADICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADICE / "scripts"))
sys.path.insert(0, str(RADICE / "scripts" / "avvio_rete"))

import dwf_ritmo_rete as ritmo_rete  # noqa: E402
import precedenza_rete  # noqa: E402
from precedenza_rete import (  # noqa: E402
    KB,
    Battito,
    ContaDownload,
    Controllore,
    Parametri,
    contenuto_stato,
    leggi_battiti,
    ripartisci,
)


class Orologio:
    def __init__(self) -> None:
        self.adesso = 100.0
        self.dormite: list[float] = []

    def __call__(self) -> float:
        return self.adesso

    def dormi(self, secondi: float) -> None:
        self.dormite.append(secondi)
        self.adesso += secondi


def scrivi_stato(percorso: Path, contenuto: dict) -> None:
    percorso.write_text(json.dumps(contenuto), encoding="utf-8")


def test_quota_da_stato_scaduto_o_libero_non_limita():
    quota = ritmo_rete.quota_da_stato
    assert quota({"istante": 0, "totale": 10, "predefinita": 5}, 1, 100) is None
    assert quota({"istante": 99, "totale": None}, 1, 100) is None
    assert quota({"istante": 99, "totale": 10, "quote": {"1": 7}}, 1, 100) == 7
    assert quota({"istante": 99, "totale": 10, "quote": {}, "predefinita": 3}, 2, 100) == 3
    assert quota({"istante": 99, "totale": 10, "quote": {"1": 0}}, 1, 100) is None


def test_ritmo_rispetta_la_quota_e_scrive_il_battito(tmp_path):
    stato = tmp_path / "stato.json"
    scrivi_stato(stato, {"istante": 1000.0, "totale": 100 * KB, "quote": {"7": 100 * KB}})
    orologio = Orologio()
    ritmo = ritmo_rete.Ritmo(stato, pid=7, orologio=orologio, orologio_muro=lambda: 1000.0,
                             dormi=orologio.dormi)
    inizio = orologio.adesso
    for _ in range(20):
        ritmo.consuma(10 * KB)
    # 200 KB a 100 KB/s: circa 2 s, meno il piccolo credito iniziale.
    trascorso = orologio.adesso - inizio
    assert 2.0 - ritmo_rete.RAFFICA_S - 0.11 <= trascorso <= 2.0
    battito = json.loads(ritmo_rete.file_battito(stato, 7).read_text(encoding="utf-8"))
    assert battito["pid"] == 7 and battito["byte_al_secondo"] > 0
    assert 0 < battito["byte_totali"] <= 200 * KB


def test_ritmo_senza_stato_o_con_stato_scaduto_non_attende(tmp_path):
    stato = tmp_path / "stato.json"
    orologio = Orologio()
    ritmo = ritmo_rete.Ritmo(stato, pid=7, orologio=orologio, orologio_muro=lambda: 1000.0,
                             dormi=orologio.dormi)
    ritmo.consuma(10 * 1024 * KB)
    scrivi_stato(stato, {"istante": 900.0, "totale": KB, "quote": {"7": KB}})
    orologio.adesso += 1
    ritmo.consuma(10 * 1024 * KB)
    assert orologio.dormite == [] and ritmo.quota is None


def test_ritmo_non_ferma_mai_e_segue_la_nuova_quota(tmp_path):
    stato = tmp_path / "stato.json"
    scrivi_stato(stato, {"istante": 1000.0, "totale": 10 * KB, "quote": {"7": 10 * KB}})
    orologio = Orologio()
    ritmo = ritmo_rete.Ritmo(stato, pid=7, orologio=orologio, orologio_muro=lambda: 1000.0,
                             dormi=orologio.dormi)
    ritmo.consuma(KB)
    assert ritmo.quota == 10 * KB
    scrivi_stato(stato, {"istante": 1000.0, "totale": None, "quote": {}})
    orologio.adesso += 1
    ritmo.consuma(KB)
    assert ritmo.quota is None


def test_avvolgi_misura_e_ignora_il_loopback(monkeypatch):
    consumati: list[int] = []

    class RitmoFinto:
        def consuma(self, byte):
            consumati.append(byte)

    sinistra, destra = socket.socketpair()
    try:
        ricevi = ritmo_rete._avvolgi(socket.socket.recv, RitmoFinto(), len)
        sinistra.sendall(b"abc")
        assert ricevi(destra, 10) == b"abc"
        assert consumati == []
        monkeypatch.setattr(ritmo_rete, "_da_controllare", lambda sock: True)
        sinistra.sendall(b"defg")
        assert ricevi(destra, 10) == b"defg"
        assert consumati == [4]
    finally:
        sinistra.close()
        destra.close()


def test_installa_da_ambiente_inerte_senza_variabile(monkeypatch):
    monkeypatch.delenv(ritmo_rete.VARIABILE, raising=False)
    assert ritmo_rete.installa_da_ambiente() is None


def test_controllore_libero_se_c_e_solo_python():
    controllore = Controllore()
    for istante in range(10):
        # Solo download Python piu' le intestazioni: nessun traffico prioritario.
        assert controllore.passo(float(istante), 2000 * KB * 1.05, 2000 * KB, 5.0) is None
        assert controllore.passo(istante + 0.5, 3000 * KB * 1.08, 3000 * KB, 5.0) is None


def test_controllore_ignora_lo_sfasamento_dei_battiti():
    controllore = Controllore()
    for indice in range(40):
        # Linea e battiti sfasati: lo scarto cambia segno a ogni campione e in media e' nullo.
        totale = 2100 * KB + (500 * KB if indice % 2 else -500 * KB)
        assert controllore.passo(indice * 0.5, totale, 2000 * KB, 5.0) is None


def test_controllore_cede_subito_poi_cala_e_risale():
    parametri = Parametri()
    controllore = Controllore(parametri)
    controllore.passo(0.0, 2100 * KB, 2000 * KB, 5.0)
    iniziale = controllore.passo(0.5, 2600 * KB, 2000 * KB, 5.0)
    assert iniziale == pytest.approx(1000 * KB)
    # Un picco isolato non conta; due campioni alti di fila si': x0,7, al massimo uno al secondo.
    prima = controllore.passo(1.0, 2600 * KB, 700 * KB, 200.0)
    assert prima >= iniziale
    calato = controllore.passo(1.5, 2600 * KB, 700 * KB, 200.0)
    assert calato == pytest.approx(prima * 0.7)
    assert controllore.passo(2.0, 2600 * KB, 700 * KB, 200.0) == pytest.approx(calato)
    # Coda vuota (due campioni bassi): risale a piccoli passi.
    controllore.passo(2.5, 2600 * KB, 700 * KB, 5.0)
    risalito = controllore.passo(3.0, 2600 * KB, 700 * KB, 5.0)
    assert risalito > calato


def test_controllore_non_scende_sotto_il_minimo_e_si_libera_dopo_il_riposo():
    parametri = Parametri(minimo_totale=64 * KB)
    controllore = Controllore(parametri)
    controllore.passo(0.0, 100 * KB, 100 * KB, 5.0)
    istante = 0.0
    for _ in range(60):
        istante += 1.0
        budget = controllore.passo(istante, 600 * KB, 100 * KB, 500.0)
        assert budget >= 64 * KB
    assert budget == pytest.approx(64 * KB)
    for _ in range(int(parametri.riposo_s) + 10):
        istante += 1.0
        budget = controllore.passo(istante, 600 * KB * 1.05, 600 * KB, 5.0)
    assert budget is None


def test_due_ping_persi_valgono_come_coda_piena():
    controllore = Controllore()
    controllore.ritardo_coda(0.0, 5.0)
    assert controllore.ritardo_coda(0.5, None) is None
    assert controllore.ritardo_coda(1.0, None) == float("inf")


def test_ripartisci_somma_al_totale_e_premia_chi_corre():
    quote = ripartisci(1000.0, {1: 10.0, 2: 500.0, 3: 900.0}, minimo=8.0)
    assert sum(quote.values()) == pytest.approx(1000.0)
    assert quote[1] < quote[2] <= quote[3]
    assert ripartisci(10.0, {1: 0.0, 2: 0.0, 3: 0.0}, minimo=8.0) == {1: 8.0, 2: 8.0, 3: 8.0}
    assert ripartisci(100.0, {}, minimo=8.0) == {}


def test_leggi_battiti_tiene_i_vivi_e_pulisce_gli_orfani(tmp_path):
    for pid, eta in ((1, 1.0), (2, 10.0), (3, 120.0)):
        scrivi_stato(tmp_path / f"battito_{pid}.json", {
            "pid": pid, "istante": 1000.0 - eta, "byte_al_secondo": 5.0, "byte_totali": 70})
    (tmp_path / "battito_rotto.json").write_text("{", encoding="utf-8")
    assert leggi_battiti(tmp_path, 1000.0) == {1: Battito(5.0, 70)}
    assert not (tmp_path / "battito_3.json").exists()
    assert (tmp_path / "battito_2.json").exists()


def test_conta_download_somma_solo_i_byte_nuovi():
    conta = ContaDownload()
    assert conta.nuovi_byte({1: Battito(0.0, 100), 2: Battito(0.0, 50)}) == 0
    assert conta.nuovi_byte({1: Battito(0.0, 400), 2: Battito(0.0, 50), 3: Battito(0.0, 9)}) == 300
    # Un processo sparito e poi ricomparso (pid riusato) riparte da zero senza valori negativi.
    assert conta.nuovi_byte({1: Battito(0.0, 450)}) == 50
    assert conta.nuovi_byte({1: Battito(0.0, 450), 2: Battito(0.0, 10)}) == 0
    assert conta.nuovi_byte({1: Battito(0.0, 10), 2: Battito(0.0, 30)}) == 20


def test_contenuto_stato_libero_e_limitato():
    parametri = Parametri()
    assert contenuto_stato(None, {1: 5.0}, parametri, 1.0)["totale"] is None
    stato = contenuto_stato(300 * KB, {1: 100 * KB, 2: 100 * KB}, parametri, 1.0)
    assert sum(stato["quote"].values()) == pytest.approx(300 * KB)
    assert stato["predefinita"] == parametri.minimo_processo
    assert ritmo_rete.quota_da_stato(stato, 1, 1.0) == pytest.approx(150 * KB)


def test_opzioni_non_valide(capsys):
    with pytest.raises(SystemExit):
        precedenza_rete.principale(["--intervallo", "0"])


def test_la_scrittura_dello_stato_regge_il_file_aperto_da_un_lettore(tmp_path, monkeypatch) -> None:
    # Su Windows os.replace da' accesso negato mentre un altro processo legge il file: 11/12 il
    # controllore si e' fermato cosi'. Si riprova; se dura si rinuncia senza eccezioni.
    percorso = tmp_path / "stato.json"
    vero_replace = ritmo_rete.os.replace
    rifiuti = {"n": 2}

    def replace_conteso(sorgente, destinazione):
        if rifiuti["n"] > 0:
            rifiuti["n"] -= 1
            raise PermissionError(5, "Accesso negato")
        vero_replace(sorgente, destinazione)

    monkeypatch.setattr(ritmo_rete.os, "replace", replace_conteso)
    assert ritmo_rete.scrivi_json_atomico(percorso, {"a": 1}, dormi=lambda _s: None)
    assert json.loads(percorso.read_text(encoding="utf-8")) == {"a": 1}
    rifiuti["n"] = 99
    assert not ritmo_rete.scrivi_json_atomico(
        percorso, {"a": 2}, tentativi=3, dormi=lambda _s: None
    )
    assert json.loads(percorso.read_text(encoding="utf-8")) == {"a": 1}
    assert list(tmp_path.glob("*.tmp")) == []


def test_configura_log_ruota_il_file_oltre_il_limite(tmp_path) -> None:
    percorso = tmp_path / "precedenza.log"
    registro = precedenza_rete.configura_log(percorso, byte_massimi=120, copie=2)
    try:
        for indice in range(20):
            registro.info("riga di prova numero %02d con testo sufficiente", indice)
    finally:
        for gestore in list(registro.handlers):
            registro.removeHandler(gestore)
            gestore.close()
    assert percorso.exists()
    assert (tmp_path / "precedenza.log.1").exists()
    assert (tmp_path / "precedenza.log.2").exists()
    assert not (tmp_path / "precedenza.log.3").exists()
