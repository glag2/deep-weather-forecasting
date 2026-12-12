from __future__ import annotations

import contextlib

import requests

from dwf.data.download import recupera_con_ripresa, scarica_con_ripresa

CONTENUTO = bytes(range(256)) * 40


class Risposta:
    def __init__(self, dati: bytes, codice: int, cade_dopo: int | None) -> None:
        self.dati, self.status_code, self.cade_dopo = dati, codice, cade_dopo

    def __enter__(self) -> Risposta:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(response=self)  # type: ignore[arg-type]

    def iter_content(self, passo: int):
        for inizio in range(0, len(self.dati), 1000):
            if self.cade_dopo is not None and inizio >= self.cade_dopo:
                raise requests.ConnectionError("connessione caduta")
            yield self.dati[inizio : inizio + 1000]


class Server:
    """Serve CONTENUTO con Range; le prime `cadute` connessioni si chiudono dopo 3000 byte."""

    def __init__(self, cadute: int, range_ammesso: bool = True) -> None:
        self.cadute, self.range_ammesso, self.inizi = cadute, range_ammesso, []

    def get(self, url, headers, stream, timeout):
        inizio = int(headers["Range"].removeprefix("bytes=").rstrip("-"))
        self.inizi.append(inizio)
        cade = 3000 if self.cadute > 0 else None
        self.cadute -= 1
        if not self.range_ammesso:
            return Risposta(CONTENUTO, 200, cade)
        return Risposta(CONTENUTO[inizio:], 206, cade)


def test_una_connessione_caduta_riprende_dal_punto_raggiunto(tmp_path) -> None:
    server = Server(cadute=2)
    parziale = tmp_path / "blocco.grib.partial"
    pause: list[float] = []
    scarica_con_ripresa("https://x/r", len(CONTENUTO), parziale, sessione=server,
                        pausa_s=1.0, dormi=pause.append)
    assert parziale.read_bytes() == CONTENUTO
    assert server.inizi == [0, 3000, 6000]
    assert pause == [1.0, 1.0]
    assert not (tmp_path / "blocco.grib.partial.json").exists()


def test_un_parziale_di_un_altro_risultato_si_butta(tmp_path) -> None:
    parziale = tmp_path / "blocco.grib.partial"
    server = Server(cadute=1)
    with contextlib.suppress(KeyboardInterrupt):
        scarica_con_ripresa("https://x/vecchio", len(CONTENUTO), parziale, sessione=server,
                            dormi=lambda _: (_ for _ in ()).throw(KeyboardInterrupt))
    assert parziale.stat().st_size == 3000
    nuovo = Server(cadute=0)
    scarica_con_ripresa("https://x/nuovo", len(CONTENUTO), parziale, sessione=nuovo)
    assert nuovo.inizi == [0] and parziale.read_bytes() == CONTENUTO


def test_un_server_che_ignora_range_si_riscrive_dall_inizio(tmp_path) -> None:
    server = Server(cadute=1, range_ammesso=False)
    parziale = tmp_path / "blocco.grib.partial"
    scarica_con_ripresa("https://x/r", len(CONTENUTO), parziale, sessione=server,
                        dormi=lambda _: None)
    assert parziale.read_bytes() == CONTENUTO


def test_recupera_usa_il_risultato_del_cds(tmp_path, monkeypatch) -> None:
    chiamate = {}

    class Risultati:
        location, content_length = "https://x/r", 10

    class Cliente:
        def submit_and_wait_on_results(self, collection_id, request):
            chiamate["richiesta"] = (collection_id, request)
            return Risultati()

    class Legacy:
        client = Cliente()

    import dwf.data.download as modulo

    monkeypatch.setattr(
        modulo, "scarica_con_ripresa", lambda *a, **k: chiamate.setdefault("scarica", a)
    )
    recupera_con_ripresa(Legacy(), "era5", {"year": ["2012"]}, tmp_path / "p")
    assert chiamate["richiesta"] == ("era5", {"year": ["2012"]})
    assert chiamate["scarica"] == ("https://x/r", 10, tmp_path / "p")
