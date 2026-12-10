"""Copertura nevosa da satellite: aggregazione CMG -> reticolo di H e lettura dei granuli VIIRS."""

from __future__ import annotations

import io

import h5py
import numpy as np
import pytest
import requests

from dwf.data import neve_satellite
from dwf.data.neve_satellite import (
    CAMPI_VIIRS,
    SCALA_ETA_GIORNI,
    ClienteNsidc,
    NeveSatelliteError,
    aggrega_su_h,
    leggi_cmg,
    ultimo_sereno,
)


def _cmg(valore_neve: int = 0, valore_sereno: int = 100) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.full((3600, 7200), valore_neve, dtype=np.uint8),
        np.full((3600, 7200), valore_sereno, dtype=np.uint8),
    )


def _pixel(lat: float, lon: float) -> tuple[int, int]:
    return int((90.0 - lat) / 0.05), int((lon + 180.0) / 0.05)


def test_cella_uniforme_da_la_stessa_frazione() -> None:
    neve, sereno = _cmg(40, 75)
    frazione_neve, frazione_sereno = aggrega_su_h(neve, sereno, np.array([46.5]), np.array([12.5]))
    assert frazione_neve[0, 0] == pytest.approx(0.40)
    assert frazione_sereno[0, 0] == pytest.approx(0.75)


def test_i_pixel_di_bordo_pesano_meta() -> None:
    neve, sereno = _cmg(0)
    riga, colonna = _pixel(46.5 + 0.125, 12.5 - 0.125)
    # Riga nord della finestra (peso 0,5 sul lato): 6 pixel con neve 100.
    neve[riga, colonna : colonna + 6] = 100
    frazione_neve, _ = aggrega_su_h(neve, sereno, np.array([46.5]), np.array([12.5]))
    pesi_riga = 0.5 * np.array([0.5, 1, 1, 1, 1, 0.5]).sum()
    assert frazione_neve[0, 0] == pytest.approx(pesi_riga / 25.0)


def test_acqua_e_notte_escluse_dalla_neve() -> None:
    neve, sereno = _cmg(239, 0)
    frazione_neve, frazione_sereno = aggrega_su_h(neve, sereno, np.array([46.5]), np.array([12.5]))
    assert np.isnan(frazione_neve[0, 0])
    assert frazione_sereno[0, 0] == 0.0


def test_reticolo_fuori_griglia_rifiutato() -> None:
    neve, sereno = _cmg()
    with pytest.raises(NeveSatelliteError):
        aggrega_su_h(neve, sereno, np.array([89.99]), np.array([12.5]))


def test_legge_un_granulo_viirs() -> None:
    neve, sereno = _cmg(12, 34)
    contenuto = io.BytesIO()
    with h5py.File(contenuto, "w") as file:
        file.create_dataset(f"{CAMPI_VIIRS}/Snow_Cover", data=neve)
        file.create_dataset(f"{CAMPI_VIIRS}/Clear_Index", data=sereno)
    letta_neve, letto_sereno = leggi_cmg(contenuto.getvalue(), "VNP10C1")
    assert letta_neve[100, 100] == 12 and letto_sereno[100, 100] == 34


def test_redirect_verso_host_non_ammesso_rifiutato(monkeypatch) -> None:
    class Risposta:
        status_code = 302

        def __init__(self) -> None:
            self.headers = {"Location": "https://esempio.invalid/file.h5"}

        def close(self) -> None:
            pass

    cliente = ClienteNsidc("utente", "segreto")
    monkeypatch.setattr(cliente._sessione, "get", lambda *a, **k: Risposta())
    with pytest.raises(NeveSatelliteError, match="non ammesso"):
        cliente._segui("https://data.nsidc.earthdatacloud.nasa.gov/x.h5")


def test_download_a_goccia_interrotto(monkeypatch) -> None:
    class Grezza:
        def read1(self, amt: int, decode_content: bool) -> bytes:
            return b"x"

    class Risposta:
        chiusa = False
        raw = Grezza()

        def close(self) -> None:
            self.chiusa = True

    istanti = iter(range(0, 10_000, 100))
    monkeypatch.setattr(neve_satellite.time, "monotonic", lambda: next(istanti))
    risposta = Risposta()
    with pytest.raises(requests.Timeout):
        ClienteNsidc._contenuto_entro(risposta)
    assert risposta.chiusa


def test_ultimo_sereno_prende_il_giorno_utile_piu_recente() -> None:
    # Tre giorni, una cella: sereno il primo, nuvoloso il secondo, mancante il terzo.
    neve = np.array([0.6, 0.1, np.nan], dtype=np.float32).reshape(3, 1, 1)
    sereno = np.array([0.8, 0.2, np.nan], dtype=np.float32).reshape(3, 1, 1)
    canali = ultimo_sereno(neve, sereno, np.ones((1, 1), dtype=np.float32), ritardo=2)
    assert canali.shape == (2, 1, 1)
    assert canali[0, 0, 0] == pytest.approx(0.75)
    assert canali[1, 0, 0] == pytest.approx((2 + 2) / SCALA_ETA_GIORNI)


def test_ultimo_sereno_senza_giorni_utili_e_su_poca_terra() -> None:
    neve = np.full((4, 1, 2), 0.3, dtype=np.float32)
    sereno = np.full((4, 1, 2), 0.9, dtype=np.float32)
    sereno[:, 0, 0] = 0.1
    canali = ultimo_sereno(neve, sereno, np.array([[1.0, 0.05]], dtype=np.float32), ritardo=1)
    assert np.all(canali[0] == 0.0) and np.all(canali[1] == 1.0)


def test_ultimo_sereno_corregge_le_celle_di_costa() -> None:
    # Meta' cella e' mare: tutta la terra e' serena (sereno 0,5) e per meta' innevata.
    neve = np.full((1, 1, 1), 0.5, dtype=np.float32)
    sereno = np.full((1, 1, 1), 0.5, dtype=np.float32)
    canali = ultimo_sereno(neve, sereno, np.full((1, 1), 0.5, dtype=np.float32), ritardo=1)
    assert canali[0, 0, 0] == pytest.approx(0.5)


def test_un_download_che_arriva_a_goccia_si_interrompe_alla_scadenza(monkeypatch):
    import http.server
    import threading
    import time

    class Goccia(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", "1000000")
            self.end_headers()
            try:
                for _ in range(100):
                    self.wfile.write(b"x")
                    self.wfile.flush()
                    time.sleep(0.1)
            except OSError:
                pass

        def log_message(self, *argomenti):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Goccia)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(neve_satellite, "DURATA_MAX_S", 1)
    try:
        risposta = requests.get(f"http://127.0.0.1:{server.server_port}/", stream=True, timeout=30)
        partenza = time.monotonic()
        with pytest.raises(requests.Timeout):
            ClienteNsidc._contenuto_entro(risposta)
        assert time.monotonic() - partenza < 5
    finally:
        server.shutdown()
