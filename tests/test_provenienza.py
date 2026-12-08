"""Tracciatura di cio' che ha prodotto un checkpoint, e guardia contro la sovrascrittura.

Il difetto che questi test proteggono: cinque bracci sperimentali che scrivono cinque
`metrics.parquet` indistinguibili, e una guardia che confrontava solo l'architettura mentre
tutti i bracci usano `global`.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dwf.config import Config
from dwf.persistence import METADATA_NAME
from dwf.provenienza import (
    CHIAVE_PROVENIENZA,
    impronta_configurazione,
    provenienza,
    riassunto_provenienza,
)
from dwf.train import TrainingError, check_destination_free

RADICE = Path(__file__).resolve().parents[1]


@pytest.fixture
def config() -> Config:
    return Config.load(RADICE / "configs" / "esteso.yaml", project_root=RADICE)


class TestImpronta:
    def test_la_stessa_configurazione_da_la_stessa_impronta(self, config: Config) -> None:
        assert impronta_configurazione(config) == impronta_configurazione(config)

    def test_un_peso_diverso_cambia_l_impronta(self, config: Config) -> None:
        altra = config.model_copy(
            update={
                "training": config.training.model_copy(
                    update={
                        "loss_weights": config.training.loss_weights.model_copy(
                            update={"snow_fraction": 2.0}
                        )
                    }
                )
            }
        )
        assert impronta_configurazione(altra) != impronta_configurazione(config)

    def test_un_peso_per_bersaglio_diverso_cambia_l_impronta(self, config: Config) -> None:
        """Il caso che conta per il braccio su vento e pressione."""
        altra = config.model_copy(
            update={
                "training": config.training.model_copy(
                    update={
                        "loss_weights": config.training.loss_weights.model_copy(
                            update={"gaussian_per_target": {"t2m": 0.5}}
                        )
                    }
                )
            }
        )
        assert impronta_configurazione(altra) != impronta_configurazione(config)

    def test_la_radice_del_progetto_non_entra_nell_impronta(self, config: Config) -> None:
        """Altrimenti la stessa configurazione darebbe impronte diverse su due computer."""
        altrove = config.model_copy(update={"project_root": Path("/altro/percorso")})
        assert impronta_configurazione(altrove) == impronta_configurazione(config)

    def test_l_aumento_con_le_differenze_ifs_entra_solo_se_acceso(self, config: Config) -> None:
        """Le corse addestrate prima dell'opzione devono conservare la loro impronta."""

        def con_addestramento(**campi: object) -> Config:
            return config.model_copy(
                update={"training": config.training.model_copy(update=campi)}
            )

        impronta = impronta_configurazione(config)
        spento = con_addestramento(differenze_ifs_store="altro.zarr")
        assert impronta_configurazione(spento) == impronta
        acceso = con_addestramento(aumento_differenze_ifs=True)
        assert impronta_configurazione(acceso) != impronta
        altro_store = con_addestramento(
            aumento_differenze_ifs=True, differenze_ifs_store="altro.zarr"
        )
        assert impronta_configurazione(altro_store) != impronta_configurazione(acceso)

    def test_la_stagione_delle_differenze_ifs_entra_solo_se_attiva(self, config: Config) -> None:
        """Sigma 0 (estrazione uniforme) o aumento spento: impronte di prima."""
        from dwf.provenienza import _configurazione_canonica

        def con_addestramento(**campi: object) -> Config:
            return config.model_copy(
                update={"training": config.training.model_copy(update=campi)}
            )

        acceso = con_addestramento(aumento_differenze_ifs=True)
        assert acceso.training.differenze_ifs_stagione_giorni == 0.0
        assert "differenze_ifs_stagione_giorni" not in _configurazione_canonica(acceso)["training"]
        spento = con_addestramento(differenze_ifs_stagione_giorni=30.0)
        assert impronta_configurazione(spento) == impronta_configurazione(config)
        stagione = con_addestramento(
            aumento_differenze_ifs=True, differenze_ifs_stagione_giorni=30.0
        )
        assert impronta_configurazione(stagione) != impronta_configurazione(acceso)
        altra = con_addestramento(aumento_differenze_ifs=True, differenze_ifs_stagione_giorni=45.0)
        assert impronta_configurazione(altra) != impronta_configurazione(stagione)

    def test_l_ancora_dei_soli_ingressi_entra_solo_se_accesa(self, config: Config) -> None:
        """Le corse addestrate prima dell'opzione devono conservare la loro impronta."""
        from dwf.provenienza import _configurazione_canonica

        def con_ancora(acceso: bool) -> Config:
            return config.model_copy(
                update={"model": config.model.model_copy(update={"ancora_solo_ingressi": acceso})}
            )

        assert "ancora_solo_ingressi" not in _configurazione_canonica(con_ancora(False))["model"]
        assert impronta_configurazione(con_ancora(False)) == impronta_configurazione(config)
        assert impronta_configurazione(con_ancora(True)) != impronta_configurazione(config)

    def test_l_impronta_e_un_sha256(self, config: Config) -> None:
        impronta = impronta_configurazione(config)
        assert len(impronta) == 64
        assert set(impronta) <= set("0123456789abcdef")


class TestContenuto:
    def test_registra_i_pesi_della_perdita(self, config: Config) -> None:
        """La domanda a cui questo blocco deve saper rispondere."""
        pesi = provenienza(config)["addestramento"]["loss_weights"]
        for nome in ("gaussian", "gaussian_per_target", "precip_occurrence", "snow_fraction",
                     "gradient", "tendency", "water_budget", "elevation_bias"):
            assert nome in pesi, nome

    def test_registra_il_seme_e_la_regolarizzazione(self, config: Config) -> None:
        addestramento = provenienza(config)["addestramento"]
        for nome in ("seed", "ema_decay", "input_noise_std", "weight_decay"):
            assert nome in addestramento, nome

    def test_registra_i_bersagli(self, config: Config) -> None:
        nomi = [b["name"] for b in provenienza(config)["bersagli"]]
        assert nomi == [b.name for b in config.targets]

    def test_registra_la_cartella_dichiarata(self, config: Config) -> None:
        assert provenienza(config)["cartella_dei_modelli"] == config.paths.models_subdir

    def test_e_serializzabile_in_json(self, config: Config) -> None:
        """Finisce dentro metadata.json: un oggetto non serializzabile romperebbe il salvataggio
        dopo ore di calcolo, cioe' nel momento peggiore."""
        assert json.loads(json.dumps(provenienza(config))) is not None

    def test_registra_il_momento_e_l_ambiente(self, config: Config) -> None:
        blocco = provenienza(config)
        assert blocco["salvata_il"].startswith("20")
        assert blocco["ambiente"]["python"]


class TestGuardia:
    def _scrivi(self, cartella: Path, architettura: str, blocco: object) -> None:
        cartella.mkdir(parents=True, exist_ok=True)
        metadati: dict[str, object] = {"architecture": architettura}
        if blocco is not None:
            metadati[CHIAVE_PROVENIENZA] = blocco
        (cartella / METADATA_NAME).write_text(json.dumps(metadati), encoding="utf-8")

    def test_una_cartella_vuota_e_libera(self, tmp_path: Path) -> None:
        check_destination_free(tmp_path, "global", "abc")

    def test_la_stessa_impronta_puo_sovrascrivere(self, tmp_path: Path) -> None:
        """Ripetere la stessa corsa e' lecito: e' cio' che serve per riprendere o rifare."""
        self._scrivi(tmp_path, "global", {"impronta_configurazione": "abc"})
        check_destination_free(tmp_path, "global", "abc")

    def test_un_impronta_diversa_ferma_la_corsa(self, tmp_path: Path) -> None:
        """Il caso che prima passava: stessa architettura, esperimento diverso."""
        self._scrivi(tmp_path, "global", {"impronta_configurazione": "altra"})
        with pytest.raises(TrainingError, match="configurazione diversa"):
            check_destination_free(tmp_path, "global", "abc")

    def test_un_checkpoint_senza_provenienza_ferma_la_corsa(self, tmp_path: Path) -> None:
        self._scrivi(tmp_path, "global", None)
        with pytest.raises(TrainingError, match="senza provenienza"):
            check_destination_free(tmp_path, "global", "abc")

    def test_senza_impronta_il_comportamento_resta_quello_di_prima(self, tmp_path: Path) -> None:
        """Compatibilita': i chiamanti che non passano l'impronta non cambiano condotta."""
        self._scrivi(tmp_path, "global", None)
        check_destination_free(tmp_path, "global")

    def test_un_metadata_troncato_ferma_la_corsa(self, tmp_path: Path) -> None:
        """Prima qui la guardia lasciava passare, ed e' il caso peggiore in cui cedere.

        Un `metadata.json` troncato e' proprio cio' che produce un arresto durante la
        scrittura, quindi accanto ci possono essere pesi costati ore.
        """
        (tmp_path / METADATA_NAME).write_text('{"architecture": "glo', encoding="utf-8")
        with pytest.raises(TrainingError, match="illeggibile"):
            check_destination_free(tmp_path, "global", "abc")

    def test_un_metadata_troncato_ferma_anche_senza_impronta(self, tmp_path: Path) -> None:
        """Il rifiuto non deve dipendere dal fatto che il chiamante passi l'impronta."""
        (tmp_path / METADATA_NAME).write_text("non json", encoding="utf-8")
        with pytest.raises(TrainingError, match="illeggibile"):
            check_destination_free(tmp_path, "global")

    def test_l_architettura_diversa_ferma_ancora_la_corsa(self, tmp_path: Path) -> None:
        self._scrivi(tmp_path, "unet", {"impronta_configurazione": "abc"})
        with pytest.raises(TrainingError, match="architettura"):
            check_destination_free(tmp_path, "global", "abc")


class TestRiassunto:
    def test_dichiara_l_assenza_invece_di_tacere(self) -> None:
        righe = riassunto_provenienza({"architecture": "global"})
        assert any("non registrata" in r for r in righe)

    def test_mostra_i_pesi_compresi_gli_zeri(self, config: Config) -> None:
        """Sapere che un termine era spento distingue un braccio dall'altro."""
        righe = riassunto_provenienza({CHIAVE_PROVENIENZA: provenienza(config)})
        testo = "\n".join(righe)
        assert "gradient" in testo
        assert "seed" in testo
