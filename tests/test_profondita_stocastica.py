"""Profondita' stocastica e LayerScale sui rami residui del nucleo globale.

Le due tecniche esistono per lo stesso motivo: circa 320 giorni indipendenti contro due
milioni di parametri. La proprieta' non negoziabile verificata qui e' che entrambe siano
**spente per default in modo esatto**, cioe' che la rete costruita senza i nuovi campi e
quella costruita con i valori predefiniti producano gli stessi bit. Se cosi' non fosse,
qualunque confronto con le corse gia' fatte sarebbe invalidato senza accorgersene.

La seconda proprieta' verificata e' che il ramo scartato non venga calcolato: e' cio' che
rende la tecnica conveniente con lotto 1, dove una maschera moltiplicativa costerebbe
tanto quanto il ramo intero.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from dwf.config import Config
from dwf.models.global_network import GlobalBlock, GlobalContextNet, GlobalNetworkSpec
from dwf.models.heads import OutputLayout

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


@pytest.fixture
def layout(tmp_path: Path) -> OutputLayout:
    config = Config.load(CONFIG_PATH, project_root=tmp_path)
    return OutputLayout.from_targets(config.targets, config.windows.output_slots)


def _rete(layout: OutputLayout, **scarti: object) -> GlobalContextNet:
    parametri: dict[str, object] = {
        "in_channels": 6,
        "base_channels": 8,
        "patch": 4,
        "embed_channels": 16,
        "blocks": 2,
        "heads": 2,
    }
    parametri.update(scarti)
    return GlobalContextNet(GlobalNetworkSpec(**parametri), layout)


def _uscita(rete: GlobalContextNet, seme: int = 0) -> torch.Tensor:
    torch.manual_seed(seme)
    ingresso = torch.randn(1, 6, 16, 16)
    with torch.no_grad():
        return rete(ingresso)


class TestSpentoPerDefault:
    """Il punto di partenza deve restare identico a prima dell'aggiunta."""

    def test_i_valori_predefiniti_sono_zero(self) -> None:
        spec = GlobalNetworkSpec(in_channels=6)
        assert spec.drop_path == 0.0
        assert spec.layer_scale_init == 0.0

    @pytest.mark.parametrize(
        "espliciti",
        [{}, {"drop_path": 0.0}, {"layer_scale_init": 0.0}],
        ids=["assenti", "drop_path_nullo", "layer_scale_nullo"],
    )
    def test_l_uscita_e_identica_bit_per_bit(
        self, layout: OutputLayout, espliciti: dict[str, object]
    ) -> None:
        torch.manual_seed(11)
        riferimento = _rete(layout)
        torch.manual_seed(11)
        confronto = _rete(layout, **espliciti)

        # I pesi finali sono azzerati alla costruzione, quindi l'uscita sarebbe identica
        # per costruzione: si sposta il confronto sui token, dove i rami residui contano.
        torch.manual_seed(3)
        for parametro in riferimento.parameters():
            parametro.data.normal_(std=0.1)
        confronto.load_state_dict(riferimento.state_dict())

        riferimento.eval()
        confronto.eval()
        assert torch.equal(_uscita(riferimento), _uscita(confronto))

    def test_i_nuovi_campi_sono_validati(self) -> None:
        with pytest.raises(ValueError, match="drop_path"):
            GlobalNetworkSpec(in_channels=6, drop_path=1.0)
        with pytest.raises(ValueError, match="drop_path"):
            GlobalNetworkSpec(in_channels=6, drop_path=-0.1)
        with pytest.raises(ValueError, match="layer_scale_init"):
            GlobalNetworkSpec(in_channels=6, layer_scale_init=-1e-4)


class TestValutazione:
    """In valutazione la profondita' stocastica non deve esistere affatto."""

    def test_l_uscita_non_dipende_dal_seme(self, layout: OutputLayout) -> None:
        rete = _rete(layout, drop_path=0.5)
        torch.manual_seed(5)
        for parametro in rete.parameters():
            parametro.data.normal_(std=0.1)
        rete.eval()

        torch.manual_seed(101)
        prima = _uscita(rete, seme=7)
        torch.manual_seed(999)
        seconda = _uscita(rete, seme=7)
        assert torch.equal(prima, seconda)


class TestAddestramento:
    def test_due_passate_differiscono(self, layout: OutputLayout) -> None:
        rete = _rete(layout, drop_path=0.5)
        torch.manual_seed(5)
        for parametro in rete.parameters():
            parametro.data.normal_(std=0.1)
        rete.train()

        ingresso = torch.randn(1, 6, 16, 16)
        uscite = []
        for seme in range(12):
            torch.manual_seed(seme)
            with torch.no_grad():
                uscite.append(rete(ingresso))
        assert any(not torch.equal(uscite[0], altra) for altra in uscite[1:]), (
            "con p=0,5 e 12 estrazioni tutte le passate sono uguali: il ramo non viene "
            "mai scartato"
        )

    def test_il_valore_atteso_e_preservato(self) -> None:
        """La riscalatura per 1/(1-p) e' cio' che rende confrontabili train e eval.

        Si lavora su un singolo blocco e non sulla rete intera perche' qui la quantita'
        misurata e' esattamente la media del residuo, senza gli strati che la mescolano.
        """
        torch.manual_seed(0)
        blocco = GlobalBlock(16, 2, 2.0, 0.0, drop_path=0.25)
        for parametro in blocco.parameters():
            parametro.data.normal_(std=0.2)
        ingresso = torch.randn(1, 16, 8, 8)

        blocco.eval()
        with torch.no_grad():
            atteso = blocco(ingresso)

        blocco.train()
        somma = torch.zeros_like(atteso)
        passate = 400
        for seme in range(passate):
            torch.manual_seed(seme)
            with torch.no_grad():
                somma += blocco(ingresso)
        media = somma / passate

        scarto = (media - atteso).abs().mean().item()
        scala = atteso.abs().mean().item()
        assert scarto < 0.1 * scala, (
            f"la media su {passate} passate dista {scarto:.4f} dall'uscita in "
            f"valutazione, contro una scala di {scala:.4f}"
        )

    def test_il_ramo_scartato_non_viene_calcolato(self) -> None:
        """Il senso della tecnica qui e' il risparmio, non solo la regolarizzazione.

        Con lotto 1 un ramo scartato deve saltare la chiamata al sottomodulo: si conta
        quante volte il percorso denso viene eseguito, che con p alto deve essere
        molto meno del numero di passate.
        """
        torch.manual_seed(0)
        blocco = GlobalBlock(16, 2, 2.0, 0.0, drop_path=0.9)
        blocco.train()
        chiamate = 0

        def conta(*_argomenti: object) -> None:
            nonlocal chiamate
            chiamate += 1

        blocco.dense.register_forward_pre_hook(lambda *argomenti: conta())
        ingresso = torch.randn(1, 16, 8, 8)
        passate = 60
        for seme in range(passate):
            torch.manual_seed(seme)
            with torch.no_grad():
                blocco(ingresso)

        assert chiamate < passate // 2, (
            f"il ramo denso e' stato calcolato {chiamate} volte su {passate} con p=0,9: "
            "l'implementazione sta usando una maschera moltiplicativa"
        )

    def test_con_lotto_maggiore_di_uno_la_maschera_e_per_campione(self) -> None:
        """Il caso generale deve restare corretto anche senza la scorciatoia."""
        torch.manual_seed(0)
        blocco = GlobalBlock(8, 2, 2.0, 0.0, drop_path=0.5)
        for parametro in blocco.parameters():
            parametro.data.normal_(std=0.2)
        blocco.train()

        ingresso = torch.randn(1, 8, 4, 4).repeat(6, 1, 1, 1)
        differenti = False
        for seme in range(20):
            torch.manual_seed(seme)
            with torch.no_grad():
                uscita = blocco(ingresso)
            if not torch.allclose(uscita[0], uscita[1], atol=1e-6):
                differenti = True
                break
        assert differenti, (
            "campioni identici in un lotto danno sempre la stessa uscita: la maschera "
            "non e' per campione"
        )


class TestConteggioParametri:
    def test_drop_path_non_aggiunge_parametri(self, layout: OutputLayout) -> None:
        senza = _rete(layout)
        con = _rete(layout, drop_path=0.1)
        assert con.n_parameters == senza.n_parameters

    def test_layer_scale_aggiunge_due_vettori_per_blocco(
        self, layout: OutputLayout
    ) -> None:
        canali, blocchi = 16, 3
        senza = _rete(layout, embed_channels=canali, blocks=blocchi)
        con = _rete(
            layout, embed_channels=canali, blocks=blocchi, layer_scale_init=1e-4
        )
        assert con.n_parameters - senza.n_parameters == 2 * canali * blocchi

    def test_layer_scale_conta_anche_i_blocchi_compressi(
        self, layout: OutputLayout
    ) -> None:
        canali, blocchi, compressi = 16, 2, 2
        comuni = {
            "embed_channels": canali,
            "blocks": blocchi,
            "hca_pool": 2,
            "hca_blocks": compressi,
        }
        senza = _rete(layout, **comuni)
        con = _rete(layout, **comuni, layer_scale_init=1e-4)
        assert con.n_parameters - senza.n_parameters == 2 * canali * (
            blocchi + compressi
        )

    def test_spento_non_registra_il_parametro(self, layout: OutputLayout) -> None:
        senza = _rete(layout)
        assert not [nome for nome in senza.state_dict() if "layer_scale" in nome]
        con = _rete(layout, layer_scale_init=1e-4)
        assert len([nome for nome in con.state_dict() if "layer_scale" in nome]) == 4


class TestLayerScale:
    def test_il_valore_iniziale_e_quello_richiesto(self, layout: OutputLayout) -> None:
        rete = _rete(layout, layer_scale_init=1e-4)
        for blocco in rete.blocks:
            assert torch.allclose(
                blocco.layer_scale_attention, torch.full((16,), 1e-4)
            )
            assert torch.allclose(blocco.layer_scale_dense, torch.full((16,), 1e-4))

    def test_un_valore_piccolo_avvicina_il_blocco_all_identita(self) -> None:
        """E' la ragione della tecnica: il ramo parte quasi assente e si guadagna il peso.

        La stessa scelta e' gia' presa nel repository per `output_conv` e `hca_merge`,
        inizializzati esattamente a zero; LayerScale la rende per canale e apprendibile.
        """
        torch.manual_seed(0)
        ingresso = torch.randn(1, 16, 8, 8)

        torch.manual_seed(1)
        pieno = GlobalBlock(16, 2, 2.0, 0.0)
        torch.manual_seed(1)
        scalato = GlobalBlock(16, 2, 2.0, 0.0, layer_scale_init=1e-4)
        scalato.load_state_dict(pieno.state_dict(), strict=False)

        pieno.eval()
        scalato.eval()
        with torch.no_grad():
            # Il riferimento e' l'ingresso dopo la sola iniezione di posizione, che non e'
            # un ramo scalato: i due blocchi la applicano in modo identico.
            posizione = ingresso + pieno.position(ingresso)
            scarto_pieno = (pieno(ingresso) - posizione).abs().mean()
            scarto_scalato = (scalato(ingresso) - posizione).abs().mean()

        assert scarto_scalato < 0.05 * scarto_pieno

    def test_i_gradienti_arrivano_al_vettore(self) -> None:
        torch.manual_seed(0)
        blocco = GlobalBlock(16, 2, 2.0, 0.0, layer_scale_init=1e-4)
        blocco.train()
        blocco(torch.randn(1, 16, 8, 8)).square().mean().backward()
        assert blocco.layer_scale_attention.grad is not None
        assert blocco.layer_scale_attention.grad.abs().sum() > 0
        assert blocco.layer_scale_dense.grad is not None
        assert blocco.layer_scale_dense.grad.abs().sum() > 0


class TestComponibilita:
    def test_le_due_tecniche_convivono(self, layout: OutputLayout) -> None:
        rete = _rete(layout, drop_path=0.2, layer_scale_init=1e-4)
        rete.train()
        uscita = rete(torch.randn(1, 6, 16, 16))
        assert uscita.shape[0] == 1
        assert torch.isfinite(uscita).all()


class TestConfigurazione:
    def test_la_configurazione_predefinita_le_tiene_spente(self, tmp_path: Path) -> None:
        config = Config.load(CONFIG_PATH, project_root=tmp_path)
        assert config.model.drop_path == 0.0
        assert config.model.layer_scale_init == 0.0
