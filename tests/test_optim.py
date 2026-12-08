"""Test di CMuon.

La proprieta' che conta non e' che l'ottimizzatore "funzioni": e' che l'aggiornamento sia
davvero ortogonalizzato (valori singolari vicini a 1) e che le matrici fuse siano trattate
a blocchi separati, perche' quello e' l'unico motivo per cui questo modulo esiste al posto
di `torch.optim.AdamW`.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

from dwf.checkpoint import load_training_state, restore_training_state, save_training_state
from dwf.config import Config
from dwf.optim import (
    CMuon,
    HybridOptimizer,
    OptimError,
    build_optimizer,
    ortogonalizza,
    ortogonalizza_pila,
    split_parameters,
)

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


class TestOrtogonalizzazione:
    def test_i_valori_singolari_finiscono_in_una_banda_stretta(self) -> None:
        """L'iterazione non converge a 1, e non e' un difetto.

        I coefficienti quintici sono scelti per essere veloci, non esatti: misurato su
        questa implementazione il punto fisso sta fra 0,68 e 1,14. Basta, perche' cio' che
        serve e' che nessuna direzione avanzi centinaia di volte piu' di un'altra.
        """
        torch.manual_seed(0)
        valori = torch.linalg.svdvals(ortogonalizza(torch.randn(64, 32)))

        assert valori.min() > 0.6
        assert valori.max() < 1.4

    def test_una_matrice_mal_condizionata_viene_riequilibrata(self) -> None:
        """Il vantaggio di Muon: le direzioni debolissime avanzano come le forti.

        Misura secondaria e importante: con i cinque passi del paper un gradiente
        condizionato 1e4 resta condizionato 37, mentre con dieci scende a 1,7. Cinque
        passi non bastano sui casi estremi; il default resta cinque per fedelta' al paper
        e perche' i gradienti reali non sono cosi' degeneri, ma `ns_steps` e' un parametro.
        """
        torch.manual_seed(0)
        u, _, v = torch.linalg.svd(torch.randn(32, 32))
        scala = torch.logspace(0, -4, 32)
        malcondizionata = u @ torch.diag(scala) @ v

        assert scala.max() / scala.min() > 1e3
        con_cinque = torch.linalg.svdvals(ortogonalizza(malcondizionata, 5))
        con_dieci = torch.linalg.svdvals(ortogonalizza(malcondizionata, 10))

        assert con_cinque.max() / con_cinque.min() < 100
        assert con_dieci.max() / con_dieci.min() < 3

    def test_le_matrici_alte_e_larghe_sono_trattate_allo_stesso_modo(self) -> None:
        """La trasposizione interna e' un dettaglio di calcolo, non un cambio di semantica."""
        torch.manual_seed(0)
        matrice = torch.randn(48, 16)

        alta = ortogonalizza(matrice)
        larga = ortogonalizza(matrice.T.contiguous())

        assert torch.allclose(alta, larga.T, atol=1e-5)

    def test_un_tensore_non_matriciale_e_rifiutato(self) -> None:
        with pytest.raises(OptimError, match="matrice"):
            ortogonalizza(torch.zeros(4, 4, 4))

    @pytest.mark.parametrize("forma", [(6, 32, 16), (6, 16, 32), (3, 24, 24)])
    def test_la_pila_da_lo_stesso_risultato_matrice_per_matrice(self, forma) -> None:
        torch.manual_seed(0)
        matrici = torch.randn(*forma)

        insieme = ortogonalizza_pila(matrici)

        for indice in range(forma[0]):
            assert torch.allclose(insieme[indice], ortogonalizza(matrici[indice]), atol=1e-5)


class TestPasso:
    def test_il_passo_raggruppato_coincide_con_quello_blocco_per_blocco(self) -> None:
        """Newton-Schulz in pila per forma: stessi aggiornamenti, meno lanci sulla GPU."""
        torch.manual_seed(0)
        qkv = nn.Parameter(torch.randn(24, 8))
        uscita = nn.Parameter(torch.randn(8, 8))
        gradienti = {qkv: torch.randn(24, 8), uscita: torch.randn(8, 8)}
        attesi = {
            qkv: qkv.detach() - 0.1 * CMuon._direzione_ortogonale(
                gradienti[qkv], 1, 5, (4, 4, 4, 4, 8)
            ),
            uscita: uscita.detach() - 0.1 * CMuon._direzione_ortogonale(gradienti[uscita], 1, 5),
        }
        for parametro, gradiente in gradienti.items():
            parametro.grad = gradiente
        ottimizzatore = CMuon(
            [{"params": [qkv], "righe": (4, 4, 4, 4, 8)}, {"params": [uscita]}],
            lr=0.1, momentum=0.0,
        )

        ottimizzatore.step()

        for parametro, atteso in attesi.items():
            assert torch.allclose(parametro.detach(), atteso, atol=1e-5)
    def test_l_aggiornamento_riduce_una_perdita_quadratica(self) -> None:
        bersaglio = torch.eye(8)
        peso = nn.Parameter(torch.zeros(8, 8))
        ottimizzatore = CMuon([peso], lr=0.05)

        perdite = []
        for _ in range(40):
            perdita = ((peso - bersaglio) ** 2).mean()
            ottimizzatore.zero_grad()
            perdita.backward()
            ottimizzatore.step()
            perdite.append(float(perdita.detach()))

        assert perdite[-1] < perdite[0] / 10

    def test_un_gradiente_assente_non_muove_il_peso(self) -> None:
        peso = nn.Parameter(torch.ones(4, 4))
        CMuon([peso], lr=0.1).step()

        assert torch.equal(peso, torch.ones(4, 4))

    def test_il_weight_decay_e_disaccoppiato_dal_gradiente(self) -> None:
        """Senza gradiente il decadimento agisce comunque: e' la definizione di disaccoppiato."""
        peso = nn.Parameter(torch.ones(4, 4))
        peso.grad = torch.zeros(4, 4)
        CMuon([peso], lr=0.1, weight_decay=0.5).step()

        assert float(peso[0, 0]) == pytest.approx(0.95)

    def test_i_blocchi_di_una_matrice_fusa_sono_ortogonalizzati_separatamente(self) -> None:
        """Il difetto che CMuon corregge: un solo precondizionatore per tre funzioni.

        I due aggiornamenti devono differire, altrimenti spezzare la matrice non sta
        facendo nulla e il modulo sarebbe Muon con un nome diverso.
        """
        torch.manual_seed(0)
        gradiente = torch.randn(24, 8)

        insieme = CMuon._direzione_ortogonale(gradiente, 1, 5)
        spezzata = CMuon._direzione_ortogonale(gradiente, 3, 5)

        assert not torch.allclose(insieme, spezzata, atol=1e-3)
        # Ogni blocco, da solo, e' ortogonale.
        for blocco in spezzata.chunk(3, dim=0):
            valori = torch.linalg.svdvals(blocco / blocco.norm() * (8 ** 0.5))
            assert valori.min() > 0.3

    def test_una_prima_dimensione_non_divisibile_e_rifiutata(self) -> None:
        with pytest.raises(OptimError, match="divisibile"):
            CMuon([{"params": [nn.Parameter(torch.zeros(7, 4))], "chunks": 3}])

    def test_un_parametro_a_una_dimensione_e_rifiutato(self) -> None:
        """Le norme e i bias non hanno sottospazi da equalizzare: vanno ad AdamW."""
        with pytest.raises(OptimError, match="due dimensioni"):
            CMuon([nn.Parameter(torch.zeros(8))])

    def test_una_convoluzione_e_vista_come_matrice_di_filtri(self) -> None:
        peso = nn.Parameter(torch.zeros(16, 8, 3, 3))
        peso.grad = torch.randn(16, 8, 3, 3)
        CMuon([peso], lr=0.1).step()

        assert peso.shape == (16, 8, 3, 3)
        assert float(peso.abs().sum()) > 0.0


class TestRipartizione:
    def _rete(self) -> nn.Module:
        rete = nn.Module()
        rete.stem = nn.Conv2d(3, 8, 3)
        rete.attention = nn.MultiheadAttention(8, 2, batch_first=True)
        rete.dense = nn.Linear(8, 8)
        rete.norm = nn.LayerNorm(8)
        rete.output_conv = nn.Conv2d(8, 2, 1)
        return rete

    def test_il_qkv_fuso_finisce_nel_gruppo_a_tre_blocchi(self) -> None:
        gruppi, _ = split_parameters(self._rete())
        per_chunks = {gruppo["chunks"]: gruppo["params"] for gruppo in gruppi}

        assert 3 in per_chunks
        assert [tuple(p.shape) for p in per_chunks[3]] == [(24, 8)]

    def test_norme_bias_e_i_due_estremi_restano_ad_adamw(self) -> None:
        rete = self._rete()
        gruppi, resto = split_parameters(rete)
        ortogonalizzati = {id(p) for gruppo in gruppi for p in gruppo["params"]}

        assert id(rete.stem.weight) not in ortogonalizzati
        assert id(rete.output_conv.weight) not in ortogonalizzati
        assert id(rete.norm.weight) in {id(p) for p in resto}
        assert id(rete.dense.weight) in ortogonalizzati

    def test_ogni_parametro_finisce_in_un_solo_posto(self) -> None:
        rete = self._rete()
        gruppi, resto = split_parameters(rete)
        contati = [id(p) for gruppo in gruppi for p in gruppo["params"]] + [
            id(p) for p in resto
        ]

        assert sorted(contati) == sorted(id(p) for p in rete.parameters())
        assert len(contati) == len(set(contati))

    def _rete_window_gist(self) -> nn.Module:
        blocco = nn.Module()
        blocco.qkv = nn.Linear(16, 48, bias=False)
        blocco.query = nn.Linear(16, 16, bias=False)
        blocco.key_value = nn.Linear(16, 32, bias=False)
        blocco.output = nn.Linear(16, 16, bias=False)
        rete = nn.Module()
        rete.patch_embed = nn.Conv2d(5, 16, 4, stride=4)
        rete.blocco = blocco
        rete.head = nn.Conv2d(16, 3, 1)
        return rete

    def test_senza_teste_qkv_e_key_value_di_window_gist_sono_spezzati_per_funzione(self) -> None:
        rete = self._rete_window_gist()
        gruppi, resto = split_parameters(rete)
        per_chunks = {gruppo["chunks"]: gruppo["params"] for gruppo in gruppi}

        assert [p is rete.blocco.qkv.weight for p in per_chunks[3]] == [True]
        assert [p is rete.blocco.key_value.weight for p in per_chunks[2]] == [True]
        assert {id(rete.patch_embed.weight), id(rete.head.weight)} <= {id(p) for p in resto}

    def test_per_testa_query_e_chiavi_si_spezzano_per_testa_e_il_valore_resta_intero(
        self,
    ) -> None:
        rete = self._rete_window_gist()
        gruppi, _ = split_parameters(rete, heads=4)
        righe = {id(p): gruppo["righe"] for gruppo in gruppi for p in gruppo["params"]}

        assert righe[id(rete.blocco.qkv.weight)] == (4,) * 8 + (16,)
        assert righe[id(rete.blocco.key_value.weight)] == (4,) * 4 + (16,)
        assert righe[id(rete.blocco.query.weight)] == (4,) * 4
        assert righe[id(rete.blocco.output.weight)] is None

    def test_l_ottimizzatore_per_testa_fa_un_passo(self) -> None:
        rete = self._rete_window_gist()
        ottimizzatore = build_optimizer(rete, kind="cmuon", lr=0.01, weight_decay=0.0, heads=4)
        prima = rete.blocco.qkv.weight.detach().clone()
        rete.blocco.qkv(torch.randn(2, 16)).sum().backward()
        ottimizzatore.step()

        assert not torch.allclose(prima, rete.blocco.qkv.weight)

    def test_blocchi_che_non_coprono_la_matrice_sono_rifiutati(self) -> None:
        with pytest.raises(OptimError, match="non coprono"):
            CMuon([{"params": [nn.Parameter(torch.zeros(8, 4))], "righe": (4, 3)}])


class TestCostruzione:
    def test_la_configurazione_predefinita_usa_adamw(self, tmp_path: Path) -> None:
        """Finche' CMuon non ha vinto una misura, il default non cambia."""
        config = Config.load(CONFIG_PATH, project_root=tmp_path)
        assert config.training.optimizer == "adamw"

    def test_cmuon_produce_un_ottimizzatore_ibrido(self) -> None:
        rete = nn.Sequential(nn.Linear(8, 8), nn.LayerNorm(8))
        ottimizzatore = build_optimizer(rete, kind="cmuon", lr=1e-3, weight_decay=0.0)

        assert isinstance(ottimizzatore, HybridOptimizer)
        assert isinstance(ottimizzatore, torch.optim.Optimizer)

    def test_uno_scheduler_agisce_su_entrambi_i_rami(self) -> None:
        """Se lo scheduler vedesse un solo ramo, meta' della rete ignorerebbe il coseno."""
        rete = nn.Sequential(nn.Linear(8, 8), nn.LayerNorm(8))
        ottimizzatore = build_optimizer(rete, kind="cmuon", lr=1.0, weight_decay=0.0)
        scheduler = torch.optim.lr_scheduler.ConstantLR(ottimizzatore, factor=0.5, total_iters=5)
        scheduler.step()

        assert len(ottimizzatore.param_groups) == 2
        for gruppo in ottimizzatore.param_groups:
            assert gruppo["lr"] == pytest.approx(0.5)

    def test_un_ottimizzatore_sconosciuto_e_rifiutato(self) -> None:
        with pytest.raises(OptimError, match="sconosciuto"):
            build_optimizer(nn.Linear(4, 4), kind="lion", lr=1e-3, weight_decay=0.0)

    def test_una_rete_senza_matrici_non_finge_di_usare_cmuon(self) -> None:
        with pytest.raises(OptimError, match="Nessuna matrice"):
            build_optimizer(nn.LayerNorm(8), kind="cmuon", lr=1e-3, weight_decay=0.0)

    def test_l_ibrido_aggiorna_sia_le_matrici_sia_le_norme(self) -> None:
        torch.manual_seed(0)
        rete = nn.Sequential(nn.Linear(8, 8), nn.LayerNorm(8))
        prima = [p.detach().clone() for p in rete.parameters()]
        ottimizzatore = build_optimizer(rete, kind="cmuon", lr=0.1, weight_decay=0.0)

        uscita = rete(torch.randn(4, 8)).pow(2).mean()
        ottimizzatore.zero_grad()
        uscita.backward()
        ottimizzatore.step()

        mossi = [not torch.equal(a, b) for a, b in zip(prima, rete.parameters(), strict=True)]
        assert all(mossi), "qualche parametro non e' stato aggiornato da nessuno dei due rami"

    def test_lo_stato_si_salva_e_si_ricarica(self) -> None:
        rete = nn.Sequential(nn.Linear(8, 8), nn.LayerNorm(8))
        ottimizzatore = build_optimizer(rete, kind="cmuon", lr=0.1, weight_decay=0.0)
        rete(torch.randn(4, 8)).pow(2).mean().backward()
        ottimizzatore.step()

        stato = ottimizzatore.state_dict()
        gemello = build_optimizer(rete, kind="cmuon", lr=0.1, weight_decay=0.0)
        gemello.load_state_dict(stato)

        assert set(stato) == {"muon", "adamw"}
        assert gemello.state_dict()["muon"]["state"].keys() == stato["muon"]["state"].keys()


class TestRipresa:
    """Dopo `load_state_dict` l'lr scritto nei gruppi dell'ibrido deve arrivare ai due rami.

    torch sostituisce i gruppi dei rami con dizionari nuovi; h_6h_muon_60 ha proseguito con
    l'lr fermo al passo della ripresa.
    """

    PASSI = 20
    RISCALDAMENTO = 0.25

    def _rete(self) -> nn.Module:
        torch.manual_seed(0)
        # `stem` e `head` restano ad AdamW: un gruppo di CMuon e due di AdamW.
        return nn.Sequential(OrderedDict(
            stem=nn.Linear(8, 8), dense=nn.Linear(8, 8), norm=nn.LayerNorm(8),
            head=nn.Linear(8, 2),
        ))

    def _ibrido(self, rete: nn.Module) -> HybridOptimizer:
        ottimizzatore = build_optimizer(rete, kind="cmuon", lr=0.1, weight_decay=0.01)
        assert isinstance(ottimizzatore, HybridOptimizer)
        assert len(ottimizzatore.param_groups) == 3
        return ottimizzatore

    def _scheduler(
        self, ottimizzatore: torch.optim.Optimizer
    ) -> torch.optim.lr_scheduler.LRScheduler:
        from dwf.train import build_scheduler

        scheduler = build_scheduler(ottimizzatore, "cosine", self.RISCALDAMENTO, self.PASSI)
        assert scheduler is not None
        return scheduler

    @staticmethod
    def _dati(quanti: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        generatore = torch.Generator().manual_seed(1)
        return [
            (torch.randn(4, 8, generator=generatore), torch.randn(4, 2, generator=generatore))
            for _ in range(quanti)
        ]

    @staticmethod
    def _gruppi_dei_rami(ottimizzatore: HybridOptimizer) -> list[dict[str, Any]]:
        return ottimizzatore.muon.param_groups + ottimizzatore.adamw.param_groups

    def _passi(
        self,
        rete: nn.Module,
        ottimizzatore: HybridOptimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None,
        dati: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> list[list[float]]:
        """Passi come in `run_epoch`; dopo ognuno, l'lr che leggono i due rami."""
        letture = []
        for ingresso, bersaglio in dati:
            ottimizzatore.zero_grad()
            (rete(ingresso) - bersaglio).pow(2).mean().backward()
            ottimizzatore.step()
            if scheduler is not None:
                scheduler.step()
            letture.append([gruppo["lr"] for gruppo in self._gruppi_dei_rami(ottimizzatore)])
        return letture

    @staticmethod
    def _salva(
        cartella: Path,
        ottimizzatore: HybridOptimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    ) -> None:
        save_training_state(
            cartella,
            epoch=0,
            best_epoch=0,
            best_val_loss=1.0,
            history=[],
            completed=False,
            optimizer=ottimizzatore,
            scheduler=scheduler,
            media=None,
        )

    def test_l_lr_scritto_dopo_il_caricamento_arriva_ai_due_rami(self, tmp_path: Path) -> None:
        """Il percorso dell'estensione: stato salvato, ricaricato, poi un lr costante."""
        rete = self._rete()
        sorgente = self._ibrido(rete)
        self._passi(rete, sorgente, None, self._dati(2))
        self._salva(tmp_path, sorgente, None)

        ottimizzatore = self._ibrido(rete)
        ottimizzatore.load_state_dict(load_training_state(tmp_path)["runtime"]["optimizer"])
        for gruppo in ottimizzatore.param_groups:
            gruppo["lr"] = 0.025

        rami = self._gruppi_dei_rami(ottimizzatore)
        assert all(
            nostro is loro for nostro, loro in zip(ottimizzatore.param_groups, rami, strict=True)
        )
        assert [gruppo["lr"] for gruppo in rami] == [0.025] * len(rami)

    def test_dopo_la_ripresa_lo_scheduler_guida_i_due_rami(self, tmp_path: Path) -> None:
        """Il percorso di --resume, ripreso nel riscaldamento come h_6h_muon_60."""
        dati = self._dati(13)
        prima = 3

        continua = self._rete()
        ottimizzatore = self._ibrido(continua)
        lr_continuo = self._passi(continua, ottimizzatore, self._scheduler(ottimizzatore), dati)

        ripresa = self._rete()
        ottimizzatore = self._ibrido(ripresa)
        scheduler = self._scheduler(ottimizzatore)
        self._passi(ripresa, ottimizzatore, scheduler, dati[:prima])
        self._salva(tmp_path, ottimizzatore, scheduler)
        # Come in train_fold: ottimizzatore e scheduler nuovi, poi lo stato salvato.
        ottimizzatore = self._ibrido(ripresa)
        scheduler = self._scheduler(ottimizzatore)
        restore_training_state(
            load_training_state(tmp_path), optimizer=ottimizzatore, scheduler=scheduler, media=None
        )
        lr_ripresa = self._passi(ripresa, ottimizzatore, scheduler, dati[prima:])

        assert lr_ripresa[-1] == pytest.approx(scheduler.get_last_lr())
        for letto, atteso in zip(lr_ripresa, lr_continuo[prima:], strict=True):
            assert letto == pytest.approx(atteso)
        assert all(
            torch.equal(a, b)
            for a, b in zip(ripresa.parameters(), continua.parameters(), strict=True)
        )

    def test_senza_caricamento_l_ibrido_resta_quello_di_prima(self) -> None:
        """Appena costruito: i gruppi dei rami, nello stesso ordine, guidati dallo scheduler."""
        rete = self._rete()
        ottimizzatore = self._ibrido(rete)
        rami = self._gruppi_dei_rami(ottimizzatore)
        letture = self._passi(rete, ottimizzatore, self._scheduler(ottimizzatore), self._dati(8))

        riferimento = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=0.1)
        scheduler_riferimento = self._scheduler(riferimento)
        attesi = []
        for _ in letture:
            riferimento.step()
            scheduler_riferimento.step()
            attesi.append([riferimento.param_groups[0]["lr"]] * len(rami))

        assert all(
            nostro is loro for nostro, loro in zip(ottimizzatore.param_groups, rami, strict=True)
        )
        for letto, atteso in zip(letture, attesi, strict=True):
            assert letto == pytest.approx(atteso)
