"""WindowGist in NumPy: il calcolo in avanti con i pesi salvati, senza torch e con poca memoria.

Le figure vogliono previsioni e pesi d'attenzione veri anche quando scheda e memoria sono
dell'addestramento. Qui le operazioni di `dwf.models.window_gist` (stazioni puntuali, INCA integrata,
griglia globale, blocchi condivisi) sono riscritte con NumPy a pezzi piccoli e, a richiesta,
restituiscono i pesi d'attenzione dei token scelti. `tests/test_rete_numpy.py` confronta il
risultato con la rete torch.

Miscelatore temporale e patch embedding sono entrambi lineari: qui diventano un solo nucleo, cosi' i
760 canali regionali entrano un gruppo alla volta e non serve mai averli tutti in memoria.

Uso:
    rete = ReteNumpy(pesi, forma=(261, 401), geometria_inca=(r, c), geometria_globale=(r, c))
    token = rete.token_regionali(gruppi_di_canali)
    token, _ = rete.stazioni(token, token_di_stazione)
    griglie = {"regionale": token, "inca": rete.incorpora("inca", x), "globale": rete.incorpora("globale", g)}
    for numero in range(rete.blocchi):
        griglie, _ = rete.blocco(numero, griglie)
    t2m = rete.uscita("regionale", griglie["regionale"], range(20))
"""

# Le righe d'uso restano intere.
# ruff: noqa: E501
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence

import numpy as np
from scipy.special import erf

MASCHERATO = -1.0e4
GRIGLIE = ("regionale", "inca", "globale")
Punto = tuple[str, int, int]


def _norma_rms(valori: np.ndarray, peso: np.ndarray | None = None, eps: float = 1e-5) -> np.ndarray:
    uscita = valori / np.sqrt(np.mean(np.square(valori), axis=-1, keepdims=True) + np.float32(eps))
    return uscita if peso is None else uscita * peso


def _sigmoide(valori: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-valori))


def _softmax(logit: np.ndarray) -> np.ndarray:
    logit -= logit.max(axis=-1, keepdims=True)
    np.exp(logit, out=logit)
    logit /= logit.sum(axis=-1, keepdims=True)
    return logit


def rope(posizioni: np.ndarray, dimensione: int, base: float = 100.0) -> tuple[np.ndarray, ...]:
    """Coseni e seni `(n, dimensione // 2)` per posizioni `(n, 2)` (riga, colonna) in token."""
    coppie = dimensione // 4
    inverse = base ** (-np.arange(coppie, dtype=np.float32) / coppie)
    posizioni = np.asarray(posizioni, dtype=np.float32)
    angolo = np.concatenate([posizioni[:, :1] * inverse, posizioni[:, 1:] * inverse], axis=1)
    return np.cos(angolo), np.sin(angolo)


def _ruota(valori: np.ndarray, coseno: np.ndarray, seno: np.ndarray) -> np.ndarray:
    prima, seconda = np.split(valori, 2, axis=-1)
    return np.concatenate([prima * coseno - seconda * seno, prima * seno + seconda * coseno], -1)


def _reticolo(righe: np.ndarray, colonne: np.ndarray) -> np.ndarray:
    return np.stack(np.meshgrid(righe, colonne, indexing="ij"), axis=-1).reshape(-1, 2)


def _a_blocchi(campi: np.ndarray, lato: int) -> np.ndarray:
    """`(C, H, W)` -> `(ty * tx, C * lato * lato)`, riempito di zeri fino a multipli di `lato`."""
    canali, altezza, larghezza = campi.shape
    sotto, destra = -altezza % lato, -larghezza % lato
    if sotto or destra:
        campi = np.pad(campi, ((0, 0), (0, sotto), (0, destra)))
    righe, colonne = campi.shape[1] // lato, campi.shape[2] // lato
    blocchi = campi.reshape(canali, righe, lato, colonne, lato).transpose(1, 3, 0, 2, 4)
    return blocchi.reshape(righe * colonne, canali * lato * lato)


def media_a_blocchi(token: np.ndarray, lato: int) -> np.ndarray:
    """`(h, w, D)` -> `(n, D)`: medie su blocchi `lato` x `lato`; al bordo contano i soli token veri."""
    righe, colonne = token.shape[:2]
    return np.stack(
        [
            token[riga : riga + lato, colonna : colonna + lato].mean(axis=(0, 1))
            for riga in range(0, righe, lato)
            for colonna in range(0, colonne, lato)
        ]
    )


def centri_dei_token(righe: np.ndarray, colonne: np.ndarray, lato: int) -> np.ndarray:
    """`(n_token, 2)`: riga e colonna medie, in celle regionali, dei punti di ogni token."""
    altezza, larghezza = righe.shape
    return np.array(
        [
            (
                righe[y : y + lato, x : x + lato].astype(np.float64).mean(),
                colonne[y : y + lato, x : x + lato].astype(np.float64).mean(),
            )
            for y in range(0, altezza, lato)
            for x in range(0, larghezza, lato)
        ]
    )


class ReteNumpy:
    """Le tre griglie di token e i loro strati, dai pesi di `weights.npz`.

    `geometria_inca` e `geometria_globale` sono righe e colonne dei punti di quelle griglie sulla
    griglia regionale, in celle, come le riceve `WindowGistNet`.
    """

    def __init__(
        self,
        pesi: Mapping[str, np.ndarray],
        *,
        forma: tuple[int, int],
        geometria_inca: tuple[np.ndarray, np.ndarray],
        geometria_globale: tuple[np.ndarray, np.ndarray],
        teste: int = 8,
        finestra: int = 8,
        compressione: int = 4,
        pezzo: int = 768,
    ) -> None:
        self.pesi = {nome: np.asarray(valori, dtype=np.float32) for nome, valori in pesi.items()}
        self.patch = self.pesi["patch_embed.weight"].shape[-1]
        self.dim = self.pesi["patch_embed.weight"].shape[0]
        self.blocchi = 1 + max(
            int(nome.split(".")[1]) for nome in self.pesi if nome.startswith("blocks.")
        )
        self.teste, self.finestra, self.compressione = teste, finestra, compressione
        self.dim_testa = self.dim // teste
        self.pezzo = pezzo
        self.forma = {
            "regionale": tuple(forma),
            "inca": tuple(geometria_inca[0].shape),
            "globale": tuple(geometria_globale[0].shape),
        }
        self.token = {
            nome: (-(-alto // self.patch), -(-largo // self.patch))
            for nome, (alto, largo) in self.forma.items()
        }
        centro = (self.patch - 1) / 2
        posizioni = {"regionale": _reticolo(*(np.arange(n) for n in self.token["regionale"]))}
        for nome, geometria in (("inca", geometria_inca), ("globale", geometria_globale)):
            posizioni[nome] = (centri_dei_token(*geometria, self.patch) - centro) / self.patch
        # Token regionali attorno al riquadro INCA, con un token di margine per lato.
        righe, colonne = geometria_inca
        self.vicini = (
            max(0, math.floor(float(righe.min()) / self.patch) - 1),
            math.floor(float(righe.max()) / self.patch) + 2,
            max(0, math.floor(float(colonne.min()) / self.patch) - 1),
            math.floor(float(colonne.max()) / self.patch) + 2,
        )
        alto, largo = self.token["regionale"]
        compressi = _reticolo(self._centri_compressi(alto), self._centri_compressi(largo))
        r0, r1, c0, c1 = self.vicini
        chiavi = [
            compressi,
            _reticolo(np.arange(r0, r1), np.arange(c0, c1)),
            posizioni["inca"],
            posizioni["globale"],
        ]
        self.posizioni = posizioni
        self.posizioni_chiavi = np.concatenate(chiavi)
        # Chiavi del ramo globale per provenienza: riassunto regionale, regionali attorno a INCA,
        # INCA e globali.
        self.chiavi_per_sorgente = tuple(len(parte) for parte in chiavi)
        self.quote: dict[int, dict[str, np.ndarray]] = {}
        self._rope_domande = rope(np.concatenate(list(posizioni.values())), self.dim_testa)
        self._rope_chiavi = rope(self.posizioni_chiavi, self.dim_testa)

    def _centri_compressi(self, quanti: int) -> np.ndarray:
        inizi = np.arange(0, quanti, self.compressione, dtype=np.float32)
        return (inizi + np.minimum(inizi + self.compressione, quanti) - 1.0) / 2.0

    # Ingressi -----------------------------------------------------------------------------------

    def nucleo_regionale(self) -> np.ndarray:
        """`(canali, patch * patch, D)`: miscelatore temporale e patch embedding in un solo nucleo."""
        embed = self.pesi["patch_embed.weight"]
        canali = embed.shape[1]
        miscela = (
            self.pesi["temporal_mixer.projection.weight"] * self.pesi["temporal_mixer.mixing_mask"]
        ).reshape(canali, canali)
        piatto = embed.transpose(0, 2, 3, 1).reshape(-1, canali)
        nucleo = piatto + piatto @ miscela
        return nucleo.reshape(self.dim, self.patch**2, canali).transpose(2, 1, 0)

    def token_regionali(
        self, gruppi: Iterable[tuple[Sequence[int], np.ndarray]], nucleo: np.ndarray
    ) -> np.ndarray:
        """Somma dei contributi `(ty, tx, D)` dei canali dati come (indici, campi `(n, H, W)`), senza
        il termine noto (`termine_noto`): i contributi di piu' fonti si sommano."""
        alto, largo = self.token["regionale"]
        somma = np.zeros((alto * largo, self.dim), dtype=np.float32)
        for indici, campi in gruppi:
            somma += _a_blocchi(campi, self.patch) @ nucleo[list(indici)].reshape(-1, self.dim)
        return somma.reshape(alto, largo, self.dim)

    @property
    def termine_noto(self) -> np.ndarray:
        return self.pesi["patch_embed.bias"]

    def incorpora(self, griglia: str, ingresso: np.ndarray) -> np.ndarray:
        """Token `(ty, tx, D)` di INCA o della griglia globale, col vettore di risoluzione."""
        prefisso = {"inca": "innesto", "globale": "griglia_globale"}[griglia]
        nucleo = self.pesi[f"{prefisso}.embed.weight"].reshape(self.dim, -1)
        token = _a_blocchi(ingresso, self.patch) @ nucleo.T
        token += self.pesi[f"{prefisso}.embed.bias"] + self.pesi[f"{prefisso}.risoluzione"]
        return token.reshape(*self.token[griglia], self.dim)

    def stazioni(
        self, token: np.ndarray, stazioni: np.ndarray, guarda: Sequence[tuple[int, int]] = ()
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        """Attenzione dei token regionali sulle stazioni `(n, caratteristiche)`; per i token di
        `guarda` anche i pesi `(teste, n + 1)`, l'ultimo della chiave nulla."""
        p = {
            nome.removeprefix("stazioni_puntuali."): valori
            for nome, valori in self.pesi.items()
            if nome.startswith("stazioni_puntuali.")
        }
        geometria = stazioni.shape[1] - p["embed.0.weight"].shape[1]
        # Token: geometria, 10 descrittori, t2m e pioggia per istante, le loro disponibilita'.
        valori_per_stazione = stazioni.shape[1] - geometria - 10
        presenti = stazioni[:, stazioni.shape[1] - valori_per_stazione // 2 :].max(axis=1) > 0
        nascosto = stazioni[:, geometria:] @ p["embed.0.weight"].T + p["embed.0.bias"]
        nascosto = 0.5 * nascosto * (1.0 + erf(nascosto / math.sqrt(2.0)))
        nascosto = nascosto.astype(np.float32) @ p["embed.2.weight"].T + p["embed.2.bias"]
        chiavi, valori = np.split(nascosto @ p["key_value.weight"].T, 2, axis=1)
        alto, largo, dim = token.shape
        domande = _norma_rms(token, eps=float(np.finfo(np.float32).eps)) @ p["query.weight"].T
        domande = self._a_teste(domande.reshape(-1, dim))
        chiavi, valori = self._a_teste(chiavi), self._a_teste(valori)
        centro = (self.patch - 1) / 2
        posti = self.posizioni["regionale"] * self.patch + centro
        scala2 = np.exp(2.0 * p["log_scala"])[:, None, None]
        attesa = np.empty((alto * largo, dim), dtype=np.float32)
        chiesti = {riga * largo + colonna: None for riga, colonna in guarda}
        for inizio in range(0, alto * largo, self.pezzo):
            fetta = slice(inizio, inizio + self.pezzo)
            distanza2 = (posti[fetta, :1] - stazioni[None, :, 0]) ** 2 + (
                (posti[fetta, 1:] - stazioni[None, :, 1]) * stazioni[None, :, 2]
            ) ** 2
            logit = domande[:, fetta] @ chiavi.transpose(0, 2, 1) / math.sqrt(self.dim_testa)
            logit = np.where(presenti, logit - distanza2 / (2.0 * scala2), -np.inf)
            nullo = np.broadcast_to(p["logit_nullo"][:, None, None], (*logit.shape[:2], 1))
            pesi = _softmax(np.concatenate([logit, nullo], axis=-1).astype(np.float32))
            attesa[fetta] = self._da_teste(pesi[..., :-1] @ valori)
            for indice in chiesti:
                if inizio <= indice < inizio + self.pezzo:
                    chiesti[indice] = pesi[:, indice - inizio].copy()
        uscita = attesa @ p["output.weight"].T + p["output.bias"]
        return token + uscita.reshape(alto, largo, dim), list(chiesti.values())

    # Blocchi ------------------------------------------------------------------------------------

    def _a_teste(self, valori: np.ndarray) -> np.ndarray:
        return valori.reshape(-1, self.teste, self.dim_testa).transpose(1, 0, 2)

    def _da_teste(self, valori: np.ndarray) -> np.ndarray:
        return valori.transpose(1, 0, 2).reshape(-1, self.dim)

    def _locale(
        self, numero: int, norma: np.ndarray, guarda: Sequence[tuple[int, int]]
    ) -> tuple[np.ndarray, list[tuple[np.ndarray, tuple[int, int]]]]:
        """Ramo a finestre su una griglia; per i token di `guarda` i pesi `(teste, lato, lato)` della
        loro finestra e la riga e colonna del suo primo token."""
        p, lato = f"blocks.{numero}.local_branch.", self.finestra
        alto, largo, dim = norma.shape
        sotto, destra = -alto % lato, -largo % lato
        imbottita = np.pad(norma, ((0, sotto), (0, destra), (0, 0)))
        alto_i, largo_i = imbottita.shape[:2]
        validi = np.zeros((alto_i, largo_i), dtype=bool)
        validi[:alto, :largo] = True
        passo = lato // 2 if numero % 2 and alto_i > lato and largo_i > lato else 0
        zone = np.zeros((alto_i, largo_i), dtype=np.int64)
        if passo:
            imbottita = np.roll(imbottita, (-passo, -passo), axis=(0, 1))
            validi = np.roll(validi, (-passo, -passo), axis=(0, 1))
            tratti = (slice(0, -lato), slice(-lato, -passo), slice(-passo, None))
            for indice, (tratto_r, tratto_c) in enumerate((r, c) for r in tratti for c in tratti):
                zone[tratto_r, tratto_c] = indice

        def a_finestre(valori: np.ndarray) -> np.ndarray:
            coda = valori.shape[2:]
            divisi = valori.reshape(alto_i // lato, lato, largo_i // lato, lato, *coda)
            return divisi.swapaxes(1, 2).reshape(-1, lato * lato, *coda)

        finestre = a_finestre(imbottita)
        quante = len(finestre)
        qkv = (finestre @ self.pesi[p + "qkv.weight"].T).reshape(
            quante, lato * lato, 3, self.teste, self.dim_testa
        )
        domande, chiavi, valori = qkv.transpose(2, 0, 3, 1, 4)
        # Posizioni assolute della griglia non ruotata, come nella rete: contano solo le differenze.
        coseno, seno = rope(_reticolo(np.arange(alto_i), np.arange(largo_i)), self.dim_testa)
        coseno, seno = (a_finestre(t.reshape(alto_i, largo_i, -1))[:, None] for t in (coseno, seno))
        domande = _ruota(_norma_rms(domande, self.pesi[p + "query_norm.weight"]), coseno, seno)
        chiavi = _ruota(_norma_rms(chiavi, self.pesi[p + "key_norm.weight"]), coseno, seno)
        logit = domande @ chiavi.swapaxes(-1, -2) / math.sqrt(self.dim_testa)
        zone_f, validi_f = a_finestre(zone), a_finestre(validi)
        vietati = (zone_f[:, :, None] != zone_f[:, None, :]) | ~validi_f[:, None, :]
        vietati &= ~np.eye(lato * lato, dtype=bool)
        logit += np.where(vietati, np.float32(MASCHERATO), np.float32(0.0))[:, None]
        pesi = _softmax(logit)
        attesa = (pesi @ valori).transpose(0, 2, 1, 3).reshape(quante, lato * lato, dim)
        attesa *= _sigmoide(finestre @ self.pesi[p + "gate.weight"].T)
        attesa = attesa @ self.pesi[p + "output.weight"].T
        unita = attesa.reshape(alto_i // lato, largo_i // lato, lato, lato, dim)
        unita = unita.swapaxes(1, 2).reshape(alto_i, largo_i, dim)
        if passo:
            unita = np.roll(unita, (passo, passo), axis=(0, 1))
        chiesti = []
        for riga, colonna in guarda:
            riga_s, colonna_s = (riga - passo) % alto_i, (colonna - passo) % largo_i
            finestra = riga_s // lato * (largo_i // lato) + colonna_s // lato
            posto = riga_s % lato * lato + colonna_s % lato
            origine = (riga - riga_s % lato, colonna - colonna_s % lato)
            chiesti.append((pesi[finestra, :, posto].reshape(-1, lato, lato).copy(), origine))
        return unita[:alto, :largo], chiesti

    def _globale(
        self, numero: int, norme: Mapping[str, np.ndarray], guarda: Sequence[Punto]
    ) -> tuple[dict[str, np.ndarray], list[np.ndarray]]:
        """Ramo globale: i token di tutte le griglie sulle stesse chiavi; per i token di `guarda` i
        pesi `(teste, chiavi)`, nell'ordine di `chiavi_per_sorgente`. In `self.quote[numero]` resta,
        per griglia, la quota media di attenzione su ogni provenienza."""
        p = f"blocks.{numero}.global_branch."
        r0, r1, c0, c1 = self.vicini
        sorgenti = np.concatenate(
            [
                media_a_blocchi(norme["regionale"], self.compressione),
                norme["regionale"][r0:r1, c0:c1].reshape(-1, self.dim),
                norme["inca"].reshape(-1, self.dim),
                norme["globale"].reshape(-1, self.dim),
            ]
        )
        chiavi, valori = np.split(sorgenti @ self.pesi[p + "key_value.weight"].T, 2, axis=1)
        chiavi = _norma_rms(self._a_teste(chiavi), self.pesi[p + "key_norm.weight"])
        chiavi = _ruota(chiavi, *self._rope_chiavi).transpose(0, 2, 1)
        valori = self._a_teste(valori)
        tutte = np.concatenate([norme[nome].reshape(-1, self.dim) for nome in GRIGLIE])
        inizi = dict(zip(GRIGLIE, self._inizi(), strict=True))
        chiesti = {
            inizi[nome] + riga * self.token[nome][1] + colonna: None
            for nome, riga, colonna in guarda
        }
        uscite = np.empty_like(tutte)
        tagli = np.cumsum((0, *self.chiavi_per_sorgente[:-1]))
        quote = np.empty((len(tutte), len(tagli)), dtype=np.float32)
        for inizio in range(0, len(tutte), self.pezzo):
            fetta = slice(inizio, inizio + self.pezzo)
            domande = _norma_rms(
                self._a_teste(tutte[fetta] @ self.pesi[p + "query.weight"].T),
                self.pesi[p + "query_norm.weight"],
            )
            domande = _ruota(domande, *(parte[fetta] for parte in self._rope_domande))
            pesi = _softmax(domande @ chiavi / math.sqrt(self.dim_testa))
            quote[fetta] = np.add.reduceat(pesi, tagli, axis=-1).mean(axis=0)
            for indice in chiesti:
                if inizio <= indice < inizio + self.pezzo:
                    chiesti[indice] = pesi[:, indice - inizio].copy()
            attesa = self._da_teste(pesi @ valori)
            attesa *= _sigmoide(tutte[fetta] @ self.pesi[p + "gate.weight"].T)
            uscite[fetta] = attesa @ self.pesi[p + "output.weight"].T
        self.quote[numero] = {
            nome: quote[inizi[nome] : inizi[nome] + math.prod(self.token[nome])].mean(axis=0)
            for nome in GRIGLIE
        }
        parti = {
            nome: uscite[inizi[nome] : inizi[nome] + math.prod(self.token[nome])].reshape(
                *self.token[nome], self.dim
            )
            for nome in GRIGLIE
        }
        return parti, list(chiesti.values())

    def _inizi(self) -> list[int]:
        quanti = [math.prod(self.token[nome]) for nome in GRIGLIE]
        return [0, quanti[0], quanti[0] + quanti[1]]

    def blocco(
        self, numero: int, griglie: Mapping[str, np.ndarray], guarda: Sequence[Punto] = ()
    ) -> tuple[dict[str, np.ndarray], list[dict[str, object]]]:
        """Un blocco sulle tre griglie, con gli stessi pesi. Per ogni token `(griglia, riga, colonna)`
        di `guarda`: pesi locali, origine della finestra e pesi globali."""
        p = f"blocks.{numero}."
        norma = self.pesi[p + "attention_norm.weight"]
        norme = {nome: _norma_rms(griglie[nome], norma) for nome in GRIGLIE}
        globali, pesi_globali = self._globale(numero, norme, guarda)
        dettagli: dict[int, dict[str, object]] = {}
        uscite = {}
        for nome in GRIGLIE:
            posti = [(i, r, c) for i, (griglia, r, c) in enumerate(guarda) if griglia == nome]
            locale, finestre = self._locale(numero, norme[nome], [(r, c) for _, r, c in posti])
            for (indice, _, _), (pesi, origine) in zip(posti, finestre, strict=True):
                dettagli[indice] = {
                    "locale": pesi,
                    "origine": origine,
                    "globale": pesi_globali[indice],
                }
            token = griglie[nome] + locale + globali[nome]
            uscite[nome] = token + self._diretta(p, token)
        return uscite, [dettagli[indice] for indice in range(len(guarda))]

    def _diretta(self, prefisso: str, token: np.ndarray, limite: float = 10.0) -> np.ndarray:
        piatti = _norma_rms(token, self.pesi[prefisso + "ffn_norm.weight"]).reshape(-1, self.dim)
        uscita = np.empty_like(piatti)
        for inizio in range(0, len(piatti), self.pezzo):
            fetta = slice(inizio, inizio + self.pezzo)
            porta = np.minimum(piatti[fetta] @ self.pesi[prefisso + "ffn.gate.weight"].T, limite)
            valori = piatti[fetta] @ self.pesi[prefisso + "ffn.value.weight"].T
            nascosto = porta * _sigmoide(porta) * np.clip(valori, -limite, limite)
            uscita[fetta] = nascosto @ self.pesi[prefisso + "ffn.out.weight"].T
        return uscita.reshape(token.shape)

    # Uscite -------------------------------------------------------------------------------------

    def uscita(self, griglia: str, token: np.ndarray, canali: Sequence[int]) -> np.ndarray:
        """`(len(canali), H, W)`: i canali chiesti della testa regionale o a 1 km, senza ancora."""
        prefisso = {"regionale": "head", "inca": "innesto.testa"}[griglia]
        lato, (righe, colonne) = self.patch, self.token[griglia]
        norma = _norma_rms(token, self.pesi["output_norm.weight"]).reshape(-1, self.dim)
        alto, largo = self.forma[griglia]
        campi = np.empty((len(canali), alto, largo), dtype=np.float32)
        for posto, canale in enumerate(canali):
            fetta = slice(canale * lato * lato, (canale + 1) * lato * lato)
            valori = norma @ self.pesi[prefisso + ".weight"][fetta, :, 0, 0].T
            valori += self.pesi[prefisso + ".bias"][fetta]
            disposti = valori.reshape(righe, colonne, lato, lato).swapaxes(1, 2)
            campi[posto] = disposti.reshape(righe * lato, colonne * lato)[:alto, :largo]
        return campi


__all__ = ["GRIGLIE", "ReteNumpy", "centri_dei_token", "media_a_blocchi", "rope"]
