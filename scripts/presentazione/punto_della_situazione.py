"""Punto della situazione del progetto in PDF, in italiano: lo stato al 06/12/2026.

Scrive `docs/presentazione/anteprime/punto_della_situazione.html` con le figure della
presentazione (etichette in inglese) e i numeri di `docs/presentazione/media/risultati_r.json` e
`confronto_ifs.json`; i numeri della versione con INCA vengono da `innesto_errore_per_giorno.json`
e da `agent/research/2026-12-02_innesto_inca_esito.md`, quelli del test unico di D41 (scritti a mano) da
`datasets/valutazioni_corse_ifs/esito_test.json`. Gli intervalli sono quelli jackknife-t
ricalcolati il 05/12/2026 (al 02/12 erano percentili del bootstrap), contro IFS anche a blocchi di
10 giorni (D44), e le date di P seguono D43 (ricongelamento del 06/12/2026). Il PDF lo stampa `esporta.ps1` con Edge
nel file di `-PercorsoPdf`, che tiene il nome della prima versione, del 02/12.

Uso:
    python scripts/presentazione/punto_della_situazione.py
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts/presentazione/esporta.ps1 -Pdf
        -Html docs/presentazione/anteprime/punto_della_situazione.html
        -PercorsoPdf docs/2026-12-02_punto_della_situazione.pdf
"""

# Testi e righe delle tabelle restano interi su una riga.
# ruff: noqa: E501
from __future__ import annotations

import json
from datetime import date

from grafica import CARTELLA_MEDIA, PROJECT_ROOT
from note_relatore import NOMI_RETI, STILE, SUFFISSO_LUNGHI, blocco
from PIL import Image

ANTEPRIME = PROJECT_ROOT / "docs" / "presentazione" / "anteprime"
USCITA_HTML = ANTEPRIME / "punto_della_situazione.html"
FERMO_INNESTO = ANTEPRIME / "punto_innesto.png"
GIORNI = ["giorno 1", "giorno 2", "giorno 3", "giorno 4", "giorno 5"]

STILE_RAPPORTO = (
    STILE
    + """
h2 { page-break-before: auto; margin-top: 16pt; }
h2.pagina { page-break-before: always; }
h2, h3 { page-break-after: avoid; }
table.dati { border-collapse: collapse; width: 100%; font-size: 8.8pt; margin: 4pt 0 8pt 0; }
table.dati th { background: #F0EEEA; text-align: left; padding: 3pt 4pt; border-bottom: 1px solid #A3A09A; }
table.dati td { padding: 2.5pt 4pt; border-bottom: 1px solid #E2E0DB; vertical-align: top; }
.didascalia { color: #67645E; font-size: 8.5pt; margin-top: -2pt; }
code { font-family: Consolas, monospace; font-size: 9pt; }
"""
)


def carica(nome: str) -> dict:
    return json.loads((CARTELLA_MEDIA / nome).read_text(encoding="utf-8"))


def cifra(valore: float, cifre: int = 2) -> str:
    """Numero all'italiana: virgola decimale e segno meno tipografico."""
    return f"{valore:.{cifre}f}".replace("-", "\u2212").replace(".", ",")


def segnato(valore: float, cifre: int = 1) -> str:
    return ("+" if valore > 0 else "") + cifra(valore, cifre)


def con_intervallo(valore: float, basso: float, alto: float) -> str:
    return f"{segnato(valore)}% [{segnato(basso)}; {segnato(alto)}]"


def tra_quadre(estremi: list[float]) -> str:
    return f"[{segnato(estremi[0])}; {segnato(estremi[1])}]"


def tabella(intestazione: list[str], righe: list[list[str]]) -> str:
    testa = "".join(f"<th>{voce}</th>" for voce in intestazione)
    corpo = "".join(
        "<tr>" + "".join(f"<td>{voce}</td>" for voce in riga) + "</tr>" for riga in righe
    )
    return f"<table class='dati'><tr>{testa}</tr>{corpo}</table>"


def figura(percorso_relativo: str, didascalia: str, larghezza: int = 640) -> str:
    if not (ANTEPRIME / percorso_relativo).resolve().exists():
        raise SystemExit(
            f"manca {percorso_relativo}: rigenera le figure (docs/presentazione/README.md)"
        )
    return f"<p><img src='{percorso_relativo}' width='{larghezza}'></p><p class='didascalia'>{didascalia}</p>"


def salva_fermo_innesto() -> None:
    with Image.open(CARTELLA_MEDIA / "11_innesto.gif") as gif:
        gif.seek(0)
        gif.convert("RGB").save(FERMO_INNESTO)


def riduzione(serie: dict) -> float:
    """Variazione percentuale di WindowGist contro la persistenza, sulla media dei cinque giorni."""
    return 100 * (sum(serie["H"]) / sum(serie["persistenza"]) - 1)


def periodo_confronto(numeri: dict) -> str:
    da, a = (date.fromisoformat(giorno) for giorno in numeri["periodo"])
    return f"{da:%d/%m} al {a:%d/%m/%Y}"


def in_breve(r: dict, c: dict) -> str:
    per_giorno = r["per_giorno"]
    ampio, pioggia = c["ampio"]["t2m_mae"], c["ampio"]["pioggia_brier"]
    return blocco(
        "In breve",
        [
            "WindowGist e' la finale congelata il 23/11 (<code>h_6h_5g_finale</code>, epoca 45). P e' stato ricongelato "
            "il 07/12 alle 12:02 UTC (129 impronte; D43 chiedeva entro il 20/12): la verifica prospettica lo giudica "
            "dall'emissione delle 00 UTC del 08/12/2026 al 30/04/2027; dal 01/12 al 07/12 prove a secco. Con meno di 3 GB "
            "liberi su C le prime emissioni possono restare senza previsione.",
            f"Sui due anni riservati di R, mai visti in addestramento, rispetto alla persistenza l'errore di temperatura "
            f"scende del {cifra(-riduzione(per_giorno['dominio/tutte|t2m_mae_c']), 0)}% e il Brier della pioggia del "
            f"{cifra(-riduzione(per_giorno['dominio/tutte|tp_brier']), 0)}%; la neve ha abilita' per tre giorni.",
            f"Contro ECMWF IFS alle {c['stazioni_riquadro']} stazioni delle Alpi orientali ({c['emissioni']} "
            f"retro-previsioni dal {periodo_confronto(c)}): alla pari il primo giorno "
            f"({segnato(ampio['H_contro_IFS_pct'][0])}%), poi IFS davanti: per l'occorrenza della pioggia in modo netto "
            f"({con_intervallo(pioggia['complessiva_pct'], *pioggia['complessiva_ic'])} sui cinque giorni, "
            f"{tra_quadre(pioggia['complessiva_ic' + SUFFISSO_LUNGHI])} con blocchi di 10 giorni), per la temperatura "
            f"solo in media ({con_intervallo(ampio['complessiva_pct'], *ampio['complessiva_ic'])}, ma "
            f"{tra_quadre(ampio['complessiva_ic' + SUFFISSO_LUNGHI])} con blocchi di 10 giorni, che tengono conto "
            "della correlazione fra giorni vicini). Attorno a Vigo "
            "IFS e' avanti in media, con un intervallo largo.",
            "Con INCA (analisi a 1 km di GeoSphere Austria) WindowGist toglie il 15% dell'errore di temperatura del primo giorno alle stazioni ARPAV, "
            "indipendenti da INCA: la versione con INCA non entra in P, ma gira ogni mattina accanto.",
            "La correzione locale sopra IFS (D40, fuori da P) ha superato il 03/12 la prova fissata prima dei risultati. "
            "D41 (WindowGist con INCA e le previsioni IFS come ingressi, a 1 km) ha finito la rifinitura il 06/12 alle 13:51 UTC, "
            "per arresto anticipato dopo l'epoca 39 (migliore la 9, perdita a 1 km di validazione 0,0326). Per decisione "
            "dell'autore del 06/12, nel test il rivale \u00abIFS al punto\u00bb usa l'orografia di IFS invece di quella di ERA5 "
            "(sui nodi del riquadro le due quote differiscono in media di 115 m in valore assoluto; nella prova a secco sulla "
            "validazione il MAE di IFS scende cosi' del 2,3% alle stazioni e del 4,6% ai pixel a 1 km). <b>Test unico</b> "
            "(06/12, 19:37-19:58 UTC, dopo il ricongelamento di P; 80 finestre con T0 dal 15/04 al 03/07/2026, 8 blocchi di "
            "10 giorni): <b>D41 non vince</b>. MAE di t2m sui giorni 1-5: D41 1,866 \u00b0C e IFS 1,800 alle 67 stazioni ARPAV "
            "(+3,7% [\u22127,8; +16,5]), 1,672 e 1,843 \u00b0C ai pixel INCA (\u22129,3% [\u221223,2; +7,1]): condizioni contro "
            "IFS mancate; contro la versione con INCA (2,051 e 1,873 \u00b0C sulle stesse coppie) \u22129,0% [\u221213,2; \u22124,7] "
            "alle stazioni e \u221210,8% [\u221214,3; \u22127,1] ai pixel: rispettate. Rispetto a IFS e' meglio nei giorni 1-2 e "
            "peggio nei giorni 4-5. Le corse IFS come ingressi a 1 km migliorano la versione con INCA ma non battono IFS: D41 "
            "resta un modello di ricerca, fuori da P (8 blocchi, meno dei 10 di un giudizio fermo; un solo blocco di "
            "primavera-estate).",
            "Rischi vicini: INCA v1 finisce a dicembre, la maschera nuvole Meteosat a 0 gradi e' garantita fino a marzo "
            "2027, sul disco C restavano 0,72 GiB alle 20:17 UTC del 06/12, sotto la soglia di 3 GB degli scarichi di IMERG "
            "e dei campi in quota che servono a P; verso le 20:20 UTC l'autore ha reso solo online la cartella OneDrive "
            "<code>Desktop\\Lavoro</code>, fuori dal progetto.",
        ],
    )


def cronologia() -> str:
    righe = [
        [
            "10-14/11",
            "Replica della prova in quota; stazioni come ingressi per cella (A22)",
            "rumore fra corse misurato; A22 respinta, l'autore tiene le stazioni",
        ],
        [
            "14-16/11",
            "Stazioni come punti (A23): 1.470 stazioni come token con posizione e quota",
            "vince di poco (Brier della pioggia nelle Dolomiti \u22121,27%)",
        ],
        [
            "16-20/11",
            "Corsa finale <code>h_6h_5g_finale</code>",
            "migliore all'epoca 45 (val 2,3579), vince contro la quota",
        ],
        [
            "20-23/11",
            "Estensione, R addestrata sul fold 82, prove a secco di P",
            "estensione fermata; R migliore all'epoca 35",
        ],
        [
            "23/11",
            "Congelamento; apertura unica di R (D36)",
            "117 impronte; R: \u221242% di errore di t2m e \u221255% di Brier contro la persistenza",
        ],
        [
            "24/11",
            "Verifica di P alle stazioni fissata prima di P (D37)",
            "382 stazioni del cerchio delle Dolomiti e campi neve Meteotrentino",
        ],
        [
            "25/11-02/12",
            "INCA a 1 km (A24, D38)",
            "griglia grossa peggiore della finale; uscite a 1 km migliori alle ARPAV nei giorni 1-3 (significativo nei giorni 1-2, D44)",
        ],
        [
            "01/12",
            "Inizio di P, a secco fino al nuovo congelamento (D43)",
            "prima emissione persa (cinque slot IMERG mancanti alla NASA)",
        ],
        [
            "02/12",
            "Versione con INCA accanto a P (D39); ingressi GeoSphere e pioggia delle stazioni corretti; correzione locale sopra IFS (D40)",
            "119 impronte (<code>2af614b</code>), previsioni di finale e sicurezza identiche",
        ],
        [
            "03/12",
            "Prova pre-registrata della correzione locale (D40); piano di D41: WindowGist con INCA e previsioni IFS come ingressi, a 1 km",
            "la correzione batte IFS: t2m \u221234,5%, Brier della pioggia \u221253,2%",
        ],
        [
            "04/12",
            "Archivio quotidiano delle corse C-LAEF a 1 km sulle Dolomiti (D42)",
            "un concorrente a 1 km per il confronto dal vivo",
        ],
        [
            "05-06/12",
            "Correzioni della revisione del codice del 03/12 (R01-R21) e revisione avversaria; congelamento di P entro il 20/12 (D43); intervalli jackknife-t (D44)",
            "correzioni con i test, ricongelamento a fine revisione, deciso per la sera del 06/12; verifica di P a blocchi di 10 giorni di emissione e test unico di D41 a blocchi di 10 giorni (8 blocchi, confermati "
            "dall'autore il 06/12 dopo aver valutato quelli di 5); verita' alle stazioni con medie orarie (ARPAV, MeteoSvizzera) "
            "all'istante, dalla media delle due ore attorno allo slot (06/12); rifinitura di D41 finita il 06/12 alle 13:51 UTC "
            "per arresto anticipato dopo l'epoca 39 (migliore la 9, perdita a 1 km di validazione 0,0326); prova a secco del test "
            "sulla validazione riuscita (16:13-16:19 UTC), rifatta col rivale sull'orografia di IFS (18:48-18:55 UTC); suite "
            "completa dei test (16:47-17:23 UTC): 124 file, verdi tranne il controllo del congelamento di P, atteso prima del "
            "ricongelamento; giro 5 della revisione corretto, giro 6 fatto",
        ],
        [
            "06/12 sera",
            "Ricongelamento di P (D43); test unico di D41",
            "P ricongelato alle 19:35 UTC: 128 impronte (<code>38fd619</code>), conta dall'emissione del 07/12; D41 (19:37-19:58 UTC) "
            "non vince: meglio della versione con INCA, non di IFS",
        ],
    ]
    return "<h2>Dal 10/11 a oggi</h2>" + tabella(["Date", "Cosa", "Esito"], righe)


def modello() -> str:
    return (
        "<h2>Il modello congelato</h2>"
        "<p><code>h_6h_5g_finale</code> (<code>configs/h_6h_5g_finale.yaml</code>), epoca 45 del fold 94, validazione 2,3579, "
        "10,56 milioni di parametri. Prevede 20 passi di 6 ore (5 giorni) di temperatura, pioggia, neve (con le probabilita' "
        "di neve fresca oltre 1, 10 e 20 mm in 24 h), nuvolosita' e vento su 261 \u00d7 401 celle da 0,25 gradi, con "
        "attenzione alle Dolomiti e a Vigo di Cadore (951 m). In esercizio legge solo dati gia' pubblicati: le ultime 21 "
        "analisi IFS corrette verso ERA5, la pioggia IMERG Late, le nuvole Meteosat, la neve VIIRS di NOAA-20 e 1.470 "
        "stazioni. Accanto gira la rete di sicurezza <code>h_6h_5g_base40</code>. Una previsione richiede meno di due minuti "
        "sul portatile. Ricetta completa in <code>docs/WINDOWGIST.md</code>, sezione 0.</p>"
        + figura(
            "../media/03_idea.png",
            "Lo schema della presentazione: cosa impara, cosa legge ogni mattina, cosa produce (l'ultima previsione dal vivo quando la figura e' stata rifatta, con la sua data).",
            620,
        )
        + figura(
            "../media/08_curva_apprendimento.png",
            "Curva di apprendimento della finale: perdita di addestramento e di validazione per epoca, con l'epoca 45 congelata.",
            620,
        )
    )


def sezione_r(r: dict) -> str:
    per_giorno = r["per_giorno"]
    campi = r["aggregati"]["campi_meteotrentino|tutti|1mm|giorno_1|riga_765"]
    stima_era5 = r["aggregati"][
        "stima|ERA5_come_probabilita|campi_meteotrentino|tutti|1mm|giorni_1-5"
    ]
    t2m = per_giorno["dominio/tutte|t2m_mae_c"]
    brier = per_giorno["dominio/tutte|tp_brier"]
    righe = []
    for nome, serie, cifre in (
        ("Errore di t2m sul dominio (\u00b0C)", t2m, 2),
        ("Brier della pioggia sul dominio", brier, 3),
    ):
        for chiave, etichetta in (
            ("H", "WindowGist"),
            ("persistenza", "persistenza"),
            ("climatologia", "climatologia"),
        ):
            righe.append(
                [f"{nome}: {etichetta}" if chiave == "H" else etichetta]
                + [cifra(valore, cifre) for valore in serie[chiave]]
            )
    righe.append(
        ["Abilita' della neve \u2265 1 mm nelle Dolomiti, contro ERA5 (BSS)"]
        + [cifra(valore) for valore in r["soglie_era5"]["dolomiti/tutte|1"]["bss"]]
    )
    righe.append(
        ["Abilita' della neve \u2265 1 mm ai campi Meteotrentino (BSS)"]
        + [cifra(valore) for valore in r["campi_meteotrentino"]["tutti|1"]["H"]]
    )
    return (
        "<h2 class='pagina'>R: due anni mai visti</h2>"
        "<p>La stessa ricetta addestrata solo fino a febbraio 2023 (fold 82, epoca 35) sul periodo riservato dal 01/10/2023 "
        "al 30/09/2025: 726 previsioni delle 00 UTC con ingressi ERA5, aperte una volta il 23/11 (D36), contro ERA5, la "
        "persistenza diurna e la climatologia dell'addestramento; la neve anche contro i campi Meteotrentino negli inverni "
        "2023/24 e 2024/25.</p>"
        + tabella(["Metrica", *GIORNI], righe)
        + f"<p>Sui cinque giorni, rispetto alla persistenza, l'errore di temperatura scende del {cifra(-riduzione(t2m), 0)}% e "
        f"il Brier della pioggia del {cifra(-riduzione(brier), 0)}%. La neve ha abilita' chiara per tre giorni, poi si perde; ai campi "
        f"Meteotrentino il primo giorno vale {cifra(campi['BSS_H'][0])}, piu' dello {cifra(campi['BSS_ERA5_si_no'][0])} di ERA5 "
        "contata si'/no, che il Brier penalizza: resa probabilita', ERA5 farebbe circa "
        f"{cifra(stima_era5['soluzioni'][0]['BSS'])} (stima), quindi WindowGist non supera la rianalisi da cui ha imparato.</p>"
        + figura(
            "../media/09_r_temperatura.png",
            "Errore di temperatura per giorno su R: WindowGist, persistenza e climatologia, sul dominio e nelle Dolomiti.",
            560,
        )
        + figura(
            "../media/09_r_neve.png",
            "Abilita' della neve fresca per soglia contro ERA5 nelle Dolomiti e ai campi Meteotrentino; bande al 95% con bootstrap a blocchi; "
            "tratteggio: ERA5 contata si'/no.",
            560,
        )
    )


def sezione_ifs(c: dict) -> str:
    def riga(nome: str, numeri: dict, cifre: int) -> list[str]:
        celle = [
            f"{cifra(h, cifre)} / {cifra(ifs, cifre)}<br>{con_intervallo(valore, basso, alto)}"
            for h, ifs, valore, basso, alto in zip(
                numeri["per_modello"]["H"],
                numeri["per_modello"]["IFS"],
                numeri["H_contro_IFS_pct"],
                *numeri["H_contro_IFS_ic"],
                strict=True,
            )
        ]
        return [
            nome,
            *celle,
            con_intervallo(numeri["complessiva_pct"], *numeri["complessiva_ic"])
            + f"<br>10 giorni: {tra_quadre(numeri['complessiva_ic' + SUFFISSO_LUNGHI])}",
        ]

    reti = ", ".join(
        f"{NOMI_RETI.get(nome, nome)} {numero}"
        for nome, numero in sorted(c["reti"].items(), key=lambda voce: -voce[1])
    )
    righe = [
        riga(
            f"Alpi orientali ({c['stazioni_riquadro']}), MAE di t2m (\u00b0C)",
            c["ampio"]["t2m_mae"],
            2,
        ),
        riga("Alpi orientali, Brier della pioggia a 6 h", c["ampio"]["pioggia_brier"], 3),
        riga("Attorno a Vigo (3), MAE di t2m (\u00b0C)", c["vigo"]["t2m_mae"], 2),
        riga("Attorno a Vigo, Brier della pioggia a 6 h", c["vigo"]["pioggia_brier"], 3),
    ]
    return (
        "<h2>Contro ECMWF IFS alle stazioni</h2>"
        f"<p>{c['emissioni']} retro-previsioni della finale dal {periodo_confronto(c)}, con gli ingressi dell'esercizio e "
        "mai viste in addestramento, contro la corsa IFS delle 00 UTC alla stessa scadenza; stesso prodotto al punto "
        f"(bilineare e gradiente verso la quota della stazione) per i due. Stazioni del riquadro delle Dolomiti: {reti}; "
        f"a Vigo {', '.join(c['stazioni_vigo'])}. Script <code>scripts/presentazione/confronto_ifs.py</code>.</p>"
        + tabella(
            ["Gruppo e metrica"]
            + [f"{giorno}<br>WindowGist / IFS" for giorno in GIORNI]
            + ["giorni 1-5"],
            righe,
        )
        + "<p class='didascalia'>Variazione = errore di WindowGist / errore di IFS \u2212 1: negativa = WindowGist meglio. Intervalli al 95% "
        "jackknife-t a blocchi di 5 giorni (ricalcolati il 05/12/2026; al 02/12 erano percentili del bootstrap a blocchi); per i "
        "giorni 1-5 anche a blocchi di 10 giorni (seconda riga), perche' i blocchi di 5 giorni vicini sono correlati (D44): "
        "una differenza e' netta solo se l'intervallo esclude lo zero con entrambi.</p>"
        "<p>Sulle Alpi orientali WindowGist e IFS sono alla pari il primo giorno, per la temperatura e per l'occorrenza della "
        "pioggia; dal secondo giorno IFS va avanti e lo scarto cresce con la scadenza. Sui cinque giorni IFS e' meglio per "
        "l'occorrenza della pioggia anche con blocchi di 10 giorni, per la temperatura solo in media: con blocchi di 10 "
        "giorni l'intervallo comprende lo zero. Attorno a Vigo IFS e' avanti in media, "
        "ma con tre stazioni l'intervallo comprende lo zero, e lo scarto segue il tempo: fino al 19/11 l'errore di WindowGist era "
        "piu' alto di quello di IFS del 46,5% [+16,5; +84,3], nei giorni freddi dal 20 al 27/11 piu' basso del 30% (8 emissioni: troppo poche per un intervallo). Con i soli "
        "45 giorni fino al 19/11 il vantaggio di IFS a Vigo sembrava netto: e' il motivo per cui si riportano intervalli e "
        "sottoperiodi.</p>"
        + figura(
            "../media/10_confronto_ampio.png",
            "Alpi orientali: errore relativo di WindowGist contro IFS per giorno, temperatura e pioggia.",
            560,
        )
        + figura(
            "../media/10_confronto_vigo.png", "Le tre stazioni di fondovalle attorno a Vigo.", 560
        )
    )


def sezione_innesto() -> str:
    errore = carica("innesto_errore_per_giorno.json")
    vigo = errore["controlli"]["entro_10_km_da_vigo"]
    era5 = errore["controlli"]["ingressi_era5"]

    def variazioni(voce: dict) -> list[str]:
        """Variazione per giorno con l'intervallo, in grassetto se l'intervallo esclude lo zero."""
        return [
            f"<b>{segnato(valore)}%</b> [{segnato(basso)}; {segnato(alto)}]"
            if esclude
            else con_intervallo(valore, basso, alto)
            for valore, (basso, alto), esclude in zip(
                voce["variazione_pct"], voce["intervallo_pct"], voce["esclude_zero"], strict=True
            )
        ]

    righe = [
        [f"ARPAV ({errore['stazioni']}), variazione", *variazioni(errore)],
        [
            "ARPAV, MAE con INCA / finale (\u00b0C)",
            *(
                f"{cifra(con)} / {cifra(senza)}"
                for con, senza in zip(
                    errore["mae_1km_con_inca_c"], errore["mae_28km_al_punto_c"], strict=True
                )
            ),
        ],
        [f"Entro 10 km da Vigo ({vigo['stazioni']}), variazione", *variazioni(vigo)],
    ]
    return (
        "<h2 class='pagina'>INCA a 1 km</h2>"
        "<p>INCA, l'analisi a 1 km di GeoSphere Austria, e' una fonte di WindowGist sul riquadro attorno a Vigo (172 \u00d7 203 pixel da 1 km): "
        "t2m, td2m, vento e radiazione entrano a 1 km e diventano token da 4 km che in ogni blocco d'attenzione si scambiano informazioni con i token della griglia da 28 km; la rete scrive anche uscite a 1 km di t2m, td2m, u10 e v10 "
        "per le 20 scadenze, ancorate alla persistenza diurna di INCA. 13,43 milioni di parametri; 76 epoche in 140 ore, "
        "migliore all'epoca 52, fermata a mano il 02/12.</p>"
        + figura(
            "punto_innesto.png",
            "La previsione del 02/12 00 UTC sulla griglia da 28 km della versione congelata e a 1 km con INCA, con la serie a Vigo (primo fotogramma della GIF della presentazione).",
            600,
        )
        + "<h3>Uscite a 1 km alle stazioni (ingressi IFS, come in esercizio)</h3>"
        + tabella(["Stazioni", *GIORNI], righe)
        + "<p class='didascalia'>Temperatura a 1 km della versione con INCA contro il prodotto al punto della finale, 200 finestre dal 06/02 "
        "al 28/03/2026, intervalli al 95% jackknife-t a blocchi di 5 giorni (ricalcolati il 05/12/2026; col percentile del bootstrap "
        "del 02/12 alle ARPAV escludeva lo zero anche il giorno 3); in grassetto gli intervalli che escludono lo zero. ARPAV non entra in INCA: "
        "e' l'unica rete indipendente.</p>"
        "<ul>"
        "<li>Il guadagno viene dall'ancora INCA, che non risente dello scarto fra ingressi IFS ed ERA5: con ingressi ERA5 "
        "le uscite a 1 km e la finale si equivalgono (ARPAV giorno 1 "
        f"{con_intervallo(era5['variazione_pct'][0], *era5['intervallo_pct'][0])}). Vale quindi in esercizio, dove gli "
        "ingressi sono IFS.</li>"
        "<li>Attorno a Vigo INCA stessa e' troppo calda di 1,07 \u00b0C e le uscite a 1 km ne ereditano lo scarto: li' il guadagno "
        "resta nel rumore.</li>"
        "<li>La griglia da 28 km della versione con INCA perde contro la finale (regola del 02/11, ingressi IFS): frazione di neve sul "
        "dominio +1,07% [+0,11; +2,03], quantita' di pioggia nelle Dolomiti +1,92% [+0,35; +3,52], teste di neve nelle "
        "Dolomiti al giorno 1 +7,5% (1 mm) e +11,0% (10 mm). Non si adotta (D38).</li>"
        "<li><b>D39</b>: P resta sulla finale; dal 02/12 la versione con INCA (epoca 52) gira ogni giorno accanto, fuori da P, e salva i "
        "campi a 1 km e la serie a 1 km di Vigo.</li>"
        "<li><b>Contro IFS</b> (test unico di D41, 06/12: 80 finestre dal 15/04 al 03/07/2026, ingressi come in esercizio, verita' "
        "alle ARPAV all'istante): MAE di t2m sui giorni 1-5 alle 67 stazioni ARPAV 2,051 \u00b0C per la versione con INCA, "
        "1,800 per IFS e 1,866 per D41; ai pixel INCA 1,873, 1,843 e 1,672. Le corse IFS come ingressi a 1 km migliorano "
        "la versione con INCA ma non battono IFS (In breve, punto 5).</li>"
        "</ul>"
    )


def sezione_p() -> str:
    return (
        "<h2 class='pagina'>P in esercizio</h2>"
        "<ul>"
        "<li>La giornata (<code>\\dwf\\giornata_p</code>, ogni giorno alle 09:30 UTC e, dal 07/12, di nuovo alle "
        "13:30 per cio' che manca) verifica le 128 impronte del "
        "congelamento, aggiorna gli ingressi, calcola finale, sicurezza e versione con INCA e salva la serie a Vigo e i campi del "
        "riquadro delle Dolomiti; le previsioni calcolate in ritardo sono segnate <code>in_ritardo</code>.</li>"
        "<li><b>Ricongelamento</b> (decisione dell'autore del 06/12): P e' stato ricongelato a mano il 06/12 alle 19:35 UTC "
        "(128 impronte, <code>38fd619</code>), dopo le correzioni del giro 5 della revisione, la nuova prova a secco del test "
        "di D41 e i test, e di nuovo il 07/12 alle 12:02 UTC (129 impronte, <code>2e25564</code>) dopo dati-07, nucleo-02, "
        "l'opzione di INCA negli stessi blocchi (D45) e la giornata di P che cede la memoria alla corsa D45: conta "
        "dall'emissione delle 00 UTC del 08/12/2026 al 30/04/2027. Con meno di 3 GB liberi su C "
        "gli scarichi di IMERG e dei campi in quota non partono e le prime emissioni possono restare senza previsione; il "
        "piano le ritenta per 14 giorni. La neve guarda il disco solo ogni 25 giorni elaborati: il suo aggiornamento "
        "giornaliero continua.</li>"
        "<li><b>Prima emissione persa</b> (01/12 00 UTC): cinque slot IMERG Late (24/11 12, 25/11 18, 26/11 00, 26/11 18, "
        "27/11 00) non sono nel catalogo NASA; dal 27/11 al 01/12 le giornate si erano anche fermate per la memoria "
        "impegnata oltre l'85% dall'addestramento della versione con INCA. L'emissione del 02/12 e' stata calcolata in ritardo.</li>"
        "<li><b>Ingressi corretti il 02/12</b>: GeoSphere mancava dal 26/11 (sette stazioni con piu' valori che istanti "
        "toglievano tutta la rete, <code>e56df00</code>); la pioggia di Bolzano mancava dal 15/11 e quella DWD allo slot "
        "dell'emissione (<code>90c8138</code>). Il 02/12 1.357 stazioni su 1.470 avevano la pioggia nell'ultimo slot. Sulla "
        "previsione del 02/12 la differenza di t2m nel cerchio delle Dolomiti e' 0,02-0,04 \u00b0C.</li>"
        "<li><b>Buchi rimasti</b> nello store recente delle stazioni: pioggia di Bolzano 15-24/11, ARPAV 06-11/11. "
        "Riducono le coppie del confronto con IFS, non toccano P; per riempirli servono nuovi download.</li>"
        "<li>Il giudizio vero e' la verifica di P fino al 30/04/2027; il primo rapporto, a gennaio, ha meno di 10 blocchi ed "
        "e' indicativo: verifica contro ERA5 sul cerchio delle Dolomiti, alle 382 stazioni e ai campi neve Meteotrentino, con "
        "IFS, persistenza e climatologia come riferimenti e intervalli jackknife-t a blocchi di 10 giorni di emissione (D44).</li>"
        "<li><b>Verita' alle stazioni</b> (decisione dell'autore del 06/12, prima del test di D41): per il test di D41 e per la "
        "verifica di P, alle stazioni con medie orarie (ARPAV, MeteoSvizzera) la temperatura vera e' il valore all'istante "
        "stimato dalla media delle due ore attorno allo slot; in primavera-estate la media dell'ora precedente si scostava "
        "dall'istante di \u22120,9 K alle 06 UTC e di +0,8 K alle 18 UTC. I numeri gia' pubblicati restano con la verita' di "
        "allora.</li>"
        "</ul>"
    )


def sezione_correzione() -> str:
    return (
        "<h2>Correzione locale sopra IFS (D40, fuori da P)</h2>"
        "<p>Le prime verifiche alle stazioni mettevano WindowGist dietro IFS dal giorno 4, nelle valli basse e su pioggia e neve. "
        "L'autore ha deciso di usare le previsioni IFS come ingressi di una correzione statistica, solo per questo "
        "prodotto: P non le usa.</p>"
        "<ul>"
        "<li><b>Dati</b>: corse IFS delle 00 UTC dal 29/02/2024 (+6...+120 h; t2m, tcc, u10, v10, tp, sf) sul riquadro "
        "dei file delle Dolomiti, dalla copia di ECMWF Open Data del Planetary Computer (il 03/12 il mirror AWS rispondeva 503 all'85% delle richieste), circa "
        "37 KB a corsa; tcc e sf solo dal 21/11/2025 (<code>scripts/scarica_storico_ifs.py</code>).</li>"
        "<li><b>Regola fissata prima dei risultati</b>: origine mobile mensile dal 01/09/2025 al 30/11/2026; la correzione "
        "vince se, su tutte le stazioni con dati (382 nell'elenco), l'errore di t2m dei giorni 1-5 e il Brier della pioggia a 6 h sono piu' bassi "
        "di IFS con intervalli al 95% (bootstrap a blocchi di 5 giorni) che escludono lo zero, e nessuna fascia di quota "
        "ha un errore di t2m oltre il 2% sopra IFS. Pioggia a 24 h e campi neve sono descrittivi.</li>"
        "<li><b>Revisione della sera del 02/12</b>, prima di ogni risultato: soglia di 0,1 mm resa esatta su dati float32; "
        "varianti base e ricca, scelte sui mesi di sviluppo gennaio-agosto 2025 (<code>scripts/correzione_locale.py</code>).</li>"
        "<li><b>Esito (03/12)</b>: 989 corse IFS dal 29/02/2024 al 28/11/2026, 15 mesi di prova (09/2025-11/2026), varianti "
        "ricche scelte sui mesi di sviluppo. La correzione batte IFS con la regola: errore di t2m dei giorni 1-5 da 2,218 a "
        "1,452 \u00b0C (\u221234,5% [\u221236,6; \u221232,2]), Brier della pioggia a 6 h da 0,183 a 0,086 (\u221253,2% "
        "[\u221255,7; \u221250,9]), meglio in ogni fascia di quota. IFS entra come prodotto al punto grezzo (t2m con bias di "
        "\u22120,64 \u00b0C, pioggia contata si'/no): buona parte del guadagno e' taratura. Farla girare ogni giorno accanto "
        "a P resta una scelta dell'autore.</li>"
        "</ul>"
    )


def rischi() -> str:
    righe = [
        [
            "INCA v1 finisce a dicembre 2026",
            "la versione con INCA perde il suo ingresso e l'ancora a 1 km",
            "serve INCA v2 in tempo reale, col raccordo v2-v1 ristimato sull'intera sovrapposizione",
        ],
        [
            "Maschera nuvole Meteosat a 0 gradi garantita fino a fine marzo 2027",
            "le nuvole sono un ingresso di P",
            "ripiego da decidere entro il 28/02/2027",
        ],
        [
            "Slot IMERG Late mancanti alla NASA",
            "un'emissione persa (01/12, ora fra le prove a secco)",
            "rilanciare <code>scarica_imerg.py</code> fra qualche giorno; se gli slot arrivano, <code>giornata_p.ps1 -Da 2026-12-01</code>",
        ],
        [
            "Disco C: 0,72 GiB liberi alle 20:17 UTC del 06/12 (1,40 alle 17:37, 4 GB la sera del 02/12); "
            "il file di paging di Windows e' cresciuto a circa 60 GB",
            "sotto 3 GB si fermano gli scarichi di IMERG e dei campi in quota: le emissioni senza ingressi completi non si "
            "calcolano (la neve guarda il disco solo ogni 25 giorni elaborati e continua); aspettano lo spazio anche le 15 "
            "corse IFS del 2025",
            "verso le 20:20 UTC l'autore ha reso solo online la cartella OneDrive <code>Desktop\\Lavoro</code>, fuori dal progetto; nessun dato del progetto cancellato",
        ],
        [
            "Memoria impegnata alta",
            "dal 27/11 al 01/12 le giornate si sono fermate",
            "niente addestramenti accanto a P",
        ],
        [
            "Neve da satellite: Suomi NPP ha smesso il 02/11, in esercizio NOAA-20 (VJ110C1)",
            "la neve e' un ingresso di P",
            "ripieghi verificati: NOAA-21 (VJ210C1), poi MODIS (MOD10C1)",
        ],
    ]
    return "<h2 class='pagina'>Rischi e scadenze</h2>" + tabella(
        ["Rischio", "Effetto", "Cosa si fa"], righe
    )


def prossimi_passi() -> str:
    voci = [
        "Nuovo render della presentazione (diapositiva 13 con l'esito del test di D41, date di P dal 07/12) e di questo punto.",
        "Con il disco di nuovo sopra 3 GB: le ore MeteoSvizzera prima del 2018 nello store delle stazioni e le 15 corse "
        "IFS mancanti del 2025 (ora che il test di D41 e' fatto, non ne cambiano piu' le finestre).",
        "Decidere se far girare ogni giorno la correzione locale (D40).",
        "Scrivere il rapporto di R (i numeri sono in <code>docs/presentazione/media/risultati_r.json</code>).",
        "Primo rapporto di P a gennaio 2027, indicativo (meno di 10 blocchi).",
        "Versione con INCA a senso unico (scambio solo dalla griglia da 28 km a quella fine) sopra la finale congelata, dopo P o in una copia separata; correzione del caldo di INCA "
        "nelle valli del Cadore, per esempio con le ARPAV come secondo bersaglio; INCA v2 in tempo reale.",
        "Ripiego della maschera nuvole Meteosat entro il 28/02/2027.",
    ]
    return "<h2>Prossimi passi</h2><ol>" + "".join(f"<li>{voce}</li>" for voce in voci) + "</ol>"


def fonti() -> str:
    voci = [
        "<code>agent/STATE.md</code> e <code>agent/todo.md</code> (stato del 06/12); <code>agent/DECISIONS.md</code> (D36-D44)",
        "<code>agent/research/2026-12-02_innesto_inca_esito.md</code> (INCA)",
        "<code>datasets/valutazioni_corse_ifs/esito_test.json</code> (test unico di D41, 06/12)",
        "<code>docs/presentazione/media/risultati_r.json</code> (R) e <code>confronto_ifs.json</code> (IFS)",
        "<code>docs/WINDOWGIST.md</code>, <code>docs/OPERATIVITA.md</code>, <code>docs/STORIA_DEL_PROGETTO.md</code>",
        "La presentazione in inglese: <code>docs/presentazione/deep_weather_forecasting.pptx</code> e le note del relatore",
    ]
    return "<h2>Fonti</h2><ul>" + "".join(f"<li>{voce}</li>" for voce in voci) + "</ul>"


def html(r: dict, c: dict) -> str:
    return (
        "<html><head><meta charset='utf-8'><title>Punto della situazione al 06/12/2026</title>"
        f"<style>{STILE_RAPPORTO}</style></head><body>"
        "<h1>Deep Weather Forecasting \u00b7 WindowGist</h1>"
        "<p class='meta'>Punto della situazione al 06/12/2026 \u00b7 aggiorna quello del 02/12, che seguiva quello del "
        "10/11/2026 \u00b7 Gabriele Laguna</p>"
        + in_breve(r, c)
        + cronologia()
        + modello()
        + sezione_r(r)
        + sezione_ifs(c)
        + sezione_innesto()
        + sezione_p()
        + sezione_correzione()
        + rischi()
        + prossimi_passi()
        + fonti()
        + "</body></html>"
    )


def main() -> None:
    ANTEPRIME.mkdir(parents=True, exist_ok=True)
    salva_fermo_innesto()
    USCITA_HTML.write_text(
        html(carica("risultati_r.json"), carica("confronto_ifs.json")), encoding="utf-8"
    )
    print(USCITA_HTML)


if __name__ == "__main__":
    main()
