# Progettazione e valutazione di un'architettura efficiente per la previsione meteorologica regionale state of the art, con particolare attenzione nel considerare il cambiamento climatico, osservando le parti deboli come nevosità e le situazioni montanare a maggiore rischio.

Ricerca autonoma (titolo di lavoro per una possibile tesi triennale in ingegneria informatica e
intelligenza artificiale): "state of the art" e' l'obiettivo, non un primato dimostrato.
**WindowGist** e' una rete neurale scritta da zero che prevede il tempo a 6 ore per 5 giorni sul
dominio euro-atlantico, con attenzione alla neve e alle Dolomiti, e gira su un portatile.

![Schema di WindowGist: tre griglie di ingressi reali, token, blocchi d'attenzione, uscite](image/README/architettura.gif)

*Schema animato della rete (ricetta di A27): ingressi reali del 12/03/2026, token come medie
4 x 4 degli stessi campi, blocchi con finestra locale 8 x 8 e passo globale (le linee sono esempi,
non pesi misurati), 20 scadenze in uscita.*

## In breve

- **Cosa prevede**: temperatura a 2 m, pioggia (probabilita' e quantita'), neve (frazione e
  probabilita' di neve fresca >= 1/10/20 mm in 24 h), nuvolosita' e vento a 10 m, ogni 6 ore da +6 a
  +120 h, con un'incertezza per ogni valore; nelle Dolomiti anche a 1 km (temperatura, punto di
  rugiada, vento).
- **Da dove impara**: 24 anni di ERA5 (2002-2026), la rianalisi di Copernicus.
- **Cosa usa per prevedere**: solo dati che esistono all'emissione (regola D6): analisi ECMWF IFS,
  pioggia NASA IMERG, nuvole Meteosat, neve da satellite, 1.501 stazioni e l'analisi INCA a 1 km.
  Mai previsioni di altri modelli: IFS e' il rivale, non un ingresso.
- **Come**: una sola rete (`window_gist`, circa 13,9 milioni di pesi) legge tre griglie insieme,
  globale a 2 gradi, regionale a 0,25 gradi e INCA a 1 km, con gli stessi blocchi d'attenzione.

## Il dataset

Otto fonti pubbliche, tutte riportate sulla griglia ERA5 del dominio o lette come punti. Qui sotto
gli strati veri di un istante della validazione, con il ritardo misurato di ogni fonte in tempo
reale: i sei della griglia regionale si fondono in un solo ingresso, stazioni e INCA restano a parte.

![Gli strati di dati reali che WindowGist riceve, impilati e poi fusi](image/README/dati_strati.gif)

**Tre griglie, una rete.** La griglia globale a 2 gradi porta le correnti oltre il bordo
occidentale del dominio (40 W); quella regionale a 0,25 gradi e' la griglia delle previsioni, con
le stazioni di cinque reti; INCA (GeoSphere Austria) da' il dettaglio a 1 km sulle Dolomiti.

![Le tre griglie nello stesso istante: globale, regionale con le stazioni, INCA a 1 km](image/README/dati_griglie.png)

**Periodi e ritardi.** Ogni barra va dal primo all'ultimo istante con dati negli store del
progetto; a destra il ritardo con cui la fonte arriva in tempo reale. In basso la divisione del
fold usato per addestrare: 35.120 finestre dal 2002 al 24/01/2026, poi 200 di validazione
(febbraio-marzo 2026, con le analisi IFS vere come ingressi) e 320 di test.

![Copertura temporale delle fonti, ritardi in tempo reale e divisione addestramento, validazione, test](image/README/dati_fonti.png)

**Una finestra.** Ogni previsione legge 21 istanti a 6 ore (5 giorni e 6 ore) e scrive 20
scadenze. All'emissione alcune fonti non sono ancora uscite: mancano gli ultimi due istanti di IMERG
e la neve da satellite e' l'ultima mappa serena di almeno due giorni prima. In addestramento questi
buchi si simulano a caso (da 1 a 3 istanti di IMERG, neve vecchia di 1 o 2 giorni).

![La finestra di una previsione: istanti d'ingresso per fonte e scadenze in uscita](image/README/dati_finestra.png)

**Canali.** Per cella della griglia regionale 760 canali (18 campi su 21 istanti, tendenze,
correzione IFS -> ERA5 per mese e ora, pioggia e nuvole osservate con la loro disponibilita',
geometria solare, rilievo); 339 per cella della griglia globale, 212 per pixel INCA e un token per
stazione.

![Canali d'ingresso per gruppo e per griglia](image/README/dati_canali.png)

Dettagli: [docs/WINDOWGIST.md](docs/WINDOWGIST.md) (ricetta), [docs/OPERATIVITA.md](docs/OPERATIVITA.md)
(fonti, licenze, raccolta in tempo reale), [docs/INGESTION.md](docs/INGESTION.md) (da GRIB a Zarr).
Le figure si rigenerano con `scripts/presentazione/figure_dati.py --readme`,
`gif_dati.py --readme` e `gif_schema_rete.py --readme`.

## Stato attuale (21/12/2026)

- **In addestramento: A27** ([configs/h_6h_5g_grezzi_globale.yaml](configs/h_6h_5g_grezzi_globale.yaml)),
  la ricetta di D46 (analisi IFS grezze come ingressi, con accanto la correzione IFS -> ERA5 per
  cella, mese e ora) piu' la griglia globale a 2 gradi; INCA a 1 km sta negli stessi blocchi.
  Gira sulla GPU integrata del portatile dal 19/12 ed e' all'epoca 8 di al piu' 200 (arresto dopo 30
  epoche senza miglioramento); migliore perdita di validazione finora 3,5359, all'epoca 7. Sono numeri
  intermedi: il giudizio si decide a fine corsa.
- **Ingestione dei dati di A27 completa** (19/12): ERA5 regionale e globale, campi in quota,
  accumuli a 6 ore, IMERG, nuvole, neve da satellite, stazioni, INCA v1, analisi IFS e differenze
  IFS - ERA5 ([agent/todo.md](agent/todo.md)).
- **Verifica dal vivo (P)**: quella del modello di novembre e' chiusa senza emissioni verificate
  (D48, 11/12); la prossima parte con A27, dopo il suo giudizio.
- **Cosa si e' misurato col modello di novembre** (`h_6h_5g_finale`, dettagli in
  [docs/WINDOWGIST.md](docs/WINDOWGIST.md), sezione 0): sui due anni riservati (10/2023-09/2025, aperti una
  volta) -42% di errore di temperatura e -55% di Brier della pioggia rispetto alla persistenza;
  contro ECMWF IFS alle 423 stazioni delle Alpi orientali alla pari il primo giorno, poi IFS davanti;
  con INCA, alle stazioni ARPAV indipendenti, la temperatura a 1 km sbaglia il 15% e l'11% in meno
  del prodotto al punto della griglia da 28 km nei giorni 1 e 2.

Piano e decisioni in [agent/todo.md](agent/todo.md), storia in
[docs/STORIA_DEL_PROGETTO.md](docs/STORIA_DEL_PROGETTO.md), presentazione (in inglese, con le note
del relatore) in [docs/presentazione/](docs/presentazione/README.md).

## Come si usa

Python 3.12 e [`uv`](https://docs.astral.sh/uv/). Due ambienti: `.venv` (CPU: dati, test,
valutazioni) e `.venv-xpu` (addestramento sulla GPU integrata).

```powershell
uv sync                                              # ambiente .venv
.\.venv\Scripts\python.exe -m pytest -q tests        # test
.\.venv-xpu\Scripts\python.exe -u scripts\train_model.py --config configs\h_6h_5g_grezzi_globale.yaml --fold 94 --device xpu [--resume]
```

Su questo portatile l'addestramento di A27 passa da un involucro che limita la memoria
dell'allocatore della GPU ([agent/todo.md](agent/todo.md)). Le credenziali (CDS, Earthdata) stanno
in un `.env` non versionato nella radice. La radice dei dati
e' `datasets/` e non `data/`: su Windows `data` coinciderebbe con la cartella `Data/` gia' nel
repository. Tutti gli script, per scopo: [docs/SCRIPT.md](docs/SCRIPT.md).

## Documentazione

| File | Contenuto |
|---|---|
| [docs/WINDOWGIST.md](docs/WINDOWGIST.md) | ricetta corrente: ingressi, rete, addestramento, valutazione, risultati |
| [docs/window_gist_architettura.md](docs/window_gist_architettura.md) | perche' l'architettura `window_gist` |
| [docs/OPERATIVITA.md](docs/OPERATIVITA.md) | esercizio in tempo reale, fonti di dati, regole della verifica P |
| [docs/STORIA_DEL_PROGETTO.md](docs/STORIA_DEL_PROGETTO.md) | come si e' arrivati qui, decisioni e lezioni |
| [docs/SCRIPT.md](docs/SCRIPT.md) | tutti gli script, per scopo |
| [agent/research/](agent/research/) | rapporti datati di ogni esperimento e decisione |
| [docs/RESEARCH.md](docs/RESEARCH.md), [docs/ESPERIMENTI.md](docs/ESPERIMENTI.md) | stato dell'arte letto e bracci sperimentali |
| [docs/INGESTION.md](docs/INGESTION.md), [docs/NEARTIME.md](docs/NEARTIME.md) | ingestione di ERA5 e fonti quasi in tempo reale |

Il modello di agosto 2026 (`GlobalContextNet`, 3 giorni da ERA5, superato da WindowGist) e' descritto
in [docs/PLAN.md](docs/PLAN.md), [docs/PROGRESS.md](docs/PROGRESS.md) e nella storia del progetto;
la sua versione completa di questo README e' nella cronologia git.

## Licenza

Vedi [LICENSE](LICENSE). Dati: ERA5 con licenza Copernicus; IFS open data CC BY 4.0; IMERG e neve
da satellite NASA; INCA GeoSphere Austria CC BY 4.0; stazioni ARPAV, GeoSphere, MeteoSvizzera, DWD
CC BY, Bolzano CC0. Dettagli in [docs/OPERATIVITA.md](docs/OPERATIVITA.md), sezione 3.
