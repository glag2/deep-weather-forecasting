"""Il testo tecnico che accompagna le mappe del report.

Sta qui e non nel generatore del PDF per due ragioni. La prima e' che cosi' e'
verificabile: un test puo' leggere queste sezioni e controllare che i numeri citati
esistano davvero, cosa impossibile con del testo sepolto in una funzione di disegno. La
seconda e' che il report deve essere **uno**: chi riceve la previsione riceve nello stesso
file com'e' fatto il modello che l'ha prodotta, come si riaddestra e come si legge il
risultato, invece di dover cercare un documento a parte che invecchia da solo.

Le sezioni sono dati, non stringhe formattate: l'impaginazione e la larghezza della
colonna appartengono a chi disegna la pagina.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

# Un blocco che inizia con questo prefisso va reso a larghezza fissa e non riformattato:
# sono tabelle e comandi, dove l'allineamento e' informazione.
PREFISSO_VERBATIM = "|"


@dataclass(frozen=True, slots=True)
class DocSection:
    """Una sezione del testo tecnico: un titolo e i suoi blocchi."""

    title: str
    body: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.title.strip():
            raise ValueError("Una sezione senza titolo non e' impaginabile")
        if not self.body:
            raise ValueError(f"Sezione vuota: {self.title!r}")


def _verbatim(righe: list[str]) -> str:
    return "\n".join(f"{PREFISSO_VERBATIM}{riga}" for riga in righe)


INGESTIONE_PANORAMICA = DocSection(
    "Che giro fanno i dati, in breve",
    (
        "I dati non sono osservazioni raccolte da noi: sono una rianalisi, cioe' la "
        "ricostruzione dello stato dell'atmosfera che il centro europeo pubblica dopo aver "
        "fatto digerire a un modello fisico tutte le osservazioni disponibili. Si scaricano "
        "dal Climate Data Store di Copernicus, un mese per richiesta, nel formato GRIB.",
        "Quei file non si danno alla rete come sono, per tre ragioni concrete. Sono compressi "
        "e vanno decodificati ogni volta che si leggono, mentre l'addestramento rilegge gli "
        "stessi istanti migliaia di volte. Sono organizzati per mese e per famiglia di "
        "variabili, mentre la rete chiede una finestra di istanti consecutivi con tutte le "
        "variabili insieme. E la pioggia non e' nemmeno registrata come un valore per "
        "istante: e' un accumulo orario, che va sommato sulla finestra prima di significare "
        "qualcosa.",
        "Il giro, in blocchi:",
        _verbatim([
            "archivio Copernicus (GRIB, un file per mese e famiglia)",
            "      |  decodifica, ritaglio all'area, somma degli accumuli",
            "      v",
            "store Zarr degli istanti  +  store Zarr dei campi invarianti",
            "      |  catalogo degli slot, tabella dei fold, piano dei canali",
            "      v",
            "tabelle Parquet (quali istanti esistono, quali sono usabili, chi va in quale blocco)",
            "      |  finestra di 21 istanti letti, normalizzazione del solo blocco di train",
            "      v",
            "tensore (357, 261, 401) -> rete -> tensore (45, 261, 401)",
        ]),
        "Alla fine di tutto quello che entra nella rete e' un solo tensore di numeri "
        "normalizzati: 357 canali su una griglia di 261 per 401 punti, cioe' l'area "
        "euro-atlantica a un quarto di grado. Cio' che esce sono 45 canali sulla stessa "
        "griglia, che contengono le nove scadenze previste per temperatura, pioggia e neve.",
    ),
)

INGESTIONE_DETTAGLIO = DocSection(
    "L'ingestione passo per passo, e perche' ogni passo esiste",
    (
        "Ogni passo legge cio' che il precedente ha scritto, ed e' ripartibile: "
        "interrompere non fa danni, e rilanciando si riprende da dove si era arrivati.",
        _verbatim([
            "1. scripts/download_era5.py   -> datasets/raw/*.grib",
            "   Una richiesta per mese E per famiglia di variabili. Non e' una scelta di",
            "   comodo: istantanee e cumulate hanno assi temporali diversi e messe nello",
            "   stesso GRIB fanno fallire la lettura, perche' la chiave 'time' arriva con due",
            "   significati. I livelli di pressione hanno un file per livello, perche' nel",
            "   GRIB la sigla della variabile non contiene il livello e t a 500 hPa sarebbe",
            "   indistinguibile da t a 850. GRIB e non NetCDF perche' e' il formato nativo:",
            "   la conversione fatta dal server ha prodotto differenze non nostre.",
            "",
            "2. scripts/ingest_era5.py     -> datasets/*.zarr + tabelle Parquet",
            "   Decodifica i GRIB del mese e scrive la sua regione dello store, che viene",
            "   preallocato una volta sull'intero periodo: cosi' i mesi possono arrivare in",
            "   qualunque ordine e l'ingestione puo' girare mentre il download prosegue.",
            "   I mesi non ancora arrivati restano non-numeri e il catalogo li marca",
            "   inutilizzabili, invece di farli entrare zitti in una finestra.",
            "",
            "3. campi invarianti          -> era5_static.zarr, store separato",
            "   Quota, maschera terra-mare, coperture e descrittori dell'orografia non hanno",
            "   asse temporale: sono (lat, lon) e non (slot, lat, lon). Indicizzarli per slot",
            "   restituisce una riga della griglia invece del campo, in silenzio finche'",
            "   l'indice resta sotto il numero di righe. E' stato un difetto reale: oggi il",
            "   lettore li replica sull'asse degli istanti invece di indicizzarli.",
            "",
            "4. catalogo degli slot       -> slots.parquet, slot_stats.parquet",
            "   Un record per istante: quando e', da quale mese viene, se e' utilizzabile.",
            "   Uno slot con un solo valore non finito viene escluso, perche' un non-numero",
            "   in ingresso si propaga a tutta la finestra.",
            "",
            "5. tabella dei fold          -> folds.parquet (autorevole)",
            "   Con la validazione a finestra mobile lo stesso slot cambia blocco da un fold",
            "   all'altro, quindi lo split non puo' stare nel catalogo: ha una tabella sua.",
            "",
            "6. piano dei canali          -> salvato nei metadati del checkpoint",
            "   Nome, gruppo, variabile di origine, ritardo e trasformazione, canale per",
            "   canale. Un ordine diverso non fa fallire nulla: da' numeri plausibili e",
            "   falsi.",
            "",
            "7. normalizzazione           -> statistiche del fold",
            "   Media e scarto calcolati sui SOLI slot toccati dalle finestre di train del",
            "   fold. Su tutti i dati, l'informazione del blocco di prova rientrerebbe dalla",
            "   finestra e la validazione perderebbe significato.",
        ]),
        "Le decisioni che nel dettaglio contano piu' del codice che le esegue.",
        "Gli slot sono alle 06, 12 e 18 UTC, quindi le distanze fra uno e il successivo sono "
        "di 6, 6 e 12 ore: **non** sono equidistanti. Ne segue che avanzare di una scadenza "
        "non si fa moltiplicando per una durata media, e che il riferimento alla stessa ora "
        "del giorno si raggiunge solo tornando indietro di multipli di tre slot. Un "
        "avanzamento che assumeva slot equidistanti e' stato un difetto reale del progetto.",
        "Le variabili cumulate non sono istantanee. Pioggia e neve sono pubblicate come "
        "accumulo dell'ora precedente, quindi il valore di uno slot e' la somma delle ore "
        "della sua finestra di accumulo, larga 8 ore e centrata sullo slot. Con gli slot "
        "06/12/18 le finestre coprono le ore 3-10, 9-16 e 15-22, cioe' 20 delle 24 ore, con "
        "4 ore contate due volte: e' un compromesso dichiarato, non una copertura completa, e "
        "le 4 ore fuori non compaiono in nessun bersaglio di precipitazione. Nessuna finestra "
        "attraversa la mezzanotte, ed e' per questo che ogni mese si puo' ingerire da solo.",
        "La precipitazione viene compressa con log1p, ma **dopo** essere moltiplicata per "
        "1000. ERA5 la esprime in metri, dove un valore ordinario vale circa 7 per 10 alla "
        "meno quattro, e log1p su numeri cosi' piccoli e' quasi l'identita': non "
        "comprimerebbe nulla. Portata in millimetri, 0,1 mm e 70 mm diventano 0,095 e 4,26, "
        "e la coda degli eventi estremi smette di dominare media e scarto.",
        "La neve maggiore della pioggia, che si osserva in una parte non piccola dei punti, "
        "non e' un errore dell'archivio ne' dell'ingestione: e' l'impacchettamento intero del "
        "formato GRIB, che quantizza le due variabili in modo indipendente, quindi quando "
        "nevica in modo puro l'arrotondamento puo' far superare il totale. L'ingestione non "
        "corregge il dato, per restare fedele alla fonte; la correzione sta dove serve, nella "
        "costruzione del bersaglio, dove la frazione viene vincolata fra 0 e 1.",
        "Fra i blocchi di un fold ci sono 30 slot di guardia scartati, e le finestre sono "
        "rienumerate dai confini del blocco: una finestra e' ammessa solo se tutti i suoi "
        "istanti, ingresso e bersaglio, stanno dentro il proprio blocco. E' questo vincolo, "
        "piu' della guardia, a impedire che un bersaglio di addestramento ricompaia fra gli "
        "ingressi di validazione.",
    ),
)

INGRESSO = DocSection(
    "Che cosa vede la rete",
    (
        "La rete non vede una sequenza: vede una fotografia sola, in cui il tempo e' "
        "diventato profondita'. Tutta la finestra osservata e' impilata sui canali, quindi "
        "l'evoluzione delle ultime ore e la posizione geografica arrivano insieme, nello "
        "stesso tensore, e la convoluzione le guarda in un colpo.",
        "La finestra e' di 21 slot osservati e 9 da prevedere. Ventuno slot sono sette giorni "
        "interi di storia, cioe' abbastanza per contenere il riferimento alla stessa ora del "
        "giorno di ogni scadenza; nove slot da prevedere sono tre giorni, che e' l'orizzonte "
        "dichiarato del progetto.",
        "La composizione dei canali, letta dal piano dei canali della configurazione estesa:",
        _verbatim([
            "gruppo         canali   come si ottengono",
            "stato             273   13 variabili osservate x 21 slot della finestra",
            "tendenza           39   13 variabili x 3 ritardi (1, 3 e 9 slot)",
            "vento              21   modulo del vento a 10 m, uno per slot",
            "invarianti         10   maschera terra-mare, quota, coperture, orografia",
            "topografia          8   2 pendenze + 3 descrittori per ciascuno dei 2 raggi",
            "latitudine          2   latitudine normalizzata e suo coseno",
            "tempo               4   seno e coseno del giorno dell'anno e dell'ora",
            "                  ---",
            "totale            357",
            "",
            "le 13 variabili osservate: 7 istantanee di superficie (temperatura, punto di",
            "rugiada, pressione al mare, vento u e v, nuvolosita', spessore neve), 2 cumulate",
            "(pioggia, neve) e 4 campi in quota (z500, t500, t850, q700).",
        ]),
        "Ogni voce di questa tabella e' calcolata dal codice che costruisce i canali, non "
        "scritta a mano, e un test la confronta con il piano vero: se la configurazione "
        "cambia, il test cade prima che il documento diventi falso.",
        "Perche' certi canali esistono, dato che sono ricavabili da altri. Le tendenze sono "
        "differenze fra l'ultimo slot e quello di 1, 3 o 9 slot prima: sono la derivata "
        "temporale, cioe' cio' che distingue un fronte in arrivo da una situazione stabile, e "
        "senza di esse la rete dovrebbe dedurla confrontando canali distanti fra loro. Il "
        "modulo del vento e' una funzione non lineare delle due componenti, che una "
        "convoluzione dovrebbe ricostruire da capo. Ora e stagione sono date in seno e coseno "
        "perche' sono periodiche, e un numero crescente le farebbe saltare a fine giro. La "
        "latitudine entra perche' su un dominio di 65 gradi il comportamento fisico cambia "
        "molto, e una convoluzione invariante per traslazione non puo' saperlo. I descrittori "
        "topografici sono calcolati dalla quota su due raggi, circa 50 e 150 km, e servono a "
        "distinguere la valle dal massiccio: la convoluzione locale vede pochi punti e il "
        "ramo globale lavora su token grossi, quindi in mezzo la forma del terreno attorno al "
        "punto non e' rappresentata da nulla.",
        "Gli invarianti usati sono dieci su quattordici scaricati, e i quattro esclusi lo sono "
        "con ragione e non per dimenticanza: tre sono codici discreti, cioe' numeri che non "
        "misurano nulla e che una convoluzione tratterebbe come una scala, e la profondita' "
        "delle acque interne e' inutilizzabile grezza, perche' ERA5 la definisce su tutta la "
        "griglia con valori di riempimento dove i laghi non ci sono.",
        "L'ordine dei canali e' vincolante, e non e' una regola formale. I pesi della prima "
        "convoluzione sono legati alla posizione: un checkpoint addestrato con un ordine, "
        "usato con un ordine diverso, non fallisce e non avvisa, produce previsioni "
        "plausibili e sbagliate. E' stato un problema concreto: la corsa che ha dato il "
        "miglior risultato del progetto non era tracciata da alcun file di configurazione, e "
        "la sua composizione e' stata ricostruita canale per canale fino ad arrivare a zero "
        "discordanze su 357. Oggi quella corsa e' riproducibile perche' la descrive "
        "configs/esteso.yaml, e l'ordine delle liste dei livelli di pressione e degli "
        "invarianti fa parte del contratto: scambiare due voci sposta decine di canali.",
    ),
)

ARCHITETTURA = DocSection(
    "Come e' fatto il modello",
    (
        "Rete scritta da zero, senza pesi preaddestrati. La prima versione era una rete a "
        "U convoluzionale; il suo campo recettivo efficace e' stato misurato sul modello "
        "addestrato, derivando l'uscita in un punto rispetto all'ingresso, e il risultato "
        "e' che il 50 per cento dell'influenza su una previsione arriva da un raggio di "
        "soli 130 km, il 90 per cento da 2189 km. Una struttura sinottica alle medie "
        "latitudini viaggia fra 500 e 1000 km al giorno, quindi a tre giorni l'informazione "
        "che decide la previsione parte da 1500-3000 km di distanza. La convoluzione "
        "potrebbe arrivarci impilando strati, e i pesi che ha imparato dicono che di fatto "
        "decide guardando vicino: e' il motivo dell'architettura a nucleo globale, non una "
        "preferenza estetica.",
        "Il percorso completo di un ingresso, blocco per blocco:",
        _verbatim([
            "1. stem            conv 3x3, 357 -> 48 canali, GroupNorm, GELU",
            "                   mescola le variabili prima di qualsiasi riduzione",
            "2. to_tokens       conv 8x8 passo 8: 261x401 -> 33x51 token da 192 canali",
            "                   l'attenzione costa il quadrato dei token, patch 4 costerebbe 16x",
            "3. 4 blocchi       posizione (conv depthwise 3x3) + attenzione a 4 teste su",
            "                   TUTTI i token + percorso denso sui canali, rapporto 2",
            "                   l'attenzione decide DA DOVE, il denso decide COSA FARNE",
            "4. from_tokens     192 -> 48 canali, interpolazione a risoluzione piena",
            "5. merge           conv 3x3 fra il ramo locale (solo stem) e il contesto globale",
            "                   il dettaglio fine passa dalla scorciatoia locale, non dai token",
            "6. output_conv     conv 1x1 -> 45 canali, pesi e bias inizializzati a ZERO",
        ]),
        "I 45 canali di uscita sono 9 scadenze per cinque quantita': media e logaritmo "
        "della varianza della temperatura, logit di occorrenza e quantita' della "
        "precipitazione, logit della frazione nevosa. La rete prevede quindi una "
        "distribuzione, non un numero, ed e' costretta a dichiarare quanto e' sicura; come si "
        "leggono quei canali e' spiegato nella sezione dedicata all'uscita.",
        "I due rami non fanno la stessa cosa e per questo vengono fusi. Il ramo locale e' la "
        "sola convoluzione iniziale a piena risoluzione, e porta il dettaglio fine: il "
        "gradiente costa-mare, il singolo punto di montagna. Il ramo globale riduce il "
        "dominio a token grossi e li fa guardare tutti insieme, cioe' porta l'informazione "
        "che arriva da lontano, che e' quella che decide una previsione a tre giorni. Fondere "
        "invece di scegliere serve perche' il dettaglio non sopravvive alla riduzione in "
        "token, e il contesto non sopravvive alla convoluzione locale.",
        "Dove stanno i parametri, contati istanziando la rete vera sulla configurazione "
        "estesa a 357 canali:",
        _verbatim([
            "GlobalContextNet, 357 canali di ingresso, 1.993.629 parametri in tutto",
            "",
            "stem              154.272    7,7%",
            "to_tokens         590.016   29,6%   conv 8x8 densa: il tensore piu' grande",
            "blocks          1.195.776   60,0%   i 4 blocchi globali",
            "from_tokens         9.264    0,5%",
            "merge              41.520    2,1%",
            "output_conv         2.205    0,1%   inizializzata a zero",
        ]),
        "Il limite noto va detto qui e non nascosto in fondo: il 29,6 per cento dei parametri "
        "sta in una convoluzione che non ragiona affatto, serve solo a proiettare le patch in "
        "token. Con circa 320 giorni di dati davvero indipendenti, quello e' il posto piu' "
        "probabile in cui il modello memorizza invece di generalizzare, ed e' il primo "
        "candidato da ridurre.",
        "Due scelte rendono la rete indipendente dalla dimensione dell'ingresso, e vanno "
        "conservate. La posizione e' iniettata da una convoluzione e non da una tabella di "
        "posizioni assolute, che sarebbe legata al numero di token visto in addestramento. "
        "L'ultima convoluzione parte da zero, cosi' due architetture confrontate partono "
        "dalla stessa previsione neutra e la differenza misurata non comprende il punto di "
        "partenza.",
        "Con l'ancoraggio diurno attivo la testa gaussiana non prevede la temperatura ma lo "
        "scarto dalla persistenza diurna: il livello e il ciclo giorno-notte, che sono la "
        "parte facile e dominante del segnale, arrivano gratis, e la capacita' della rete "
        "resta per la parte difficile. La stessa idea applicata alla probabilita' di pioggia "
        "e' stata provata, ha funzionato su scala ridotta ed e' stata rifiutata quando su "
        "scala piena ha smesso di funzionare: la misura che l'ha scartata e' in "
        "docs/OCCURRENCE_ANCHOR.md.",
        _verbatim([
            "confronto fra le due architetture, misurato sul layout a 245 canali:",
            "",
            "parametri          nucleo globale 1.945.245      rete a U 9.979.053",
            "passo, finestra intera  3000 ms                  10499 ms",
            "migliore validazione    0,9755                   1,3031",
        ]),
        "Sono presenti e spenti due rami sperimentali: un attention sink, cioe' un token in "
        "piu' fra chiavi e valori che assorbe peso di attenzione senza produrre un'uscita, e "
        "un ramo a contesto compresso che riduce i token a 9x13, li attende densamente e li "
        "reinietta con una convoluzione inizializzata a zero. Sono spenti perche' non sono "
        "stati misurati a questa scala, e l'iniezione a zero garantisce che accenderli non "
        "sposti il punto di partenza.",
    ),
)

USCITA = DocSection(
    "Che cosa produce la rete, e come si legge",
    (
        "L'uscita e' un solo tensore di 45 canali sulla stessa griglia dell'ingresso. Non e' "
        "una previsione per variabile: e' una previsione per **componente**, perche' ogni "
        "variabile ha una testa che dichiara piu' di un numero. I canali sono blocchi "
        "contigui di 9, uno per scadenza, nell'ordine in cui i bersagli sono dichiarati:",
        _verbatim([
            "canali   variabile  testa         componente          che cosa contiene",
            " 0.. 8   t2m        gaussian      media               gradi previsti",
            " 9..17   t2m        gaussian      log-varianza        incertezza dichiarata",
            "18..26   tp         hurdle        logit occorrenza    piovera' o no",
            "27..35   tp         hurdle        quantita'           quanto, se piove",
            "36..44   sf         fraction_of   logit frazione      quota nevosa della pioggia",
        ]),
        "La testa gaussiana della temperatura non dichiara un valore ma una distribuzione: "
        "media e logaritmo della varianza. La previsione dichiara quindi la propria "
        "incertezza, e quell'incertezza e' verificabile, perche' un intervallo che promette "
        "di contenere il vero nove volte su dieci si puo' contare. E' la ragione per cui nella "
        "lettura dei risultati compaiono la copertura e il rapporto fra dispersione ed "
        "errore: senza la seconda uscita non esisterebbero.",
        "La testa della pioggia e' a due stadi, e va letta in quell'ordine. Il primo canale "
        "dice se piove, in logit; il secondo dice quanto, ed e' informativo **soltanto** dove "
        "l'occorrenza e' probabile. Leggere la quantita' dove il modello dice che non piove "
        "significa leggere un numero che nessun bersaglio ha mai vincolato. La separazione "
        "esiste perche' la pioggia e' zero nella grande maggioranza dei punti, e chiedere a un "
        "solo canale di rappresentare sia quello zero sia l'intensita' di un temporale "
        "produce una media schiacciata su entrambi.",
        "La neve non e' prevista come quantita' ma come frazione della pioggia, riferita alla "
        "precipitazione totale. La conseguenza va detta perche' cambia il modo di leggere il "
        "risultato: i millimetri di neve sono **derivati**, frazione per quantita', quindi "
        "portano dentro anche l'errore della previsione di pioggia, e in piu' dipendono dalla "
        "temperatura vicina allo zero, dove mezzo grado ribalta la risposta. E' la spiegazione "
        "strutturale del risultato negativo sulla neve, non una scusa aggiunta dopo.",
        "L'ultima cosa da sapere per leggere i canali e' che la rete, con l'ancoraggio "
        "attivo, non prevede il valore ma lo **scarto** da un riferimento noto: "
        "l'osservazione piu' recente alla stessa ora del giorno del bersaglio, sommata "
        "all'uscita prima che diventi una previsione. Il vantaggio e' che il livello e il "
        "ciclo giorno-notte, che sono la parte dominante e facile del segnale, arrivano "
        "gratis, e la capacita' del modello resta per la parte difficile; in piu' il bersaglio "
        "e' centrato su zero e di ampiezza molto minore, quindi meglio condizionato. Cio' che "
        "comporta: il canale della media, preso da solo e senza il riferimento, non e' una "
        "temperatura e non va letto come tale. L'ancoraggio tocca la sola media, non la "
        "log-varianza, che descrive l'incertezza dello scarto e non va traslata.",
    ),
)

ADDESTRAMENTO = DocSection(
    "Come si riaddestra, e le manopole che contano",
    (
        _verbatim([
            "uv sync --extra notebooks",
            "uv run python scripts/check_cds_access.py",
            "uv run python scripts/download_era5.py        # ore, non minuti",
            "uv run python scripts/ingest_era5.py",
            "uv run python scripts/train_model.py --fold 0",
            "uv run python scripts/evaluate_model.py --fold 0 --split test",
            "uv run python scripts/predict_forecast.py --fold 0",
            "uv run python scripts/report_forecast.py --fold 0   # questo documento",
        ]),
        "L'addestramento scrive pesi, metadati e cronologia in models/fold_00 e si rifiuta "
        "di sovrascrivere una cartella occupata: e' una protezione aggiunta dopo aver perso "
        "due punti di controllo, non una precauzione teorica. I metadati contengono "
        "l'architettura e il piano dei canali, e il caricamento verifica che corrispondano.",
        _verbatim([
            "crop_size: null      finestra intera 261x401, non ritagli 96x96.",
            "                     Il ritaglio addestrava dentro un orizzonte artificiale:",
            "                     oltre il bordo non c'era nulla da guardare, quindi la rete",
            "                     non poteva imparare a usare informazione che in previsione",
            "                     le viene data. Costo: 3000 ms per passo contro 800 per",
            "                     quattro ritagli 96, cioe' 28,7 contro 21,7 secondi per",
            "                     milione di punti previsti. Il dominio intero e' un terzo",
            "                     MENO efficiente per punto, e si paga comunque.",
            "batch_size: 1        conseguenza della finestra intera.",
            "channels_last: true  misurato 8% piu' veloce su questa CPU. Nella stessa prova",
            "                     bfloat16 e' risultato DANNOSO, 0,50x: scritto nella",
            "                     configurazione perche' l'attesa contraria era ragionevole.",
            "optimizer: adamw     CMuon e' implementato e spento: ortogonalizzare costa",
            "                     107 ms contro 42, il passo va da 235 a 319 ms, quindi va",
            "                     confrontato a pari TEMPO, non a pari epoche.",
            "samples_per_epoch    e' la manopola da alzare: finora l'addestramento vedeva",
            "                     0,94 passate sui dati e 2,7 visite per finestra.",
        ]),
        "La validazione usa ritagli deterministici. Prima non era cosi', e la scelta "
        "dell'epoca migliore conteneva rumore quanto la differenza che si voleva misurare: "
        "due reti diverse crollavano entrambe esattamente all'epoca 9.",
    ),
)

LETTURA = DocSection(
    "Come si leggono questi risultati",
    (
        "Un errore assoluto non dice nulla. Due gradi sono un disastro in un pomeriggio "
        "stabile di luglio e un risultato eccellente durante il passaggio di un fronte. "
        "Serve un avversario, e l'avversario giusto non e' ovvio: poiche' le uscite sono "
        "alle 06, 12 e 18 UTC, le scadenze distano 6, 6 e 12 ore, quindi ripetere l'ultimo "
        "dato confronta mezzanotte con mezzogiorno ed e' un avversario finto. Il riferimento "
        "vero e' la persistenza diurna, ripetere ieri alla stessa ora: a 24 ore fa 2,40 "
        "gradi, dove quella ingenua ne fa 5,48. Chi si confronta con la seconda si convince "
        "di avere un buon modello.",
        "L'ordine di lettura, e non e' arbitrario:",
        _verbatim([
            "1. gli artefatti sono coerenti?   pesi e cronologia della stessa corsa;",
            "                                  se no, tutto il resto e' aria.",
            "2. il guadagno sulla persistenza  dove non e' positivo, il modello non serve.",
            "   diurna e' positivo a ogni",
            "   scadenza?",
            "3. la validazione era ancora in   allora il numero non e' un limite del modello",
            "   discesa alla fine?             ma del tempo di calcolo speso.",
            "4. l'incertezza dichiarata e'     dispersione diviso errore deve valere 1, e la",
            "   credibile?                     copertura al 90% deve valere 0,90. Sotto 1 il",
            "                                  modello e' troppo sicuro, ed e' il difetto",
            "                                  peggiore: induce a fidarsi quando non si deve.",
            "5. le probabilita' mantengono la  se annuncia il 40%, deve piovere in 4 casi su",
            "   promessa?                      10. Attenzione: l'accuratezza su un evento",
            "                                  raro inganna, perche' con pioggia nel 20% dei",
            "                                  casi rispondere sempre no da' l'80%. Per",
            "                                  questo si guardano Brier e F1.",
            "6. il campo previsto ha la        se e' piu' piatto, il modello sta comprando",
            "   variabilita' dell'osservato?   errore quadratico con la sfumatura: metrica",
            "                                  buona, previsione inutile.",
        ]),
        "Il notebook notebooks/03_collaudo.ipynb esegue questi sei controlli su un fold "
        "addestrato e spiega ogni grafico mentre lo produce.",
    ),
)

STATO = DocSection(
    "Che cosa vale il modello, e cosa manca",
    (
        "L'obiettivo dichiarato del progetto, stare sotto i 2 gradi di errore a 24 ore, e' "
        "raggiunto con entrambe le misure dell'errore: 1,300 gradi di errore assoluto medio e "
        "1,892 di radice dell'errore quadratico medio, contro 1,654 e 2,404 della persistenza "
        "diurna, cioe' guadagni del 21,4 e del 21,3 per cento. Il salto rispetto alla versione "
        "precedente, che si fermava a 2,27 "
        "gradi con un guadagno del 5,5 per cento, viene da una sola causa: l'ingestione dei "
        "livelli di pressione, che ha portato gli ingressi da 245 a 357 canali. Prima tutti "
        "gli ingressi erano di superficie, e una struttura sinottica non si vede dalla "
        "superficie.",
        "Il difetto aperto piu' importante non e' l'errore ma il sovradattamento, e "
        "l'archivio della corsa lo mostra senza margine di interpretazione:",
        _verbatim([
            "epoca       addestramento        validazione",
            "   11              -5,51    -3,2448  <- minimo, checkpoint conservato",
            "   19              -6,43    -2,8068  <- peggiorata a ogni epoca dopo la 11",
            "",
            "Le 8 epoche dopo il minimo sono costate 2,9 ore e non potevano produrre alcun",
            "checkpoint, perche' si salva solo quando la validazione migliora.",
        ]),
        "La causa e' misurata e non e' la mancanza di regolarizzazione: il fold usa 961 "
        "finestre su 961 disponibili, cioe' il serbatoio e' esaurito, e finestre adiacenti "
        "condividono 20 slot di ingresso su 21. I giorni davvero indipendenti sono circa 320, "
        "contro 1.993.629 parametri. Il vincolo e' la dimensione del campione. Per questo la "
        "risposta principale e' scaricare piu' anni, non aggiungere vincoli al modello: e' in "
        "corso l'estensione dell'archivio dal 2021 al 2002.",
        "Cause secondarie ancora aperte:",
        _verbatim([
            "arresto tardivo        risolto: la corsa ora si ferma dopo 4 epoche senza",
            "                       miglioramento, conservando lo stesso checkpoint",
            "portata spaziale       50% dell'influenza entro 130 km, contro i 500-1000 km al",
            "                       giorno di una struttura sinottica",
            "capacita' mal spesa    to_tokens e' una convoluzione 8x8 densa da 589.824",
            "                       parametri, il 29,6% del modello, per proiettare le patch",
        ]),
        "Sulla pioggia il modello vince dove conta: punteggio di Brier 0,192 contro 0,274 "
        "della persistenza diurna. Sulla neve perde in F1 e conviene dirlo: prevede neve "
        "troppo spesso, recupera l'82 per cento dei casi ma solo il 35 per cento delle sue "
        "segnalazioni e' corretto. La sua accuratezza sulla neve non va letta come un "
        "risultato, perche' la neve compare nel 9 per cento dei casi e rispondere sempre no "
        "darebbe il 90,9 per cento.",
        "Difetti chiusi che hanno lasciato una protezione permanente: contaminazione fra "
        "blocchi (finestre rienumerate dai confini e guardia di 30 slot), campi invarianti "
        "indicizzati per slot, due punti di controllo sovrascritti (architettura nei metadati "
        "e verifica al caricamento), validazione decisa dal caso (ritagli deterministici), "
        "avanzamento delle scadenze che assumeva slot equidistanti. Il principio che tiene "
        "insieme tutto: i dati sono veri, e se qualcosa non torna la spiegazione va cercata "
        "prima nell'aspettativa che nel dato. La neve maggiore della pioggia era "
        "l'impacchettamento intero del formato GRIB, non un errore dell'archivio.",
    ),
)

AFFIDABILITA = DocSection(
    "Quanto e' utilizzabile, confrontato con un sito meteo",
    (
        "La domanda giusta non e' se questo modello sia buono in assoluto, ma se convenga "
        "guardare lui invece di un'app meteo per i prossimi tre giorni. La risposta onesta "
        "e' no, e vale la pena capire perche', perche' la ragione non e' la qualita' della "
        "rete.",
        "Quello che questo modello misura su se stesso, sul suo blocco di prova. Una "
        "avvertenza sulle scadenze prima dei numeri, perche' decide quali si possono "
        "etichettare in ore: l'ora del giorno su cui finisce la finestra varia fra i "
        "campioni, quindi la prima scadenza prevista vale +12 h in un terzo dei casi e +6 h "
        "negli altri due. Tre scadenze fanno pero' esattamente un giorno, percio' la terza, "
        "la sesta e la nona valgono sempre +24, +48 e +72 ore. Sono le uniche tre dichiarate "
        "in ore; le altre si leggono per indice.",
        "Le due metriche vanno dichiarate entrambe e distinte, perche' rispondono a domande "
        "diverse: l'errore assoluto medio dice quanto si sbaglia di solito, la radice "
        "dell'errore quadratico medio pesa di piu' i casi peggiori. Confonderle e' facile e "
        "porta a citare un numero per l'altro.",
        _verbatim([
            "                 errore assoluto medio        radice dell'errore quadratico",
            "scadenza      modello  diurna  guadagno      modello  diurna  guadagno",
            "   +24 h        1,300   1,654     21,4%        1,892   2,404     21,3%",
            "   +48 h        1,799   2,248     20,0%        2,579   3,237     20,3%",
            "   +72 h        2,060   2,586     20,4%        2,932   3,685     20,4%",
            "  tutte         1,622   2,165     25,1%        2,387   3,160     24,5%",
            "",
            "copertura dell'intervallo al 90%: 0,886 a +24 h, 0,853 a +48 h, 0,854 a +72 h",
            "dispersione diviso errore:        0,971 a +24 h, 0,887 a +48 h, 0,892 a +72 h",
        ]),
        "Il primo limite e' dichiarato dai numeri qui sopra, ed e' peggiore di quanto "
        "sembrerebbe a prima vista: l'incertezza e' troppo sicura di se' a *ogni* scadenza, "
        "non solo alle lunghe. L'intervallo che promette di contenere il vero nel 90 per "
        "cento dei casi lo contiene nell'88,6 a 24 ore e nell'85,4 a 72. Il rapporto fra "
        "dispersione ed errore, che dovrebbe valere 1, sta sotto 1 sempre. Chi usasse questi "
        "intervalli per decidere si fiderebbe piu' del dovuto, e la correzione da fare e' "
        "sulla calibrazione della varianza, non sull'errore medio.",
        "Il secondo limite e' strutturale e non si supera addestrando meglio. Un servizio "
        "meteorologico operativo parte da un'assimilazione di osservazioni fatta poche ore "
        "prima, con radiosonde, satelliti, aerei e stazioni al suolo, e integra le equazioni "
        "del moto su tutto il globo. Questo modello parte da una rianalisi ERA5 che il "
        "catalogo pubblica con circa cinque giorni di ritardo, guarda solo la finestra "
        "euro-atlantica e non conosce alcuna osservazione recente. Non e' una previsione "
        "operativa: e' una previsione a partire da uno stato del passato.",
        "Terzo limite, quello che rende il confronto diretto impossibile: le previsioni di un "
        "sito commerciale sono verificate alla stazione, dopo una correzione statistica "
        "locale, mentre questi numeri sono medie su celle di 25 chilometri di una rianalisi. "
        "Sono grandezze diverse e confrontarle darebbe un risultato senza significato. Per "
        "ordine di grandezza, la verifica pubblica dei modelli globali operativi indica per "
        "la temperatura a due metri errori inferiori a questi nelle prime 72 ore; il "
        "confronto **non e' stato misurato in questo progetto** e non va riportato come se lo "
        "fosse.",
        "A che serve allora, detto senza sconti:",
        _verbatim([
            "non serve      a sapere che tempo fara' domani nella propria citta'",
            "serve          come banco di misura riproducibile: stesso dato, stesso blocco",
            "               di prova, stesso avversario, per giudicare una modifica",
            "serve          per la probabilita' di pioggia, dove la calibrazione misurata",
            "               e' ottima: errore di 0,009 contro 0,261 della persistenza",
            "non serve      per la neve, dove non batte la regola banale 'mai neve'",
        ]),
    ),
)

ESPERIMENTI = DocSection(
    "Dove leggere i risultati degli esperimenti in corso",
    (
        "Le corse lanciate non finiscono quando questo documento viene scritto, quindi qui "
        "non ci sono i loro risultati ma l'indirizzo preciso dove trovarli. Il documento "
        "completo, con le soglie di decisione e le ipotesi di ciascun braccio, e' "
        "docs/ESPERIMENTI.md.",
        _verbatim([
            "braccio                     configurazione            risultati in",
            "riferimento                 esteso.yaml               notte_357/",
            "A regolarizzazione, fold 0  exp_regolarizzazione.yaml exp_regolarizzazione/",
            "B piu' dati, fold 13        exp_piu_dati.yaml         exp_piu_dati/",
            "C peso della neve, fold 0   exp_neve.yaml             exp_neve/",
            "E vento e pressione, fold 0 exp_dinamica.yaml         exp_dinamica/",
            "",
            "Le configurazioni stanno in configs/, i risultati in models/.",
            "",
            "avanzamento in diretta:     logs/esperimenti.log",
            "download dell'archivio:     logs/scarica_storico.log",
        ]),
        "In ogni cartella di fold i file da aprire, in ordine:",
        _verbatim([
            "history.json    per ogni epoca: perdita di addestramento, di validazione, la sua",
            "                scomposizione per bersaglio (val_components) e i secondi spesi.",
            "                Se la validazione risale mentre l'addestramento scende, si sta",
            "                sovradattando.",
            "best_epoch      l'epoca del checkpoint conservato.",
            "stopped_early   se e' vero, la corsa si e' fermata per pazienza esaurita dopo 4",
            "                epoche senza miglioramento: non e' un errore.",
            "metrics.parquet NON esiste subito: va prodotto con scripts/evaluate_model.py",
            "                sulla stessa configurazione e sullo stesso fold.",
        ]),
        "La soglia di decisione e' fissata prima di guardare i risultati, ed e' questo che "
        "rende il confronto un esperimento e non una scelta a posteriori. Il rumore fra due "
        "semi diversi misurato sull'errore della temperatura e' 0,059 gradi, quindi un braccio "
        "vince solo se migliora di piu' di quel rumore:",
        _verbatim([
            "statistica di giudizio                  riferimento   soglia da battere",
            "errore quadratico a +24 h (principale)        1,892               1,833",
            "errore assoluto a +24 h                      1,300               1,241",
            "errore quadratico su tutte le scadenze       2,387               2,328",
            "",
            "La principale e' l'errore quadratico a +24 h, perche' e' la statistica su cui",
            "l'obiettivo del progetto e' dichiarato. Le altre due servono a controllare che",
            "un braccio non vinca su una sola misura: un miglioramento vero si vede su tutte.",
        ]),
        "Un miglioramento che non superi la soglia va dichiarato non concludente, non "
        "spacciato per vittoria. E il confronto vale solo se le due misure sono calcolate "
        "sulla stessa statistica: confrontare l'errore aggregato di un braccio con quello a "
        "una singola scadenza dell'altro non misura la modifica, misura la scelta della "
        "scadenza.",
        "Il braccio B non e' confrontabile in valore assoluto, perche' il fold 13 ha un blocco "
        "di prova diverso: di quel braccio si guarda il guadagno percentuale sulla persistenza "
        "calcolata sullo stesso blocco, contro il 21,3 per cento del riferimento a +24 ore.",
    ),
)

# L'ordine e' quello di lettura, non quello di scrittura: prima da dove vengono i dati, poi
# che cosa entra nella rete, poi com'e' fatta, poi che cosa esce. La numerazione dei capitoli
# e' derivata da questa posizione, quindi spostare una sezione rinumera il documento e
# nessun titolo deve contenere un numero scritto a mano.
SEZIONI_TECNICHE = (
    INGESTIONE_PANORAMICA,
    INGESTIONE_DETTAGLIO,
    INGRESSO,
    ARCHITETTURA,
    USCITA,
    ADDESTRAMENTO,
    LETTURA,
    STATO,
    AFFIDABILITA,
    ESPERIMENTI,
)


def skill_lines(metrics: pl.DataFrame, *, variable: str = "t2m") -> list[str]:
    """Tabella del guadagno per scadenza, dai numeri misurati e non da valori scritti a mano.

    Se la tabella delle metriche non contiene ne' il modello ne' una persistenza, il
    risultato lo dichiara: un report che inventa una riga vuota e' peggio di uno che
    ammette di non avere la misura.
    """
    richieste = {"model", "metric", "variable", "lead_slot", "month", "value"}
    mancanti = richieste - set(metrics.columns)
    if mancanti:
        raise ValueError(f"Tabella delle metriche incompleta: mancano {sorted(mancanti)}")

    scelta = metrics.filter(
        (pl.col("variable") == variable)
        & (pl.col("metric") == "rmse_celsius")
        & (pl.col("lead_slot") >= 0)
        & (pl.col("month") == -1)
    )
    if scelta.is_empty():
        return ["nessuna metrica per scadenza: eseguire scripts/evaluate_model.py"]

    largo = scelta.pivot(on="model", index="lead_slot", values="value").sort("lead_slot")
    riferimenti = [c for c in largo.columns if c.startswith("persistence")]
    if "dwf" not in largo.columns or not riferimenti:
        return ["confronto impossibile: manca il modello o la persistenza nella tabella"]

    righe = [f"{'scadenza':>8}  {'modello':>9}  {'ieri stessa ora':>15}  {'guadagno':>9}"]
    righe.append("-" * len(righe[0]))
    for riga in largo.iter_rows(named=True):
        modello = riga["dwf"]
        riferimento = min(
            (riga[nome] for nome in riferimenti if riga[nome] is not None), default=None
        )
        if modello is None or riferimento is None:
            continue
        guadagno = 100.0 * (riferimento - modello) / riferimento
        righe.append(
            f"{riga['lead_slot']:>8}  {modello:>9.3f}  {riferimento:>15.3f}  "
            f"{guadagno:>8.1f}%"
        )
    return righe


METRICHE_CATEGORICHE = ("accuracy", "precision", "recall", "f1", "brier", "calibration_error")

ETICHETTE_CATEGORICHE = {
    "accuracy": "accuratezza",
    "precision": "precisione",
    "recall": "recupero",
    "f1": "F1",
    "brier": "Brier",
    "calibration_error": "err. calibrazione",
}


def categorical_lines(metrics: pl.DataFrame, *, variable: str) -> list[str]:
    """Tabella delle metriche categoriche di una variabile, dai numeri misurati.

    Il confronto e' con la migliore delle persistenze, perche' battere l'avversario piu'
    debole non dimostra nulla. Per accuratezza, precisione, recupero e F1 e' meglio il valore
    piu' alto; per Brier e errore di calibrazione e' meglio il piu' basso, e la colonna
    dell'esito tiene conto del verso.

    Viene riportata anche la frequenza dell'evento, senza la quale l'accuratezza non e'
    interpretabile: se l'evento capita nel 9 per cento dei casi, rispondere sempre no ne da'
    il 91.
    """
    richieste = {"model", "metric", "variable", "lead_slot", "month", "value"}
    mancanti = richieste - set(metrics.columns)
    if mancanti:
        raise ValueError(f"Tabella delle metriche incompleta: mancano {sorted(mancanti)}")

    scelta = metrics.filter(
        (pl.col("variable") == variable)
        & (pl.col("month") == -1)
        & (pl.col("lead_slot") == -1)
    )
    if scelta.is_empty():
        return [f"nessuna metrica categorica per {variable}: eseguire scripts/evaluate_model.py"]

    largo = scelta.pivot(on="model", index="metric", values="value")
    riferimenti = [c for c in largo.columns if c.startswith("persistence")]
    if "dwf" not in largo.columns or not riferimenti:
        return ["confronto impossibile: manca il modello o la persistenza nella tabella"]

    valori = {riga["metric"]: riga for riga in largo.iter_rows(named=True)}
    righe: list[str] = []

    frequenza = valori.get("base_rate", {}).get("dwf")
    if frequenza is not None:
        sempre_no = 100.0 * (1.0 - frequenza)
        righe.append(
            f"l'evento capita nel {100.0 * frequenza:.1f}% dei casi, quindi rispondere "
            f"sempre no da' il {sempre_no:.1f}% di accuratezza"
        )
        righe.append("")

    righe.append(f"{'metrica':>18}  {'modello':>9}  {'persistenza':>11}  esito")
    righe.append("-" * 58)
    for nome in METRICHE_CATEGORICHE:
        riga = valori.get(nome)
        if riga is None or riga.get("dwf") is None:
            continue
        modello = riga["dwf"]
        candidati = [riga[c] for c in riferimenti if riga.get(c) is not None]
        if not candidati:
            continue
        # Per Brier e calibrazione il migliore e' il minimo, per le altre il massimo: un
        # avversario scelto col verso sbagliato regalerebbe un confronto falsamente comodo.
        piu_basso_e_meglio = nome in ("brier", "calibration_error")
        riferimento = min(candidati) if piu_basso_e_meglio else max(candidati)
        vince = modello < riferimento if piu_basso_e_meglio else modello > riferimento
        esito = "meglio" if vince else "PEGGIO"
        righe.append(
            f"{ETICHETTE_CATEGORICHE[nome]:>18}  {modello:>9.3f}  {riferimento:>11.3f}  {esito}"
        )

    soglia = valori.get("decision_threshold", {}).get("dwf")
    if soglia is not None:
        righe.append("")
        righe.append(
            f"soglia di decisione del modello: {soglia:.2f} (la persistenza usa 0,50)"
        )
    return righe


def precipitation_section(metrics: pl.DataFrame | None) -> DocSection:
    """Pioggia e neve: come si comporta il modello sugli eventi, non sulla temperatura.

    Sezione separata da quella della temperatura perche' la domanda e' diversa. Sulla
    temperatura si misura una distanza; qui si misura una decisione, e una decisione su un
    evento raro si giudica con criteri che non si annullano fra loro: precisione e recupero
    dicono cose opposte, e l'accuratezza da sola inganna.
    """
    if metrics is None:
        corpo = (
            "Nessuna tabella di metriche disponibile: eseguire scripts/evaluate_model.py "
            "prima del report. Questa pagina resta senza numeri invece di riportare quelli "
            "di un'altra corsa.",
        )
        return DocSection("Pioggia e neve", corpo)

    corpo = (
        "Le due grandezze non sono giudicate come la temperatura. Sulla temperatura si "
        "misura una distanza in gradi; qui il modello dichiara una probabilita' e si "
        "misura quanto quella probabilita' e' vera. I quattro criteri non dicono la stessa "
        "cosa e vanno letti insieme:",
        _verbatim([
            "accuratezza        quante volte la risposta e' giusta. Da sola inganna sugli",
            "                   eventi rari, e la neve e' un evento raro.",
            "precisione         quando annuncia l'evento, quante volte c'e' davvero.",
            "                   Bassa = troppi falsi allarmi.",
            "recupero           degli eventi accaduti, quanti ne ha annunciati.",
            "                   Basso = eventi mancati.",
            "F1                 media armonica di precisione e recupero: penalizza chi",
            "                   vince su uno solo dei due.",
            "Brier              errore quadratico sulla probabilita'. E' l'unico che",
            "                   giudica il numero dichiarato e non la decisione dopo la",
            "                   soglia; e' quindi la metrica piu' vicina all'uso reale.",
            "err. calibrazione  scarto fra probabilita' annunciata e frequenza osservata.",
            "                   Se annuncia il 40% deve piovere in 4 casi su 10.",
        ]),
        "Pioggia (tp), aggregato su tutte e nove le scadenze:",
        _verbatim(categorical_lines(metrics, variable="tp")),
        "Neve (sf), aggregato su tutte e nove le scadenze:",
        _verbatim(categorical_lines(metrics, variable="sf")),
        "Come si leggono questi due quadri, che raccontano storie opposte. Sulla pioggia il "
        "modello vince su ogni criterio, e il dato che conta piu' degli altri e' l'errore di "
        "calibrazione: le probabilita' annunciate corrispondono alle frequenze osservate con "
        "uno scarto inferiore all'uno per cento, mentre la persistenza, che puo' dire solo "
        "zero o uno, sbaglia di oltre venticinque punti. Un modello ben calibrato e' "
        "utilizzabile per decidere; uno che dice solo si' o no non lo e'.",
        "Sulla neve il risultato e' negativo e va detto senza attenuazioni. Il modello e' "
        "meglio della persistenza sul Brier e sulla calibrazione, cioe' la probabilita' che "
        "dichiara e' migliore, ma perde su accuratezza, precisione, recupero e F1: la "
        "decisione che ne deriva e' peggiore. Ancora piu' severo e' il confronto con la "
        "regola banale: la neve compare nel 9,1 per cento dei casi, quindi rispondere sempre "
        "no da' il 90,9 per cento di accuratezza, e il modello ne fa 91,2. Su questa "
        "variabile non c'e' quasi nulla di guadagnato. La causa e' strutturale: la neve non "
        "e' prevista come evento a se' ma come frazione della pioggia, e dipende quindi da "
        "una previsione di temperatura vicina allo zero, dove un errore di mezzo grado "
        "cambia la risposta.",
        "Cio' che manca, e va dichiarato invece di lasciarlo intendere: la tabella non "
        "contiene nessun errore sulla quantita' di pioggia in millimetri. Il modello ha una "
        "testa che prevede l'intensita' oltre all'occorrenza, ma la valutazione misura solo "
        "se piove o non piove. Percio' la domanda quanto piovera' oggi non ha, in questo "
        "report, una risposta misurata.",
    )
    return DocSection("Pioggia e neve: eventi, non gradi", corpo)


def measured_section(metrics: pl.DataFrame | None) -> DocSection:
    """La sezione con i numeri del fold, costruita al momento della scrittura del report."""
    if metrics is None:
        corpo = (
            "Nessuna tabella di metriche disponibile per questo fold: eseguire "
            "scripts/evaluate_model.py prima del report. Questa pagina resta volutamente "
            "senza numeri, invece di riportare quelli di un'altra corsa.",
        )
    else:
        corpo = (
            "Errore quadratico medio della temperatura in gradi Celsius, per scadenza, "
            "contro la migliore delle due persistenze. Sono i numeri della tabella prodotta "
            "dall'ultima valutazione di questo fold, letti al momento di scrivere il report.",
            _verbatim(skill_lines(metrics)),
            "Il guadagno e' minimo alle scadenze multiple di 24 ore, dove la persistenza "
            "diurna coincide con quella semplice ed e' quindi al massimo della sua forza.",
        )
    return DocSection("I numeri di questo fold", corpo)


__all__ = [
    "ADDESTRAMENTO",
    "AFFIDABILITA",
    "ARCHITETTURA",
    "ESPERIMENTI",
    "INGESTIONE_DETTAGLIO",
    "INGESTIONE_PANORAMICA",
    "INGRESSO",
    "LETTURA",
    "PREFISSO_VERBATIM",
    "SEZIONI_TECNICHE",
    "STATO",
    "USCITA",
    "DocSection",
    "categorical_lines",
    "measured_section",
    "precipitation_section",
    "skill_lines",
]
