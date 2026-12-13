"""Genera la matrice estesa e le schede individuali delle fonti candidate."""

from __future__ import annotations

import csv
import json
from datetime import datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
SCHEDE = ROOT / "schede"
STATI = {
    "VERIFICATO",
    "VERIFICATO_PARZIALE",
    "BLOCCATO_DA_ACCESSO",
    "NON_DISPONIBILE",
    "SCARTATO",
}
TIPI = {
    "rianalisi",
    "analisi",
    "radar",
    "satellite",
    "stazioni",
    "griglia_pluviometri",
    "neve",
    "statico",
    "benchmark",
}
CAMPI = [
    "id",
    "nome",
    "ente",
    "tipo",
    "variabili",
    "unita",
    "risoluzione_spaziale",
    "griglia_proiezione",
    "copre_dominio_H",
    "copre_pdi",
    "risoluzione_temporale",
    "inizio_archivio_verificato",
    "fine_archivio_verificata",
    "latenza_min_mediana_max",
    "fonte_latenza",
    "tempo_reale_entro_24h",
    "stesso_prodotto_archivio_e_tempo_reale",
    "byte_per_file",
    "file_per_giorno",
    "gb_per_anno_grezzo",
    "gb_totale_grezzo_periodo_utile",
    "gb_su_griglia_H",
    "formato",
    "metodo_accesso",
    "account_necessario",
    "licenza",
    "attribuzione",
    "conforme_vincoli",
    "utilita_obiettivo_1",
    "utilita_obiettivo_2",
    "utilita_obiettivo_3",
    "stato",
    "url_documentazione",
    "url_accesso",
    "data_accesso",
    "prove",
    "note",
]

# Campi: id, prodotto, ente, tipo, copertura, frequenza, URL, stato,
# variabili, periodo, accesso, evidenza, limiti.
FONTI = [
    (
        "era5",
        "ERA5 hourly reanalysis",
        "ECMWF/Copernicus CDS",
        "Rianalisi",
        "Globale",
        "oraria",
        "https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels",
        "VERIFICATO_PARZIALE",
        "meteorologia di superficie e pressione; campione tp/sf richiesto",
        "Training richiesto 2002-01-01/2026-08-11; 3 date campione",
        "CDS API; credenziali gia' esistenti, nessun valore salvato",
        "VERIFICATO: prove/cds-era5-sample-metrics.json; DOCUMENTATO: catalogo CDS",
        "STIMATO: H float32 proxy 225.791 GB per 15 variabili, "
        "4 slot/giorno e 8989 giorni; non e' volume GRIB; "
        "rianalisi non osservazione indipendente",
    ),
    ("era5t", "ERA5T near-real-time preliminary", "ECMWF/Copernicus CDS", "Rianalisi preliminare",
        "Globale",
        "oraria",
        "https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels",
        "VERIFICATO_PARZIALE",
        "campi ERA5 preliminari; accumuli da controllare",
        "finestra recente soggetta a sostituzione",
        "CDS API; credenziali presenti, nessun dataset richiesto",
        "Catalogo ERA5; stream ERA5T non interrogato",
        "Versione preliminare e ritardo di disponibilita' vanno misurati per variabile"),
    ("era5-land", "ERA5-Land hourly", "ECMWF/Copernicus CDS", "Rianalisi terrestre", "Terre emerse "
        "globali",
        "oraria",
        "https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land",
        "VERIFICATO_PARZIALE",
        "precipitazione, neve, temperature e umidita' del suolo; unita' specifiche prodotto",
        "1950-presente da catalogo; endpoint gia' acquisito",
        "CDS API",
        "Catalogo CDS gia' acquisito nelle prove locali",
        "Griglia 0.1 gradi; variabili terrestri modellate e rimappatura necessaria"),
    ("cerra", "CERRA single levels", "ECMWF/Copernicus CDS", "Rianalisi regionale", "Europa",
        "subgiornaliera, prodotto-specifica",
        "https://cds.climate.copernicus.eu/datasets/reanalysis-cerra-single-levels",
        "VERIFICATO_PARZIALE",
        "campi atmosfera/superficie; lista e unita' da fissare",
        "1984-presente secondo catalogo",
        "CDS API",
        "Catalogo CDS gia' acquisito nelle prove locali",
        "Risoluzione, copertura e dimensioni del prodotto selezionato da misurare"),
    ("cerra-land", "CERRA land products", "ECMWF/Copernicus CDS", "Rianalisi terrestre regionale",
        "Europa",
        "prodotto-specifica",
        "https://cds.climate.copernicus.eu/",
        "VERIFICATO_PARZIALE",
        "neve, suolo e precipitazione secondo prodotto; unita' da verificare",
        "prodotto-specifico",
        "CDS; dataset/termini da selezionare",
        "Catalogo CDS generico; collection non ancora verificata",
        "Non assumere equivalenza con osservazioni o ERA5-Land"),
    ("cosmo-rea6", "COSMO-REA6", "DWD", "Rianalisi regionale", "Europa centrale", "oraria secondo "
        "prodotto",
        "https://opendata.dwd.de/climate_environment/REA/COSMO_REA6/",
        "VERIFICATO_PARZIALE",
        "campi atmosferici/superficie; unita' da scheda prodotto",
        "periodo specifico non censito",
        "Open Data; endpoint gia' provato con errore TLS",
        "URL ufficiale e risposta negativa di rete nel collector",
        "Fuori dall'area locale; accesso, retention e volume non misurati"),
    ("merra2", "MERRA-2", "NASA GES DISC", "Rianalisi", "Globale", "3-hourly o prodotto-specifica",
        "https://disc.gsfc.nasa.gov/datasets?keywords=MERRA-2",
        "VERIFICATO_PARZIALE",
        "precipitazione, temperatura, vento e neve secondo collection",
        "1980-presente da documentazione generale",
        "GES DISC/Earthdata; collection non scaricata",
        "Landing NASA gia' acquisita nelle prove locali",
        "Griglia piu' grossolana di H; account e volume collection da accertare"),
    ("jra3q", "JRA-3Q", "JMA", "Rianalisi", "Globale", "subgiornaliera da verificare",
        "https://jra.kishou.go.jp/JRA-3Q/",
        "VERIFICATO_PARZIALE",
        "campi atmosferici e superficie; unita' da scheda variabile",
        "1947-presente da documentazione generale",
        "Portale/termini e accesso non verificati; TLS fallito qui",
        "URL ufficiale candidato; risposta TLS registrata",
        "Variabili, licenza, latency e file size non verificati"),
    ("ifs-oper", "ECMWF IFS operational analysis", "ECMWF", "Analisi NWP", "Globale", "cicli "
        "sinottici",
        "https://www.ecmwf.int/en/forecasts/datasets/open-data",
        "VERIFICATO_PARZIALE",
        "campi atmosfera/superficie; parametri per run da verificare",
        "operativo; storico/retention dipendono da prodotto",
        "Open Data e/o servizi ECMWF",
        "Prove catalogo/listing IFS/ECMWF gia' presenti",
        "Non confondere analisi con forecast o osservazione"),
    ("ifs-open-data", "IFS Open Data 0p25 oper", "ECMWF", "Previsione NWP", "Globale", "run "
        "00/06/12/18 UTC; step variabili",
        "https://www.ecmwf.int/en/forecasts/datasets/open-data",
        "VERIFICATO_PARZIALE",
        "t2m, msl, vento, tp, neve e campi pressione; unita' GRIB",
        "run recente osservato nelle prove precedenti",
        "Listing S3 anonimo",
        "Listing S3 gia' salvato; nessun file meteorologico in questa fase",
        "Previsione, non truth; byte citati nel vecchio CSV non ricontrollati in questa fase"),
    ("gfs", "GFS", "NOAA NCEP", "Previsione NWP", "Globale", "run 00/06/12/18 UTC; step variabili",
        "https://www.ncei.noaa.gov/products/weather-climate-models/global-forecast",
        "VERIFICATO_PARZIALE",
        "campi previsionali, precipitazione e neve secondo GRIB",
        "operativo; retention da prodotto",
        "Open Data NOAA",
        "Landing/catalogo non acquisito in questa fase",
        "Forecast concorrente; consentire solo come input passato/coerente con H puro"),
    ("gdas", "GDAS Final Analysis", "NOAA NCEP", "Analisi assimilata", "Globale", "6-hourly "
        "secondo prodotto",
        "https://www.ncei.noaa.gov/products/weather-climate-models/global-data-assimilation-system",
        "VERIFICATO_PARZIALE",
        "campi analisi atmosfera/superficie",
        "archivio prodotto-specifico",
        "Open Data NOAA da verificare",
        "Nessun asset o catalogo di prodotto salvato",
        "Non e' osservazione indipendente; periodo, lag e dimensioni non misurati"),
    ("icon-global", "ICON global", "DWD", "Previsione NWP", "Globale", "run e step "
        "prodotto-specifici",
        "https://opendata.dwd.de/weather/nwp/icon/",
        "VERIFICATO_PARZIALE",
        "campi atmosfera/superficie in GRIB",
        "operativo; retention da verificare",
        "Open Data; endpoint ha avuto errore TLS",
        "URL ufficiale e risposta TLS in prove locali",
        "Non usare come target osservativo; accesso/file size non misurati"),
    ("icon-ch", "ICON-CH", "MeteoSwiss", "Previsione NWP regionale", "Svizzera e dintorni",
        "prodotto-specifica",
        "https://opendatadocs.meteoswiss.ch/",
        "VERIFICATO_PARZIALE",
        "campi previsionali, precipitazione e neve secondo prodotto",
        "operativo; catalogo specifico da identificare",
        "Open Data/documentazione MeteoSwiss",
        "Documentazione MeteoSwiss raggiunta; prodotto ICON-CH non interrogato",
        "Copertura marginale per PDI; non e' osservazione"),
    ("arome", "AROME", "Meteo-France", "Previsione NWP regionale", "Francia e domini associati",
        "prodotto-specifica",
        "https://meteo.data.gouv.fr/",
        "VERIFICATO_PARZIALE",
        "campi previsionali ad alta risoluzione",
        "operativo; prodotto/versione da identificare",
        "Portale open data da verificare",
        "Portale Meteo-France gia' acquisito",
        "Candidato multi-model, copertura del punto e licenza da verificare"),
    ("inca", "INCA analysis - large domain, inca-v1-1h-1km", "GeoSphere Austria",
        "Analisi/previsione nowcasting",
        "Austria",
        "1H",
        "https://dataset.api.hub.geosphere.at/v1/grid/historical/inca-v1-1h-1km/metadata",
        "VERIFICATO_PARZIALE",
        "RR 1-hour precipitation sum e altri 7 parametri da metadata",
        "metadata 2011-03-15 00 UTC/2026-10-10 17 UTC; storico",
        "API pubblica; query GET RR su GeoJSON",
        "Metadata e campione RR acquisiti; vedere prove/geosphere-inca-rr e "
        "prove/geosphere-inca-sample-metrics.json",
        "Analisi storica, non precipitazione osservata indipendente o feed operativo; cella più "
        "vicina a 0.331 km dal punto"),
    ("era6", "ERA6", "ECMWF/Copernicus", "Rianalisi pianificata/candidato futuro", "Globale", "non "
        "disponibile come prodotto verificato",
        "https://www.ecmwf.int/",
        "NON_DISPONIBILE",
        "variabili e unita' non definite per un prodotto scaricabile",
        "non verificato/pubblicato per questa ricognizione",
        "nessun endpoint di dataset verificato",
        "Nessuna prova di un dataset ERA6 accessibile",
        "Non pianificare ingestione finche' non esistono collection e termini ufficiali"),
    ("opera", "OPERA radar composite", "EUMETNET", "Radar precipitazione", "Europa", "suboraria; "
        "prodotto-specifica",
        "https://www.eumetnet.eu/observations/",
        "VERIFICATO_PARZIALE",
        "riflettivita'/precipitazione, unità product-specifiche",
        "archivio e realtime da censire",
        "servizio/prodotto da identificare",
        "Solo landing EUMETNET, nessun endpoint OPERA acquisito",
        "Copertura, licenza, latency e accesso devono essere provati prima del campione"),
    ("dpc-radar", "Radar nazionale DPC", "Dipartimento Protezione Civile", "Radar precipitazione",
        "Italia",
        "suboraria, rete/prodotto-specifica",
        "https://www.protezionecivile.gov.it/it/",
        "VERIFICATO_PARZIALE",
        "precipitazione/riflettivita'; unita' da prodotto",
        "periodo e latency non accertati",
        "accesso/riuso da chiarire con DPC",
        "Nessuna serie o endpoint pubblico salvato",
        "Servono endpoint autorizzato, termini e copertura locale"),
    ("arpav-radar", "Radar e precipitazioni ARPAV", "ARPAV Veneto", "Radar/gauge osservati",
        "Veneto",
        "suboraria o oraria per prodotto",
        "https://www.arpa.veneto.it/",
        "VERIFICATO_PARZIALE",
        "precipitazione, radar e osservazioni secondo servizio",
        "periodo per singolo prodotto da verificare",
        "Portale ARPAV; API/download non provati",
        "Nessuna prova di endpoint dati in questa cartella",
        "Priorita' locale alta; stazioni/prodotti/termini/latency non misurati perche' endpoint e "
        "serie non acquisiti"),
    ("meteoswiss-radar", "MeteoSwiss radar composites", "MeteoSwiss", "Radar precipitazione",
        "Svizzera",
        "5 minuti o prodotto-specifica",
        "https://opendatadocs.meteoswiss.ch/",
        "VERIFICATO_PARZIALE",
        "precipitazione radar; unità da prodotto",
        "periodo e latenza non misurati",
        "Open Data docs; prodotto non scelto",
        "Documentazione Open Data acquisita",
        "Non copre direttamente PDI; utile solo benchmark alpino"),
    ("radolan", "RADOLAN", "DWD", "Radar precipitazione", "Germania", "5 minuti/aggregati secondo "
        "prodotto",
        "https://opendata.dwd.de/weather/radar/radolan/",
        "SCARTATO",
        "precipitazione radar",
        "prodotto-specifico",
        "Open Data ma endpoint TLS fallito",
        "Prova di fallimento TLS gia' salvata",
        "Fuori copertura geografica per target locale; riaprire solo per benchmark"),
    ("radklim", "RADKLIM", "DWD", "Radar climatologico", "Germania", "oraria/giornaliera secondo "
        "prodotto",
        "https://opendata.dwd.de/climate_environment/CDC/grids_germany/hourly/radolan/",
        "SCARTATO",
        "precipitazione radar quality-controlled",
        "prodotto-specifico",
        "Open Data ma endpoint TLS fallito",
        "Prova di fallimento TLS gia' salvata",
        "Fuori copertura geografica per target locale; non misura PDI"),
    ("geosphere-radar", "GeoSphere radar products", "GeoSphere Austria", "Radar precipitazione",
        "Austria",
        "prodotto-specifica",
        "https://data.hub.geosphere.at/",
        "VERIFICATO_PARZIALE",
        "precipitazione/riflettivita' secondo prodotto",
        "periodo e latency n.d.",
        "Catalogo/API GeoSphere",
        "Catalogo generico acquisito, prodotto radar non selezionato",
        "Candidato benchmark alpino, copertura PDI da verificare"),
    ("imerg-early", "GPM IMERG Early V07", "NASA GPM", "Satellite precipitation", "60S-60N", "30 "
        "minutes",
        "https://gpm.nasa.gov/data/imerg",
        "VERIFICATO_PARZIALE",
        "precipitation rate and quality flags per product file",
        "CMR collection begins in 1998; one recent granule identified",
        "Public CMR metadata and anonymous HEAD; unauthenticated ranged GET redirects to Earthdata "
        "Login",
        "CMR metadata and HEAD are public; HTTP 200 object HEAD measured at 7,173,944 bytes; "
        "ranged GET redirected to urs.earthdata.nasa.gov/oauth/authorize with zero payload bytes "
        "received",
        "One metadata-update proxy is not publication latency; file content requires Earthdata "
        "authentication; no payload, pixel, archive parity, or three-time latency check; 60S-60N "
        "does not cover all H latitudes"),
    ("imerg-late", "GPM IMERG Late V07", "NASA GPM", "Satellite precipitation", "60S-60N", "30 "
        "minutes",
        "https://gpm.nasa.gov/data/imerg",
        "VERIFICATO_PARZIALE",
        "precipitation rate and quality flags",
        "CMR collection begins in 1998; one recent granule identified",
        "Public CMR metadata; HDF5 file not requested",
        "CMR granule valid 2026-10-10 03:30-03:59 UTC, updated at 18:23 UTC; file/access not "
        "measured",
        "Single CMR valid-time/update proxy, not publication latency; file size, account, license, "
        "and access not verified"),
    ("imerg-final", "GPM IMERG Final V07", "NASA GPM", "Precipitazione satellitare", "60S-60N",
        "30 minuti",
        "https://gpm.nasa.gov/data/imerg",
        "VERIFICATO_PARZIALE",
        "precipitazione mm/h e quality flags",
        "1998-presente per famiglia",
        "NASA Earthdata; asset non scaricato",
        "CMR record IMERG V07 gia' acquisito",
        "Final ritardato; non soddisfa da solo operativita' entro 24h senza prova"),
    ("hsaf-precip", "H SAF precipitation product family", "EUMETSAT H SAF", "Precipitazione "
        "satellitare",
        "Europa/globale per product ID",
        "product-specifica",
        "https://hsaf.meteoam.it/",
        "VERIFICATO_PARZIALE",
        "precipitazione e quality flags per prodotto",
        "product-specifico",
        "termini/account per prodotto da chiarire",
        "Landing H SAF gia' acquisita; nessun product ID selezionato",
        "Non trattare la famiglia come dataset singolo; scegliere prodotto e stream"),
    ("msg-mpe", "MSG Multi-sensor Precipitation Estimate", "EUMETSAT", "Precipitazione satellitare",
        "Europa/Africa per prodotto",
        "15 minuti circa, da verificare",
        "https://www.eumetsat.int/",
        "VERIFICATO_PARZIALE",
        "stima di precipitazione; unita'/flags da prodotto",
        "periodo e latency da verificare",
        "Data Store/account secondo collection",
        "Nessun prodotto MPE o asset acquisito",
        "Candidato rapido, availability e licenza non provate"),
    ("gsmap", "GSMaP", "JAXA/EORC", "Precipitazione satellitare", "quasi globale", "oraria per "
        "stream",
        "https://sharaku.eorc.jaxa.jp/GSMaP/",
        "VERIFICATO_PARZIALE",
        "precipitazione e quality flags product-specific",
        "periodo/stream da verificare",
        "Accesso/registrazione da verificare",
        "Landing JAXA gia' acquisita",
        "Latenza e versione non misurate"),
    ("cmorph", "CMORPH", "NOAA CPC", "Precipitazione satellitare", "globale/regionale secondo "
        "prodotto",
        "30 minuti o giornaliera per prodotto",
        "https://www.cpc.ncep.noaa.gov/products/janowiak/cmorph_description.html",
        "VERIFICATO_PARZIALE",
        "precipitazione; formato/unità product-specific",
        "periodo specifico n.d.",
        "NOAA CPC data access da verificare",
        "Nessun endpoint/file CMORPH acquisito",
        "Latenza e accesso corrente non provati"),
    ("persiann", "PERSIANN-CDR", "UC Irvine/NOAA", "Precipitazione satellitare", "globale",
        "giornaliera per CDR",
        "https://chrsdata.eng.uci.edu/",
        "VERIFICATO_PARZIALE",
        "precipitazione giornaliera mm",
        "periodo/versione da verificare",
        "Portale dati; termini da verificare",
        "Nessun prodotto o asset acquisito",
        "Climatologia/benchmark, non label a 6 ore"),
    ("chirps", "CHIRPS", "UCSB/Climate Hazards Center", "Precipitazione satellitare fusa",
        "50S-50N",
        "pentadale/giornaliera secondo versione",
        "https://www.chc.ucsb.edu/data/chirps",
        "VERIFICATO_PARZIALE",
        "precipitazione mm",
        "1981-presente secondo famiglia",
        "Download pubblico da verificare",
        "Nessun asset CHIRPS acquisito",
        "Copertura non include tutte le latitudini H e cadenza non subgiornaliera"),
    ("eobs", "E-OBS", "Copernicus/KNMI partners", "Griglia osservativa interpolata", "Europa",
        "giornaliera",
        "https://surfobs.climate.copernicus.eu/dataaccess/access_eobs.php",
        "VERIFICATO_PARZIALE",
        "precipitazione mm/day, temperatura e altre variabili",
        "1950-presente secondo versione",
        "Download/termini da selezionare",
        "Pagina accesso E-OBS gia' acquisita",
        "Non idoneo a target 6h; interpolato, non osservazione indipendente di cella"),
    ("spartacus", "SPARTACUS", "GeoSphere Austria", "Griglia osservativa", "Austria", "giornaliera "
        "o prodotto-specifica",
        "https://data.hub.geosphere.at/",
        "VERIFICATO_PARZIALE",
        "precipitazione/temperatura; unita' prodotto-specifiche",
        "periodo da dataset",
        "API/catalogo GeoSphere",
        "Catalogo GeoSphere generico salvato",
        "Benchmark alpino, copertura punto da controllare"),
    ("griglie-italia", "Griglie osservate nazionali/regionali Italia", "ISPRA/SCIA e servizi "
        "regionali",
        "Griglia osservativa",
        "Italia",
        "giornaliera o prodotto-specifica",
        "https://scia.isprambiente.it/",
        "VERIFICATO_PARZIALE",
        "precipitazione e temperatura; unità per dataset",
        "serie e versione da censire",
        "Portali istituzionali, licenze da dataset",
        "Nessun prodotto specifico acquisito",
        "SCIA e griglie regionali non equivalgono a osservazioni 6h"),
    ("apgd", "Alpine Precipitation Grid Dataset", "ETH/partner scientifici", "Griglia "
        "precipitazione",
        "Alpi",
        "giornaliera",
        "https://www.envidat.ch/",
        "VERIFICATO_PARZIALE",
        "precipitazione giornaliera; unita' da prodotto",
        "periodo/versione non verificati",
        "Repository EnviDat; licenza per record",
        "Nessun record APGD acquisito",
        "Candidato validazione alpina, cadenza daily"),
    ("mswep", "MSWEP", "GloH2O", "Precipitazione multi-source", "globale", "3-hourly/daily per "
        "versione",
        "https://www.gloh2o.org/mswep/",
        "VERIFICATO_PARZIALE",
        "precipitazione mm secondo prodotto",
        "periodo/versione da verificare",
        "Termini e accesso da prodotto",
        "Nessun asset MSWEP acquisito",
        "Prodotto fuso: dipendenza da gauge/satellite e latency da documentare"),
    ("modis-mod10a1", "MODIS MOD10A1 V061", "NASA NSIDC", "Snow cover ottico", "globale terrestre",
        "500 m; giornaliero",
        "https://nsidc.org/data/mod10a1/versions/61",
        "VERIFICATO_PARZIALE",
        "snow cover fraction/quality flags",
        "2000-presente da CMR",
        "NASA Earthdata; asset non scaricato",
        "Record CMR MOD10A1 gia' acquisito",
        "Nuvole/maschere; snow cover non SWE ne' snowfall"),
    ("viirs-snow", "VIIRS snow cover", "NASA/NOAA", "Snow cover ottico", "emisfero/globale secondo "
        "sensore",
        "giornaliera",
        "https://www.ncei.noaa.gov/products/satellite/viirs",
        "VERIFICATO_PARZIALE",
        "snow cover e quality flags, prodotto-specifico",
        "periodo da collection",
        "Catalogo/asset da verificare",
        "Nessun record VIIRS salvato",
        "Nuvole e mapping; non misura SWE fresca direttamente"),
    ("ims", "NOAA IMS snow and ice", "NOAA NESDIS", "Snow/ice extent multisensore", "emisfero nord",
        "giornaliera",
        "https://www.nesdis.noaa.gov/our-environment/ice-and-snow/ims-snow-and-ice-products",
        "VERIFICATO_PARZIALE",
        "classe neve/ghiaccio e quality metadata",
        "periodo/prodotto da verificare",
        "Accesso prodotto da individuare",
        "URL candidato NOAA gia' provato; HTTP 404 per URL specifico",
        "404 del path non prova assenza del prodotto; griglia grossolana"),
    ("hsaf-snow", "H SAF snow product family", "EUMETSAT H SAF", "Neve satellitare",
        "Europa/globale per prodotto",
        "product-specifica",
        "https://hsaf.meteoam.it/",
        "VERIFICATO_PARZIALE",
        "snow cover/SWE secondo product ID",
        "periodo e latency da selezionare",
        "termini/account per prodotto",
        "Landing H SAF salvata; product ID non scelto",
        "Scegliere prodotto, flags, unità e accesso prima dell'uso"),
    ("globsnow", "GlobSnow", "FMI/ESA", "SWE e snow extent", "emisfero nord", "giornaliera o "
        "mensile secondo prodotto",
        "https://www.globsnow.info/",
        "VERIFICATO_PARZIALE",
        "SWE mm e snow extent per prodotto",
        "versione/periodo da verificare",
        "Portale scientifico; licenza da record",
        "Nessun prodotto GlobSnow acquisito",
        "Risolve snowpack piu' che neve fresca a 24/72h; montagna complessa"),
    ("clms-sce", "Copernicus CLMS Snow Cover Extent", "Copernicus Land Monitoring Service", "Snow "
        "cover ottico",
        "Europa",
        "daily/dekadale secondo prodotto",
        "https://land.copernicus.eu/en/products/snow/snow-cover-extent-europe",
        "VERIFICATO_PARZIALE",
        "snow cover extent e flags",
        "dataset-specifico",
        "CLMS Data Space/termini da collection",
        "Pagina prodotto e fatto di ingestione riportati nel piano; asset/store non consultati",
        "Non leggere lo store esistente; dato non equivale a SWE fresca"),
    ("amsr2-snow", "AMSR2 snow products", "JAXA", "Neve/SWE passiva microonde", "globale secondo "
        "prodotto",
        "daily/product-specifica",
        "https://www.eorc.jaxa.jp/AMSR/",
        "VERIFICATO_PARZIALE",
        "SWE/snow depth per prodotto",
        "periodo/versione da verificare",
        "Accesso/registrazione da verificare",
        "Nessun asset AMSR2 acquisito",
        "Risoluzione effettiva grossolana in montagna e retrieval incerto"),
    ("slf-snow", "SLF snow observations/products", "WSL Institute for Snow and Avalanche Research",
        "Neve/stazioni",
        "Svizzera e Alpi",
        "stazione/prodotto-specifica",
        "https://www.slf.ch/en/",
        "VERIFICATO_PARZIALE",
        "altezza neve, SWE e meteo secondo stazione",
        "retention per stazione da verificare",
        "Portale/termini da verificare",
        "Nessuna serie SLF acquisita",
        "Benchmark alpino; accesso e distanza da PDI non determinati per mancanza di catalogo e "
        "serie acquisiti"),
    ("arpav-snow", "ARPAV snow stations/products", "ARPAV Veneto", "Neve/stazioni", "Veneto",
        "stazione/prodotto-specifica",
        "https://www.arpa.veneto.it/",
        "VERIFICATO_PARZIALE",
        "altezza neve, precipitazione, temperatura secondo stazione",
        "periodo per stazione n.d.",
        "Portale; API e riuso da verificare",
        "Nessuna serie o elenco stazioni acquisiti in questa fase",
        "Massima priorita' locale; misure, IDs, quote, distanze non ancora verificate"),
    ("meteotrentino-snow", "Meteotrentino snow network", "Provincia autonoma di Trento",
        "Neve/stazioni",
        "Trentino",
        "stazione/prodotto-specifica",
        "https://www.meteotrentino.it/",
        "VERIFICATO_PARZIALE",
        "neve, precipitazione e temperatura secondo stazione",
        "periodo e cadenza n.d.",
        "Portale/API da identificare",
        "Nessun catalogo locale acquisito",
        "Candidato alpino vicino; distanze e serie non provate"),
    ("bolzano-snow", "Hydrographic Office snow stations", "Provincia autonoma di Bolzano",
        "Neve/stazioni",
        "Alto Adige",
        "stazione/prodotto-specifica",
        "https://meteo.provincia.bz.it/",
        "VERIFICATO_PARZIALE",
        "altezza neve/SWE e meteo per stazione",
        "periodo per stazione non determinato perche' catalogo e serie non acquisiti",
        "Portale provinciale da verificare",
        "Nessun catalogo o serie acquisiti",
        "Candidato montano; distanza, metadata e latency non misurati per mancanza di record "
        "stazionali"),
    ("geosphere-snow", "GeoSphere snow observations/products", "GeoSphere Austria",
        "Neve/stazioni/griglie",
        "Austria",
        "10 min/hourly/daily per dataset",
        "https://dataset.api.hub.geosphere.at/v1/",
        "VERIFICATO_PARZIALE",
        "neve/temperatura/precipitazione secondo dataset",
        "stazioni orarie dal 2002 riportate nel piano; non verificate qui",
        "Catalogo pubblico; serie non interrogate",
        "Cataloghi GeoSphere gia' acquisiti; fatto di copertura riportato in agent/todo.md",
        "Non copre PDI direttamente; dati e download non misurati"),
    ("meteomont", "Meteomont snow network", "Comando Unita' Forestali/Carabinieri", "Neve/stazioni",
        "Italia montana",
        "stazione/prodotto-specifica",
        "https://www.carabinieri.it/",
        "VERIFICATO_PARZIALE",
        "neve e condizioni montane secondo stazione",
        "periodo/cadenza n.d.",
        "Accesso e termini da individuare",
        "Nessun endpoint ufficiale di serie acquisito",
        "Richiede catalogo, metadata, distanza e diritto di riuso"),
    ("arpav-stations", "ARPAV hourly precipitation stations", "ARPAV Veneto", "Stazioni osservate",
        "Veneto",
        "hourly for PREC sensor (historical form)",
        "https://www.ambienteveneto.it/datiorari/getXmlStazioniOrari.php?anno=2026&sensore=PREC",
        "VERIFICATO_PARZIALE",
        "PREC precipitation in mm from the 2026 station catalog",
        "2026 station catalog; HTML view date tokens 2026-09-01/2026-10-02",
        "Public catalog and view; historical export up to 5 years requested by email",
        "194 PREC stations; 20 within 30 km, nearest Domegge di Cadore at 6.48 km; HTML sample "
        "values not decoded",
        "Latest date token is 2026-10-02; table values not decoded, so <=24 h availability is not "
        "demonstrated; email export not requested"),
    ("bolzano-stations", "South Tyrol weather stations", "Provincia autonoma di Bolzano",
        "Stazioni osservate",
        "Alto Adige",
        "live snapshot; per-sensor frequency and archive unknown",
        "https://static-meteo.provincia.bz.it/stations-data/website/valley.json",
        "VERIFICATO_PARZIALE",
        "N precipitation in mm and other variables listed in the official sensor dictionary",
        "One live snapshot dated 2026-10-10 19:50 UTC; archive period not verified",
        "Public JSON station feeds; unauthenticated sample GET succeeded",
        "123 stations across valley/mountain/watercourse feeds; one precipitation station within "
        "30 km",
        "One valid-time-age sample is not publication latency; archive, reuse terms, and repeated "
        "freshness remain unverified"),
    (
        "trentino-stations",
        "Meteotrentino daily station observations and snow map",
        "Provincia autonoma di Trento",
        "Stazioni osservate",
        "Trentino",
        "daily aggregates; snow-map cadence unknown",
        "https://www.meteotrentino.it/",
        "VERIFICATO_PARZIALE",
        (
            "daily temperature min/max, total precipitation, max wind; snow JSON fields "
            "HN/HS with units unverified"
        ),
        "sampled daily records 2026-10-04/2026-10-09; archive retention unknown",
        (
            "Public JSON feeds declared by the official map client; unauthenticated "
            "sample GETs returned HTTP 200"
        ),
        (
            "104 station locations mapped to 104 of 109 IDs on the latest aggregate "
            "day; none within 30 km; nearest 45.76 km"
        ),
        (
            "One sample only; units, license, archive parity, publication latency, and "
            "local representativeness remain unverified"
        ),
    ),
    ("geosphere-stations", "GeoSphere historical hourly station dataset klima-v1-1h", "GeoSphere "
        "Austria",
        "Stazioni osservate",
        "Austria; catalogo metadata con 517 stazioni",
        "1H",
        "https://dataset.api.hub.geosphere.at/v1/station/historical/klima-v1-1h/metadata",
        "VERIFICATO_PARZIALE",
        "RSX precipitazione mm; SCH altezza neve cm; TTX temperatura aria 2 m C; altri 57 "
        "parametri/flags nel metadata",
        "Dataset dichiarato 1880-04-01/2024-09-01 23 UTC; Sillian metadata valid_from 1996-11-01",
        "API metadata pubblico; response_formats GeoJSON/CSV; nessuna serie richiesta",
        "VERIFICATO: prove/geosphere-stations-all e geosphere-hourly-metadata HTTP 200; "
        "DOCUMENTATO: endpoints e CC BY 4.0 nelle prove API",
        "STIMATO: haversine dal punto PDI; 1 metadata station entro 30 km (SILLIAN "
        "19505, 27.61 km, 1081.4 m) e 15 entro 60 km; periodo metadata non prova copertura valori; "
        "il prodotto storico termina nel 2024 e non e' feed operativo entro 24h"),
    ("wis2", "WIS2 observation exchange", "WMO", "Trasporto messaggi osservativi", "Globale",
        "near-real-time, messaggio-specifica",
        "https://wmo.int/activities/wis2",
        "VERIFICATO_PARZIALE",
        "SYNOP/METAR e messaggi secondo broker",
        "realtime; retention dipende dal broker",
        "Broker/policy specifici",
        "Landing/catalogo candidato gia' nel collector; endpoint non verificato",
        "Non e' archivio uniforme; latency, diritti e stazioni dipendono dal broker"),
    ("noaa-isd", "Integrated Surface Database / Global Hourly", "NOAA NCEI", "Stazioni osservate",
        "Globale",
        "oraria/suboraria secondo stazione",
        "https://www.ncei.noaa.gov/data/global-hourly/doc/",
        "VERIFICATO_PARZIALE",
        "precipitazione, T, vento, pressione e present weather",
        "periodo variabile per stazione",
        "Catalogo NCEI; URL ha avuto problema TLS qui",
        "Endpoint docs candidato nel collector, TLS non riuscito",
        "Usare identificativo stazione + inventory + serie; missingness/QC e latency da misurare"),
    ("ghcn-d", "GHCN-Daily", "NOAA NCEI", "Stazioni osservate", "Globale", "giornaliera",
        "https://www.ncei.noaa.gov/products/land-based-station/global-historical-climatology-network-daily",
        "VERIFICATO_PARZIALE",
        "precipitazione mm/day e T max/min C",
        "variabile per stazione",
        "Open Data NCEI; dati non scaricati",
        "Pagina prodotto gia' acquisita",
        "Daily utile per climatologia/QA, non per accumuli 6h"),
    ("ecad", "ECA&D station observations", "European Climate Assessment & Dataset", "Stazioni "
        "osservate",
        "Europa",
        "daily; sottoprogetto-specifico",
        "https://www.ecad.eu/",
        "VERIFICATO_PARZIALE",
        "precipitazione, T max/min e indicatori",
        "serie per stazione da verificare",
        "Download/uso secondo policy del record",
        "Nessun catalogo/serie ECA&D acquisito",
        "Daily e copertura/diritti da verificare per ogni stazione"),
    ("meteogalicia-stations", "MeteoGalicia station network and hourly history", "MeteoGalicia",
        "Stazioni osservate",
        "Galizia",
        "storico orario annunciato",
        "https://www.meteogalicia.gal/web/observacion/rede",
        "VERIFICATO_PARZIALE",
        "variabili meteo per stazione; lista/unita' non estratte",
        "storico annunciato dal 2025; retention non verificata",
        "Servizio JSON annunciato; endpoint/parametri non risolti",
        "Pagine rete/servizi/aggiornamenti gia' salvate; risposte raw erano shell SPA",
        "Non copre PDI; esclusa dal prioritario locale"),
    ("aemet-stations", "AEMET OpenData observations", "AEMET", "Stazioni osservate", "Spagna",
        "prodotto-specifica",
        "https://opendata.aemet.es/centrodedescargas/inicio",
        "VERIFICATO_PARZIALE",
        "climatologia giornaliera e osservazioni secondo API",
        "periodo per stazione da verificare",
        "AEMET offers an API key request flow; requirement for the station product is unverified; "
        "no key obtained",
        "Home and FAQ pages are accessible; FAQ answers and the specific endpoint were not "
        "verified; candidate path returned HTTP 404",
        "The candidate-path 404 does not prove access restriction; source is distant from the "
        "Alpine target"),
    ("ipma-stations", "Station metadata and observation API", "IPMA", "Stazioni osservate",
        "Portogallo",
        "catalogo stazioni; cadenza non inclusa nel metadata JSON acquisito",
        "https://api.ipma.pt/open-data/observation/meteorology/stations/stations.json",
        "VERIFICATO_PARZIALE",
        "coordinate/ID/nome nel catalogo; variabili e unita' non incluse",
        "serie non verificate",
        "Catalogo metadata pubblico; endpoint dati non chiamato",
        "GeoJSON stazioni gia' salvato nel precedente inventario",
        "227 stazioni erano riferite al PDI spagnolo, non utilizzabili per PDI"),
    ("radiosonde", "Upper-air radiosonde archive", "NOAA/WMO/national services", "Radiosondaggi",
        "Globale, stazioni radiosondaggio",
        "00/12 UTC tipica, da stazione",
        "https://weather.uwyo.edu/upperair/",
        "VERIFICATO_PARZIALE",
        "profili P/T/q/vento, unita' e livelli da provider",
        "periodo variabile per stazione",
        "provider/policy da verificare",
        "Nessuna serie radiosonda acquisita",
        "Copertura verticale utile a H ma coarse/irregolare; stazioni e latency da censire"),
    ("satellite-sounder", "Satellite sounding profiles", "EUMETSAT/NASA/NOAA", "Osservazioni "
        "satellitari",
        "Globale",
        "orbita/passaggio",
        "https://www.eumetsat.int/",
        "VERIFICATO_PARZIALE",
        "profili temperatura/umidita' e quality flags per sensor",
        "missione/collection-specifico",
        "Data Store/Earthdata secondo sensore",
        "Nessun prodotto sounding selezionato",
        "Asincrono, retrieval e latency da validare; non sostituisce osservazioni locali"),
    ("msg-seviri", "Meteosat SEVIRI archive", "EUMETSAT", "Osservazioni satellitari",
        "Europa/Africa",
        "15 minuti circa",
        "https://www.eumetsat.int/meteosat-imagery",
        "VERIFICATO_PARZIALE",
        "canali radiometrici e derivati; unita' sensore-specifiche",
        "archivio locale dichiarato 15.5 GB nel piano, non consultato",
        "Archivio Data Store/licenza da verificare",
        "Piano locale segnala archivio da 15.5 GB; store non letto",
        "Vincolo esplicito: nessun accesso ai dati/store fuori prove consentite"),
    ("static-dem", "Copernicus DEM GLO-30/GLO-90", "Copernicus/ESA", "Topografia statica",
        "Globale terre emerse",
        "30/90 m statico",
        "https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM",
        "VERIFICATO_PARZIALE",
        "elevazione m; slope/aspect derivabili",
        "statico; epoca prodotto",
        "Landing verificata, asset/licenza non controllati",
        "Pagina prodotto gia' acquisita",
        "Covariata, non target; byte e processing del tile locale non misurati perche' il tile non "
        "e' stato richiesto"),
    ("static-landcover", "Copernicus land cover products", "Copernicus CLMS", "Superficie statica",
        "Europa/globale per prodotto",
        "prodotto-specifica",
        "https://land.copernicus.eu/",
        "VERIFICATO_PARZIALE",
        "land cover class/vegetation; legenda per prodotto",
        "anno/versione specifici",
        "Collection/termini da selezionare",
        "Nessuna collection scelta",
        "Covariata statica; mismatch temporale e licenza da verificare"),
    ("static-land-sea", "Land-sea mask", "Copernicus/ECMWF", "Maschera statica", "Globale",
        "griglia prodotto-specifica",
        "https://cds.climate.copernicus.eu/",
        "VERIFICATO_PARZIALE",
        "classificazione terra/mare, adimensionale",
        "statico/versione-specifico",
        "Catalogo da dataset",
        "Nessun asset acquisito",
        "Necessario per domain mask/regridding; non target"),
    ("static-soil", "Soil type/soil properties", "HWSD/SoilGrids/ISRIC", "Suolo statico", "Globale",
        "prodotto-specifica",
        "https://www.isric.org/explore/soilgrids",
        "VERIFICATO_PARZIALE",
        "classi/percentuali/soil properties, unita' variabili",
        "epoca/versione prodotto",
        "Portale/termini da verificare",
        "Nessun asset acquisito",
        "Covariata statica; impatto diretto neve da dimostrare"),
    ("benchmark-persistence", "Diurnal persistence baseline", "Derivato localmente da input H",
        "Benchmark",
        "Dominio H/punto",
        "stessi slot H",
        "https://doi.org/10.1175/WAF-D-19-0120.1",
        "VERIFICATO_PARZIALE",
        "ripete lo stesso slot del giorno precedente; definizione protocollo",
        "periodo di validazione H",
        "derivazione locale, nessun accesso esterno",
        "Baseline specificata nelle convenzioni locali; calcolo non eseguito qui",
        "Confronto minimo richiesto; misurare su split temporale senza leakage"),
    ("benchmark-climatology", "Seasonal climatology baseline", "Derivato da training H",
        "Benchmark",
        "Dominio H/punto",
        "slot e giorno dell'anno",
        "https://doi.org/10.1175/WAF-D-19-0120.1",
        "VERIFICATO_PARZIALE",
        "statistiche target per stagione/lead",
        "training-only",
        "derivazione locale",
        "Nessun benchmark calcolato",
        "Evitare leakage temporale; confrontare SWE 24/72h"),
    ("benchmark-era5", "ERA5 reanalysis reference", "ECMWF/Copernicus", "Benchmark rianalisi",
        "Globale",
        "oraria",
        "https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels",
        "VERIFICATO_PARZIALE",
        "tp/sf e campi H",
        "training indicato 2002-01-01/2026-08-11",
        "CDS API",
        "Catalogo ERA5 salvato; output benchmark non calcolato",
        "Non indipendente dall'input se H usa ERA5; dichiarare confronto diagnostico"),
    ("benchmark-observations", "Station/radar independent verification", "reti nazionali/regionali",
        "Benchmark osservativo",
        "Alpi e punto target",
        "subdaily richiesta",
        "https://www.arpa.veneto.it/",
        "VERIFICATO_PARZIALE",
        "precipitazione osservata; neve/SWE se disponibile",
        "per stazione/prodotto",
        "accesso/termini da verificare",
        "Nessuna serie locale acquisita",
        "Da rendere indipendente da analisi/forecast e valutare QC/missingness"),
]

with (Path(__file__).parent / "candidati_sezione_3.json").open(
    encoding="utf-8"
) as file_candidati:
    CANDIDATI_EXTRA = json.load(file_candidati)
CANDIDATI_PER_ID = {candidato["id"]: candidato for candidato in CANDIDATI_EXTRA}


def _stato_candidato(candidato: dict[str, str]) -> str:
    stato_esplicito = candidato.get("stato")
    if stato_esplicito:
        if stato_esplicito not in STATI:
            raise ValueError(f"Invalid candidate status for {candidato['id']}: {stato_esplicito}")
        return stato_esplicito
    prova_path = ROOT / "prove" / candidato["id"] / "risposta.json"
    if not prova_path.is_file():
        return "VERIFICATO_PARZIALE"
    prova = json.loads(prova_path.read_text(encoding="utf-8"))
    return (
        "BLOCCATO_DA_ACCESSO"
        if prova.get("codice_http") in {401, 403}
        else "VERIFICATO_PARZIALE"
    )


def _evidenza_candidato(candidato: dict[str, str]) -> str:
    prova_path = ROOT / "prove" / candidato["id"] / "risposta.json"
    if not prova_path.is_file():
        return f"No HTTP sample; access is unassessed; {candidato['evidenza']}"
    prova = json.loads(prova_path.read_text(encoding="utf-8"))
    codice = prova.get("codice_http")
    if codice == 200:
        return (
            f"Endpoint candidato HTTP 200; prova {prova_path.relative_to(ROOT).as_posix()}; "
            f"{candidato['evidenza']}"
        )
    if codice in {401, 403}:
        return (
            f"Access control observed: HTTP {codice}; proof "
            f"{prova_path.relative_to(ROOT).as_posix()}; {candidato['evidenza']}"
        )
    if codice is not None:
        return (
            f"Candidate URL returned HTTP {codice}; this alone does not establish access "
            f"restriction; proof {prova_path.relative_to(ROOT).as_posix()}; {candidato['evidenza']}"
        )
    return (
        f"No HTTP status; transport/DNS/TLS failure does not establish access restriction; "
        f"proof {prova_path.relative_to(ROOT).as_posix()}; {candidato['evidenza']}"
    )


FONTI.extend(
    (
        candidato["id"],
        candidato["nome"],
        candidato["ente"],
        candidato["tipologia"],
        candidato["copertura"],
        candidato["frequenza"],
        candidato["url"],
        _stato_candidato(candidato),
        candidato["variabili"],
        candidato["periodo"],
        candidato["accesso"],
        _evidenza_candidato(candidato),
        candidato["limiti"],
    )
    for candidato in CANDIDATI_EXTRA
)


def _tipo_finale(tipologia: str) -> str:
    valore = tipologia.casefold()
    if "benchmark" in valore:
        return "benchmark"
    if "radiosondagg" in valore or "osservativ" in valore or "scambio" in valore:
        return "stazioni"
    if "multi-source" in valore or "multi source" in valore or "fus" in valore:
        return "griglia_pluviometri"
    if "nowcasting" in valore and "analisi" in valore:
        return "analisi"
    if "previsione" in valore or "forecast" in valore:
        return "benchmark"
    if "rianalisi" in valore:
        return "rianalisi"
    if "analisi" in valore:
        return "analisi"
    if "radar" in valore:
        return "radar"
    if "stazioni" in valore or "stazione" in valore:
        return "stazioni"
    if "radiosondagg" in valore:
        return "stazioni"
    if "neve" in valore or "snow" in valore:
        return "neve"
    if "satellit" in valore:
        return "satellite"
    if "griglia" in valore:
        return "griglia_pluviometri"
    if "static" in valore or "topografia" in valore or "superficie" in valore:
        return "statico"
    if "precipitazione" in valore or "pioggia" in valore:
        return "griglia_pluviometri"
    if "satellit" in valore:
        return "satellite"
    raise ValueError(f"Tipologia senza categoria ammessa: {tipologia!r}")


def _data_accesso(prove_locali: str) -> str:
    date_accesso: set[str] = set()
    for riferimento in prove_locali.split(";"):
        riferimento = riferimento.strip()
        if not riferimento.startswith("prove/"):
            continue
        percorso = (ROOT / riferimento).resolve()
        if ROOT.resolve() not in percorso.parents or not percorso.is_file():
            continue
        try:
            prova = json.loads(percorso.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        elementi = prova if isinstance(prova, list) else [prova]
        for elemento in elementi:
            if not isinstance(elemento, dict):
                continue
            timestamp = (
                elemento.get("rilevato_utc")
                or elemento.get("retrieved_at_utc")
                or elemento.get("measured_at_utc")
            )
            if isinstance(timestamp, str) and len(timestamp) >= 10:
                date_accesso.add(timestamp[:10])
            for tentativo in elemento.get("tentativi", []):
                if isinstance(tentativo, dict):
                    timestamp = tentativo.get("rilevato_utc")
                    if isinstance(timestamp, str) and len(timestamp) >= 10:
                        date_accesso.add(timestamp[:10])
    if not date_accesso:
        return "n.d.: le prove collegate non registrano una data di accesso leggibile"
    return "; ".join(sorted(date_accesso))


def _normalizza_campi_enum(riga: dict[str, str]) -> None:
    prefissi_ammessi = {
        "copre_dominio_H": {
            "tutto": "tutto",
            "parziale": "parziale",
            "partial": "parziale",
            "n.d.": "n.d.",
        },
        "copre_pdi": {
            "si": "si",
            "yes": "si",
            "no": "no",
            "n.d.": "n.d.",
            "campione api": "si",
        },
        "fonte_latenza": {
            "misurata": "misurata",
            "documentazione": "documentazione",
            "n.d.": "n.d.",
            "single": "n.d.",
        },
        "tempo_reale_entro_24h": {
            "si": "si",
            "no": "no",
            "n.d.": "n.d.",
            "one": "n.d.",
            "indicated": "n.d.",
            "not": "n.d.",
        },
        "stesso_prodotto_archivio_e_tempo_reale": {
            "si": "si",
            "no": "no",
            "n.d.": "n.d.",
        },
        "account_necessario": {
            "si": "si",
            "yes": "si",
            "no": "no",
            "n.d.": "n.d.",
        },
        "conforme_vincoli": {
            "si": "si",
            "no": "no",
            "parziale": "no",
            "partial": "no",
            "n.d.": "n.d.",
        },
        "utilita_obiettivo_1": {
            "alta": "alta",
            "high": "alta",
            "media": "media",
            "medium": "media",
            "bassa": "bassa",
            "low": "bassa",
            "nessuna": "nessuna",
            "none": "nessuna",
            "n.d.": "bassa",
        },
        "utilita_obiettivo_2": {
            "alta": "alta",
            "high": "alta",
            "media": "media",
            "medium": "media",
            "bassa": "bassa",
            "low": "bassa",
            "nessuna": "nessuna",
            "none": "nessuna",
            "n.d.": "bassa",
        },
        "utilita_obiettivo_3": {
            "alta": "alta",
            "high": "alta",
            "media": "media",
            "medium": "media",
            "bassa": "bassa",
            "low": "bassa",
            "nessuna": "nessuna",
            "none": "nessuna",
            "n.d.": "bassa",
        },
    }
    for campo, mappa in prefissi_ammessi.items():
        valore = riga[campo].strip()
        prefisso, separatore, dettaglio = valore.partition(":")
        if prefisso.casefold() not in mappa:
            elementi = prefisso.split(maxsplit=1)
            prefisso = elementi[0].rstrip(",").strip()
            resto_prefisso = elementi[1].lstrip(", (\t") if len(elementi) > 1 else ""
            dettaglio = f"{resto_prefisso}: {dettaglio}" if separatore else resto_prefisso
        chiave = prefisso.casefold()
        if campo == "tempo_reale_entro_24h" and valore.casefold().startswith(
            "one sample available within 24 h"
        ):
            categoria = "si"
        else:
            categoria = mappa.get(chiave)
        if categoria is None:
            raise ValueError(f"Prefisso enum non gestito in {campo}: {valore!r}")
        if campo == "conforme_vincoli" and chiave in {"parziale", "partial"}:
            dettaglio = f"conformita' parziale; {dettaglio}".rstrip("; ")
        if campo.startswith("utilita_") and chiave == "n.d.":
            dettaglio = f"idoneita' non verificata; {dettaglio}".rstrip("; ")
        if campo == "fonte_latenza" and chiave == "single":
            dettaglio = (
                f"proxy singolo, non latenza di pubblicazione; {dettaglio}"
            ).rstrip("; ")
        riga[campo] = f"{categoria}: {dettaglio}" if dettaglio else categoria


def crea_riga(record: tuple[str, ...]) -> dict[str, str]:
    (
        identificativo,
        prodotto,
        ente,
        tipologia,
        copertura,
        frequenza,
        url,
        stato,
        variabili,
        periodo,
        accesso,
        evidenza,
        limiti,
    ) = record
    assert stato in STATI, (identificativo, stato)
    tipo = _tipo_finale(tipologia)
    assert tipo in TIPI, (identificativo, tipo)
    prove_locali = (
        "n.d.: nessun percorso di prova prodotto-specifica collegato a questa fonte"
    )
    if identificativo == "era5":
        prove_locali = (
            "prove/cds-era5-single-levels/risposta.json; "
            "prove/cds-era5-sample-metrics.json"
        )
    elif identificativo == "geosphere-stations":
        prove_locali = "; ".join(
            (
                "prove/geosphere-stations-all/risposta.json",
                "prove/geosphere-hourly-metadata/risposta.json",
                "prove/geosphere-api-openapi/risposta.json",
                "prove/geosphere-api-endpoints/risposta.json",
                "prove/geosphere-api-license/risposta.json",
                "prove/geosphere-stations-sample-metrics.json",
            )
        )
    elif identificativo in {"ims-4km", "ims-1km"}:
        prove_locali = "; ".join(
            (
                f"prove/{identificativo}/risposta.json",
                f"prove/{identificativo}-first/risposta.json",
                f"prove/{identificativo}-latest/risposta.json",
                f"prove/{identificativo}/sample-metrics.json",
                "prove/ims-nsidc-landing/risposta.json",
                "prove/ims-nsidc-metadata/risposta.json",
            )
        )
    elif identificativo == "inca":
        prove_locali = "; ".join(
            (
                "prove/geosphere-inca-rr/risposta.json",
                "prove/geosphere-inca-sample-metrics.json",
                "prove/geosphere-api-resources/risposta.json",
                "prove/geosphere-api-endpoints/risposta.json",
                "prove/geosphere-api-openapi/risposta.json",
            )
        )
    elif identificativo == "geosphere-tawes":
        prove_locali = "; ".join(
            (
                "prove/geosphere-stations-current/risposta.json",
                "prove/geosphere-tawes-current-metadata/risposta.json",
                "prove/geosphere-tawes-sample-metrics.json",
                "prove/geosphere-api-license/risposta.json",
            )
        )
    elif identificativo == "arpav-stations":
        prove_locali = "; ".join(
            (
                "prove/arpav-hourly-precip-stations/risposta.json",
                "prove/arpav-hourly-form/risposta.json",
                "prove/arpav-hourly-legacy-script/risposta.json",
                "prove/arpav-hourly-sample-metrics.json",
            )
        )
    elif identificativo == "bolzano-stations":
        prove_locali = "; ".join(
            (
                "prove/bolzano-ckan-license-evidence.json",
                "prove/bolzano-home-script/risposta.json",
                "prove/bolzano-stations-valley/risposta.json",
                "prove/bolzano-stations-mountain/risposta.json",
                "prove/bolzano-stations-watercourse/risposta.json",
                "prove/bolzano-station-sensor-types/risposta.json",
                "prove/bolzano-live-sample-metrics.json",
            )
        )
    elif identificativo == "trentino-stations":
        prove_locali = "; ".join(
            (
                "prove/trentino-stations-page/risposta.json",
                "prove/trentino-maps-layer-script/risposta.json",
                "prove/trentino-daily-aggregates/risposta.json",
                "prove/trentino-new-snow/risposta.json",
                "prove/trentino-station-locations/risposta.json",
                "prove/trentino-live-sample-metrics.json",
            )
        )
    elif identificativo == "imerg-early":
        prove_locali = "; ".join(
            (
                "prove/imerg-early-granules/risposta.json",
                "prove/imerg-early-access-metrics.json",
            )
        )
    elif identificativo == "imerg-late":
        prove_locali = "prove/imerg-late-granules/risposta.json"
    elif identificativo == "hsaf-h90":
        prove_locali = "; ".join(
            (
                "prove/hsaf-h90/risposta.json",
                "prove/hsaf-h90-detail/risposta.json",
                "prove/hsaf-h90-access/risposta.json",
                "prove/hsaf-products-map/risposta.json",
                "prove/hsaf-products-index/risposta.json",
            )
        )
    elif identificativo == "meteoswiss-combiprecip":
        prove_locali = "; ".join(
            (
                "prove/meteoswiss-combiprecip/risposta.json",
                "prove/meteoswiss-radar-stac/risposta.json",
                "prove/meteoswiss-radar-stac-items/risposta.json",
                "prove/meteoswiss-radar-stac-items/risposta_body.json",
                "prove/meteoswiss-radar-sample-metrics.json",
            )
        )
    elif identificativo.startswith("hsaf-"):
        prova_categoria = (
            "hsaf-precipitation-category"
            if "precip" in identificativo
            else "hsaf-snow-category"
            if "snow" in identificativo
            else identificativo
        )
        prove_locali = "; ".join(
            (
                f"prove/{prova_categoria}/risposta.json",
                "prove/hsaf-products-map/risposta.json",
                "prove/hsaf-products-index/risposta.json",
            )
        )
    else:
        percorso_prova = ROOT / "prove" / identificativo / "risposta.json"
        if percorso_prova.is_file():
            prove_locali = percorso_prova.relative_to(ROOT).as_posix()
    copertura = (
        "tutto (copertura globale dichiarata; intersezione dei singoli asset non verificata)"
        if copertura == "Globale"
        else f"parziale: {copertura}; intersezione completa con il dominio H non calcolata"
    )
    copre_pdi = (
        "si (copertura documentata; nessun valore al punto campionato)"
        if any(termine in copertura.casefold() for termine in ("globale", "europa", "alpi"))
        else "n.d.: footprint/coordinate dell'asset non verificati sul punto"
    )
    motivo_periodo = f"n.d.: non verificati primo/ultimo asset; documentazione: {periodo}"
    riga = {
        "id": identificativo,
        "nome": prodotto,
        "ente": ente,
        "tipo": tipo,
        "variabili": f"n.d.: {variabili}; variabili del file non decodificate",
        "unita": "n.d.: unita' del file/campione non decodificate",
        "risoluzione_spaziale": "n.d.: non ricavata da un file prodotto decodificato",
        "griglia_proiezione": "n.d.: griglia/proiezione non estratte da un campione",
        "copre_dominio_H": copertura,
        "copre_pdi": copre_pdi,
        "risoluzione_temporale": frequenza,
        "inizio_archivio_verificato": motivo_periodo,
        "fine_archivio_verificata": motivo_periodo,
        "latenza_min_mediana_max": "n.d.: nessuna coppia valid-time/pubblicazione misurata su 3 "
            "istanti",
        "fonte_latenza": "n.d.: nessun timestamp di pubblicazione raccolto; consultare note e "
            "prove",
        "tempo_reale_entro_24h": "n.d.: disponibilita' misurata su 3 valid-time non verificata",
        "stesso_prodotto_archivio_e_tempo_reale": "n.d.: stream/versioni archive e NRT non "
            "confrontati",
        "byte_per_file": "n.d.: nessun file scientifico misurato",
        "file_per_giorno": "n.d.: listing completo non acquisito",
        "gb_per_anno_grezzo": "n.d.: file/day e dimensioni del periodo non misurati",
        "gb_totale_grezzo_periodo_utile": "n.d.: estremi e listing archivio non verificati",
        "gb_su_griglia_H": "n.d.: regridding non eseguito; formula: istanti x 104661 x "
            "byte/variabile",
        "formato": "n.d.: formato del prodotto/file non verificato",
        "metodo_accesso": accesso,
        "account_necessario": "n.d.: requisito del prodotto specifico non verificato",
        "licenza": "n.d.: termini del prodotto/versione non verificati",
        "attribuzione": "n.d.: obblighi di attribuzione non verificati",
        "conforme_vincoli": (
            "no come ingresso H: previsione di altro modello; utilizzabile solo come benchmark"
            if tipo == "benchmark"
            else "n.d.: coerenza archive/NRT, natura osservativa e licenza non verificate"
        ),
        "utilita_obiettivo_1": "bassa: idoneita' e prestazioni per SWE fresca non validate",
        "utilita_obiettivo_2": "bassa: campione/valore al punto e rappresentativita' non "
            "verificati",
        "utilita_obiettivo_3": "bassa: pubblicazione entro 24 h e parita' archive/NRT non "
            "dimostrate",
        "stato": stato,
        "url_documentazione": CANDIDATI_PER_ID.get(identificativo, {}).get(
            "url_documentazione", url
        ),
        "url_accesso": CANDIDATI_PER_ID.get(identificativo, {}).get(
            "url_accesso", url
        ),
        "data_accesso": _data_accesso(prove_locali),
        "prove": prove_locali,
        "note": f"{evidenza}; {limiti}",
    }
    if identificativo == "era5":
        riga.update(
            {
                "variabili": "total_precipitation (tp), snowfall (sf); il payload non e' stato "
                    "decodificato",
                "unita": "n.d.: unita' non lette dal GRIB campione",
                "risoluzione_spaziale": "0.25 gradi da documentazione CDS; campione 1 grado non "
                    "decodificato",
                "griglia_proiezione": "latitudine/longitudine regolare da documentazione; "
                    "coordinate campione non lette",
                "copre_dominio_H": "tutto (dataset globale documentato; nessun asset H completo "
                    "richiesto)",
                "copre_pdi": "si (box campione 46-47 N, 12-13 E contiene il punto; valore cella "
                    "non letto)",
                "inizio_archivio_verificato": "n.d.: campioni 2024/2025/2026; estremi file "
                    "archivio non enumerati",
                "fine_archivio_verificata": "n.d.: campioni 2024/2025/2026; estremo finale "
                    "archivio non enumerato",
                "latenza_min_mediana_max": "n.d.: 36.229/37.047/37.406 s sono turnaround "
                    "retrieval, non publication latency",
                "fonte_latenza": "n.d.: nessun timestamp di pubblicazione confrontato con "
                    "valid-time",
                "tempo_reale_entro_24h": "no per ERA5 finale (rianalisi ritardata); ERA5T da "
                    "verificare separatamente",
                "stesso_prodotto_archivio_e_tempo_reale": "no: ERA5 finale e ERA5T preliminare "
                    "sono stream distinti; revisione da confrontare",
                "byte_per_file": "1264 byte misurati su ciascuno dei 3 GRIB; box 1 grado, tp/sf, 4 "
                    "orari",
                "file_per_giorno": "n.d.: campione aggrega 2 variabili e 4 orari; listing "
                    "giornaliero completo non misurato",
                "gb_per_anno_grezzo": "n.d.: dimensioni archivio compresso non misurate",
                "gb_totale_grezzo_periodo_utile": "n.d.: dimensioni archivio compresso non "
                    "misurate; estremi reali non verificati",
                "gb_su_griglia_H": "STIMATO float32: 225.791 GB = 261x401x4x15x4x8989 byte; non e' "
                    "GRIB sorgente",
                "formato": "GRIB",
                "metodo_accesso": "CDS API; richiesta eseguita con credenziali CDS preesistenti",
                "account_necessario": "si: account CDS; credenziali gia' presenti, nessun valore "
                    "registrato",
                "licenza": "n.d.: termini CDS del prodotto/versione non acquisiti come prova "
                    "locale",
                "attribuzione": "n.d.: clausola di attribuzione non verificata",
                "conforme_vincoli": "parziale: retrieval autorizzato e campioni cancellati; "
                    "mancano decodifica e verifica archive/NRT",
                "utilita_obiettivo_1": "media: tp/sf possono descrivere input storico; non sono "
                    "osservazioni indipendenti di SWE fresca",
                "utilita_obiettivo_2": "media: copertura globale; nessun valore puntuale o skill "
                    "locale verificato",
                "utilita_obiettivo_3": "bassa: ERA5 finale ritardata; stream ERA5T e coerenza NRT "
                    "non misurati",
                "note": f"{evidenza}; campione scaricato ma non aperto/decodificato; retrieval "
                    f"storico non e' publication latency; {limiti}",
            }
        )
    elif identificativo in {"ims-4km", "ims-1km"}:
        metrics_path = ROOT / "prove" / identificativo / "sample-metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        resolution = metrics["resolution"]
        dimensions = "6144x6144" if resolution == "4km" else "24576x24576"
        recent_sizes = metrics["recent_file_sizes_bytes"]
        low, middle, high = min(recent_sizes), sorted(recent_sizes)[1], max(recent_sizes)
        latency = metrics["latency_min_median_max_hours"]
        download_seconds = metrics["sample_download_elapsed_seconds"]
        download_rates = metrics["sample_download_mib_per_second"]
        median_download_seconds = median(download_seconds)
        median_download_rate = median(download_rates)
        data_days = [
            item.get("ascii_metadata", {}).get("data_day_utc", "")[:10]
            for item in metrics["recent_samples"]
            if item.get("ascii_metadata", {}).get("data_day_utc")
        ]
        first_data_day = metrics["recent_samples"][0]["ascii_metadata"]["data_day_utc"][:10]
        last_data_day = data_days[-1]
        riga.update(
            {
                "variabili": "classi categorical 0-4: fuori emisfero nord, acque libere, terra "
                    "senza neve, ghiaccio, terra innevata",
                "unita": "flag categorico adimensionale, BYTE/I1; 0-4 dichiarati nel file",
                "risoluzione_spaziale": f"{resolution}; dimensioni campione {dimensions}",
                "griglia_proiezione": f"Polar Stereographic emisfero nord; origine (1,1) lower "
                    f"left; {dimensions}; parametri proiezione non inclusi nel campione",
                "copre_dominio_H": "parziale: emisfero nord dichiarato; il dominio H è a nord ma "
                    "l'intersezione con la griglia non è stata calcolata",
                "copre_pdi": "si: emisfero nord dichiarato; cella e valore di PDI non verificati",
                "inizio_archivio_verificato": f"{first_data_day} data day da header del primo "
                    f"asset; filename {metrics['first_valid_date_from_filename']}",
                "fine_archivio_verificata": f"{last_data_day} data day da header dell'ultimo file "
                    f"campionato; filename {metrics['last_valid_date_from_filename']}",
                "latenza_min_mediana_max": f"{latency[0]}/{latency[1]}/{latency[2]} h; misurata su "
                    f"3 giorni recenti, Last-Modified meno data interna",
                "fonte_latenza": "misurata: HEAD NOAA Last-Modified meno il giorno Julian letto "
                    "nell'header; proxy d'archivio, non timestamp operativo garantito",
                "tempo_reale_entro_24h": "no: proxy misurato 37.171 h; NSIDC non garantisce "
                    "consegna tempestiva dall'archivio",
                "stesso_prodotto_archivio_e_tempo_reale": "n.d.: archivio NSIDC misurato; server "
                    "operativo USNIC non interrogato",
                "byte_per_file": f"{low}/{middle}/{high} byte min/mediana/max su 3 file "
                    f"consecutivi recenti",
                "file_per_giorno": "1/giorno: tre filename consecutivi e tre data day consecutivi "
                    "campionati",
                "gb_per_anno_grezzo": f"STIMATO {metrics['estimated_raw_gb_per_year_decimal']} "
                    f"GB/anno decimali dai 3 file recenti; non misurato sull'intero anno",
                "gb_totale_grezzo_periodo_utile": f"STIMATO "
                    f"{metrics['estimated_raw_archive_gb_decimal']} GB compressi sull'intervallo; "
                    f"media dei 3 file recenti x giorni da filename",
                "gb_su_griglia_H": f"STIMATO uint8 categorico "
                    f"{metrics['estimated_h_grid_uint8_archive_gb_decimal']} GB: giorni x 104661 "
                    f"celle H x 1 byte; non è il tensore H float32 né un regridding eseguito",
                "formato": f"gzip-compressed ASCII I1; IMS BYTE 0-4; griglia {dimensions}; "
                    f"checksum dei campioni in sample-metrics.json",
                "metodo_accesso": "Public NOAA/NSIDC HTTPS directory; official DIF metadata says "
                    "access is unrestricted; anonymous listing, HEAD and sample GETs succeeded",
                "account_necessario": "no according to official DIF access constraints; anonymous "
                    "listing and sample GETs succeeded",
                "licenza": "Official DIF metadata says the data are freely available to use "
                    "without restrictions, provided they are cited; no CC/SPDX license identifier "
                    "is stated",
                "attribuzione": "Cite U.S. National Ice Center (2008), IMS Daily Northern "
                    "Hemisphere Snow and Ice Analysis, G02156 Version 1, DOI 10.7265/N52R3PMC; use "
                    "the full recommended citation",
                "conforme_vincoli": "parziale: 8 campioni sotto 50 MiB ciascuno scaricati e "
                    "cancellati; valore PDI non estratto; NRT entro 24 h non dimostrato",
                "utilita_obiettivo_1": "bassa: classe daily di snow/ice extent, non SWE o snowfall "
                    "fresca e non cadenza 6h",
                "utilita_obiettivo_2": "media come covariata neve storica; pixel al punto e "
                    "confronto con osservazioni non verificati",
                "utilita_obiettivo_3": "bassa: latency proxy su 3 date 37.171 h e avviso NSIDC di "
                    "non garanzia operativa",
                "note": f"Official NSIDC DIF metadata records unrestricted public access and use "
                    f"subject to citation; it does not state a CC/SPDX license. The same record "
                    f"says near-real-time products are typically processed within 24 hours but "
                    f"explicitly warns that NSIDC/USNIC do not guarantee timely archive delivery. "
                    f"NOAA/NSIDC samples: "
                    f"{sum(item.get('sample_bytes', 0) for item in metrics['recent_samples'])} "
                    f"temporary bytes, checksums/headers recorded, files deleted. Median GET "
                    f"{median_download_seconds:.3f} s at {median_download_rate:.3f} MiB/s; "
                    f"theoretical transfer time "
                    f"{metrics['estimated_raw_archive_gb_decimal'] * 1e9 / 1024**2 / median_download_rate / 3600:.2f} h for the estimated archive, not generalizable and excluding overhead. The file data day precedes its filename date by one day. Annual/archive sizes are extrapolated from three recent files; the first grid row is all 0 (outside NH), not representative of PDI. {evidenza}; {limiti}",  # noqa: E501
            }
        )
    elif identificativo == "inca":
        metrics_path = ROOT / "prove" / "geosphere-inca-sample-metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        riga.update(
            {
                "variabili": "RR 1-hour precipitation sum; GL, P0, RH2M, T2M, TD2M, UU, VV da "
                    "metadata del resource",
                "unita": "RR kg m-2; unità degli altri parametri da metadata API",
                "risoluzione_spaziale": "griglia 1.000 m x 1.000 m dichiarata; campione API una "
                    "cella",
                "griglia_proiezione": "EPSG:31287; GeoJSON restituito con coordinate WGS84; bounds "
                    "[220000,20000,620000,720000]",
                "copre_dominio_H": "parziale: metadata bbox 45.7722-49.4782 N, 8.0981-17.7423 E; "
                    "intersezione con tutto H non calcolata",
                "copre_pdi": "campione API: cella 46.497421 N, 12.5 E a 0.331 km; valori "
                    "osservati non conservati",
                "inizio_archivio_verificato": "2011-03-15 00 UTC da metadata resource, non first "
                    "asset enumerato",
                "fine_archivio_verificata": "2026-10-10 17 UTC da metadata resource; campione ha "
                    "timestamp 16 e 17 UTC",
                "latenza_min_mediana_max": "n.d.: un solo intervallo campionato e nessun "
                    "Last-Modified; 0.397 s è turnaround HTTP, non publication latency",
                "fonte_latenza": "n.d.: metadata end_time e Date HTTP non identificano l'ora di "
                    "pubblicazione",
                "tempo_reale_entro_24h": "no: resource di mode historical; un dato valido alle 17 "
                    "UTC era interrogabile alle 18:28, ma non prova un feed operativo",
                "stesso_prodotto_archivio_e_tempo_reale": "no: resource verificato è historical; "
                    "nessun resource INCA current/NRT identificato",
                "byte_per_file": "409 byte per risposta GeoJSON minima: RR, una cella, due "
                    "timestamp; non rappresenta un file d'archivio",
                "file_per_giorno": "n.d.: API risponde a intervalli orari e non fornisce file/day",
                "gb_per_anno_grezzo": "n.d.: payload minimo di una cella non estrapolabile al "
                    "dominio grigliato",
                "gb_totale_grezzo_periodo_utile": "n.d.: nessun export del dominio o listing di "
                    "file richiesto",
                "gb_su_griglia_H": "n.d.: regridding e dtype del prodotto non misurati; formula "
                    "richiesta H non applicata a un campione puntuale",
                "formato": "GeoJSON; response_format dichiarato GeoJSON/NetCDF",
                "metodo_accesso": "GET pubblico /grid/historical/inca-v1-1h-1km; parameters=RR, "
                    "start/end, bbox, output_format=geojson",
                "account_necessario": "no per la metadata API e la richiesta campione HTTP 200",
                "licenza": "CC BY 4.0 dichiarata nella guida risorse GeoSphere",
                "attribuzione": "sì: attribuzione CC BY 4.0; formato completo di citazione non "
                    "verificato",
                "conforme_vincoli": "parziale: campione 409 byte salvato solo in TEMP e "
                    "cancellato; è analisi storica, non verità osservativa né NRT verificato",
                "utilita_obiettivo_1": "bassa: RR è somma oraria da analisi, non osservazione "
                    "indipendente di precipitazione",
                "utilita_obiettivo_2": "media come covariata/benchmark alpino; due timestamp "
                    "campionati a 0.331 km, valori osservati non conservati; non SWE o snowfall",
                "utilita_obiettivo_3": "bassa: resource storico, senza latency di pubblicazione "
                    "misurata o confronto archive/current",
                "url_documentazione":
                    "https://dataset.api.hub.geosphere.at/v1/docs/user-guide/resource.html",
                "url_accesso":
                    "https://dataset.api.hub.geosphere.at/v1/grid/historical/inca-v1-1h-1km",
                "note": f"Official metadata: 1H frequency, 8 parameters, bbox includes the point, "
                    f"1 km, EPSG:31287, declared interval 2011-03-15/2026-10-10 17 UTC. RR sample: "
                    f"HTTP 200, {metrics['response_bytes']} bytes, timestamps "
                    f"{metrics['response_timestamps']}, "
                    f"{metrics['parameter']['non_missing_value_count']}"
                    f"/{metrics['parameter']['value_count']} non-missing records, unit "
                    f"{metrics['parameter']['unit']}, cell "
                    f"{metrics['sample_coordinate_wgs84']['distance_from_pdi_km']} km away, "
                    f"SHA-256 {metrics['sha256']}; temporary sample deleted and observation values "
                    f"not retained. {evidenza}; {limiti}",
            }
        )
    elif identificativo in {"hsaf-h63", "hsaf-h65", "hsaf-h68", "hsaf-h90"}:
        candidato = CANDIDATI_PER_ID[identificativo]
        product_id = identificativo.removeprefix("hsaf-").upper()
        disponibilita = {
            "hsaf-h63": "30 minuti",
            "hsaf-h65": "4 ore",
            "hsaf-h68": "4 ore",
            "hsaf-h90": "30 minuti",
        }[identificativo]
        riga.update(
            {
                "variabili": f"{candidato['variabili']} (descrizione catalogo; campione non "
                    f"decodificato)",
                "unita": "n.d.: unità e codifica non estratte dal PUM o da un asset",
                "risoluzione_spaziale": (
                    "25 km (catalogo H SAF)" if identificativo == "hsaf-h65" else "n.d.: non "
                        "ricavata da asset"
                ),
                "griglia_proiezione": "n.d.: griglia/proiezione dell'asset non verificata",
                "copre_dominio_H": f"parziale: {candidato['copertura']}; footprint dell'asset non "
                    f"verificato sul dominio H",
                "copre_pdi": "n.d.: footprint del prodotto e cella al punto non verificati",
                "inizio_archivio_verificato": f"n.d.: nessun asset/estremo archivio; "
                    f"{candidato['periodo']}",
                "fine_archivio_verificata": f"n.d.: nessun asset/estremo archivio; "
                    f"{candidato['periodo']}",
                "latenza_min_mediana_max": f"n.d.: catalogo dichiara disponibilità in "
                    f"{disponibilita}; nessuna latency misurata su 3 valid-time",
                "fonte_latenza": f"documentazione: catalogo H SAF dichiara disponibilità in "
                    f"{disponibilita}; non misurata su timestamp di prodotto",
                "tempo_reale_entro_24h": f"si (documentato: disponibilità dichiarata in "
                    f"{disponibilita}; asset operativo non campionato)",
                "stesso_prodotto_archivio_e_tempo_reale": "n.d.: versioni near-real-time e "
                    "archivio non confrontate",
                "byte_per_file": "n.d.: nessun file prodotto scaricato",
                "file_per_giorno": "n.d.: cadenza e listing asset non verificati",
                "gb_per_anno_grezzo": "n.d.: nessun file o listing giornaliero misurato",
                "gb_totale_grezzo_periodo_utile": "n.d.: periodo e dimensioni dell'archivio non "
                    "verificati",
                "gb_su_griglia_H": "n.d.: griglia H/regridding non verificati; il prodotto non è "
                    "stato scaricato",
                "formato": "n.d.: formato dell'asset non verificato; PUM/PVR collegati ma PDF non "
                    "estratti",
                "metodo_accesso": (
                    "Centro di download H SAF; il Quick download anonimo restituisce HTTP 200 con "
                    "una pagina che reindirizza a need_login.php"
                    if identificativo == "hsaf-h90"
                    else "Centro di download H SAF; la scheda mostra Quick download, ma la "
                        "richiesta non è stata eseguita"
                ),
                "account_necessario": (
                    "si: autenticazione H SAF richiesta prima del download; costo e tempi di "
                    "approvazione non dichiarati nelle prove"
                    if identificativo == "hsaf-h90"
                    else "n.d.: requisito di autenticazione del download non verificato"
                ),
                "stato": (
                    "BLOCCATO_DA_ACCESSO"
                    if identificativo == "hsaf-h90"
                    else riga["stato"]
                ),
                "licenza": (
                    "CC BY 4.0, dichiarata nella pagina ufficiale H SAF sulle precipitazioni"
                    if identificativo == "hsaf-h90"
                    else "n.d.: termini di riuso del prodotto/versione non verificati"
                ),
                "attribuzione": (
                    "Richiesta; H SAF rimanda alle indicazioni EUMETSAT; citazione o DOI specifici "
                    "del prodotto da confermare"
                    if identificativo == "hsaf-h90"
                    else "n.d.: clausola di attribuzione del prodotto non verificata"
                ),
                "conforme_vincoli": (
                    "parziale: CC BY 4.0 documentata; autenticazione richiesta; stima satellitare, "
                    "non misura pluviometrica al suolo; parita' archivio/NRT e latenza misurata "
                    "non verificate"
                    if identificativo == "hsaf-h90"
                    else "parziale: scheda/catalogo ufficiali verificati; nessun asset, cella, "
                        "latency misurata o licenza acquisiti"
                ),
                "utilita_obiettivo_1": (
                    "media: precipitazione accumulata da blending MW/IR, ma finestra e unità non "
                    "verificate"
                    if identificativo == "hsaf-h90"
                    else "bassa: rate istantaneo satellite non è precipitazione osservata al suolo "
                        "indipendente"
                ),
                "utilita_obiettivo_2": (
                    "bassa: SWE hemisferica a 25 km, dettaglio insufficiente per punto alpino "
                    "senza validazione"
                    if identificativo == "hsaf-h65"
                    else "media come prodotto satellitare di confronto; campione e pixel al punto "
                        "assenti"
                ),
                "utilita_obiettivo_3": f"media: disponibilità {disponibilita} dichiarata nel "
                    f"catalogo, ma non misurata né verificata sullo stream archivio",
                "note": (
                    f"H SAF {product_id}; {candidato['evidenza']}; {candidato['limiti']}; "
                    + (
                        "PDF del prodotto collegato ma non estratto; unita', formato, periodo e "
                        "contenuto dell'asset binario restano non verificati"
                        if identificativo == "hsaf-h90"
                        else "scheda PDF linkata ma non estratta: unità, formato, periodo, licenza "
                            "e accesso binario restano n.d."
                    )
                ),
            }
        )
    elif identificativo == "geosphere-stations":
        riga.update(
            {
                "variabili": "RSX precipitazione; SCH altezza neve; TTX temperatura aria a 2 m; "
                    "altri 57 parametri/flag dichiarati",
                "unita": "RSX mm; SCH cm; TTX gradi C, da metadata ufficiali",
                "risoluzione_spaziale": "stazioni puntuali; Sillian 27.61 km dal punto, quota "
                    "1081.4 m",
                "griglia_proiezione": "coordinate stazione WGS84 da metadata; nessuna griglia",
                "copre_pdi": "si: metadata Sillian a 27.61 km; nessun valore della serie letto",
                "fine_archivio_verificata": "n.d.: metadata prodotto dichiara 2024-09-01 23 UTC; "
                    "ultimo asset non verificato",
                "tempo_reale_entro_24h": "no: ultimo periodo metadata 2024-09-01; feed operativo "
                    "non provato",
                "stesso_prodotto_archivio_e_tempo_reale": "n.d.: feed current e serie storica non "
                    "confrontati",
                "byte_per_file": "152839 byte metadata stazione; non e' un file di osservazione",
                "file_per_giorno": "n.d.: nessuna serie osservativa richiesta",
                "gb_per_anno_grezzo": "n.d.: nessuna serie scaricata o dimensione giornaliera "
                    "misurata",
                "gb_totale_grezzo_periodo_utile": "n.d.: dimensione della serie disponibile non "
                    "misurata",
                "gb_su_griglia_H": "n.d.: stazione puntuale non regridded; formula raster non "
                    "applicabile senza metodo di mapping",
                "formato": "GeoJSON, CSV (response_formats dei metadata)",
                "metodo_accesso": "GeoSphere API pubblica, endpoint metadata/filter",
                "account_necessario": "No per dati pubblici senza autenticazione, secondo "
                    "documentazione API",
                "licenza": "CC BY 4.0 per dati pubblici senza autenticazione, secondo pagina "
                    "licenza API",
                "attribuzione": "si: attribuzione CC BY 4.0 richiesta; formato esatto non "
                    "verificato",
                "conforme_vincoli": "parziale: solo metadata pubblici letti; serie non richiesta; "
                    "dato storico non prova NRT",
                "utilita_obiettivo_1": "bassa: SCH e' altezza neve, non SWE fresca; serie non "
                    "letta",
                "utilita_obiettivo_2": "media: metadata Sillian a 27.61 km; rappresentativita' e "
                    "valori non verificati",
                "utilita_obiettivo_3": "bassa: feed operativo entro 24h non provato",
                "note": f"{evidenza}; metadata: 517 record, ma conteggio e coordinate non "
                    f"dimostrano disponibilita' della serie; {limiti}",
            }
        )
    elif identificativo == "geosphere-tawes":
        metrics_path = ROOT / "prove" / "geosphere-tawes-sample-metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        sample = metrics["sample_metadata"]
        feature = sample["first_feature_summary"]
        coordinates = feature["coordinates"]
        parameters = feature["parameters"]
        station_id = feature["station"]
        timestamp = sample["timestamps"][0]
        observed_at = datetime.fromisoformat(timestamp)
        served_at = parsedate_to_datetime(metrics["response_headers"]["Date"])
        observed_delay_minutes = round((served_at - observed_at).total_seconds() / 60, 2)
        riga.update(
            {
                "variabili": "RR precipitazione 10 minuti; TL temperatura aria; SCHNEE altezza "
                    "neve da metadata TAWES",
                "unita": "RR mm; TL °C; SCHNEE cm, da metadata ufficiali",
                "risoluzione_spaziale": "stazioni puntuali; SILLIAN 1081 m",
                "griglia_proiezione": "coordinate stazione WGS84 da metadata TAWES",
                "copre_dominio_H": "parziale: stazioni GeoSphere in Austria; footprint complessivo "
                    "e intersezione H non calcolati",
                "copre_pdi": "no: stazione TAWES piu' vicina SILLIAN a 27.61 km; nessuna stazione "
                    "nel punto",
                "risoluzione_temporale": "10 minuti da metadata del prodotto corrente",
                "inizio_archivio_verificato": "n.d.: feed corrente; la serie storica klima-v1/v2 "
                    "e' un prodotto distinto",
                "fine_archivio_verificata": f"{timestamp} valid-time dell'unico record corrente "
                    f"campionato",
                "latenza_min_mediana_max": f"n.d.: un solo proxy Date HTTP - valid-time = "
                    f"{observed_delay_minutes} min; servono 3 valid-time distinti",
                "fonte_latenza": "misurata: header HTTP Date meno timestamp di validita'; un solo "
                    "campione, non timestamp di pubblicazione certificato",
                "tempo_reale_entro_24h": f"si: record valido {timestamp} restituito il "
                    f"{metrics['response_headers']['Date']}; un solo campione",
                "stesso_prodotto_archivio_e_tempo_reale": "no: TAWES current e klima-v1/v2 "
                    "historical sono resource distinti, equivalenza algoritmica non verificata",
                "byte_per_file": f"{metrics['response_bytes']} byte per risposta GeoJSON di una "
                    f"stazione, 3 parametri e un timestamp; non e' un file archivio",
                "file_per_giorno": "n.d.: API current e' una risposta per query, nessun pacchetto "
                    "giornaliero censito",
                "gb_per_anno_grezzo": "n.d.: volume di archivio non applicabile al feed current e "
                    "nessun listing giornaliero",
                "gb_totale_grezzo_periodo_utile": "n.d.: perimetro e volume storico non misurati; "
                    "serie historical distinta",
                "gb_su_griglia_H": "n.d.: stazione puntuale, nessun metodo di "
                    "rasterizzazione/aggregazione definito",
                "formato": "GeoJSON; coordinate WGS84 e valori per parametro",
                "metodo_accesso": "GET pubblico GeoSphere Dataset API "
                    "/station/current/tawes-v1-10min con station_ids, parameters e "
                    "output_format=geojson",
                "account_necessario": "no per metadata e risposta current campionati; guida "
                    "GeoSphere indica API pubblica",
                "licenza": "CC BY 4.0 per dati pubblici senza autenticazione, secondo prova della "
                    "guida API",
                "attribuzione": "si: attribuzione CC BY 4.0 richiesta",
                "conforme_vincoli": "parziale: osservazioni stazione; campione corrente misurato, "
                    "ma parita' storico/NRT e tre latenze non verificate",
                "utilita_obiettivo_1": "media: altezza neve osservata; non misura SWE fresca senza "
                    "altra misura o densita' validata",
                "utilita_obiettivo_2": "media: precipitazione, temperatura, vento e neve osservati "
                    "a Sillian, 27.61 km da PDI",
                "utilita_obiettivo_3": "media: una risposta corrente era disponibile entro 24h, ma "
                    "va confermata su tre valid-time",
                "note": f"Temporary sample deleted after parsing; SHA-256 {metrics['sha256']}; one "
                    f"WGS84 feature [{coordinates[0]}, {coordinates[1]}], station {station_id}, "
                    f"valid time {timestamp}; parameter completeness counts: RR "
                    f"{parameters['RR']['non_missing_value_count']}"
                    f"/{parameters['RR']['value_count']}, TL "
                    f"{parameters['TL']['non_missing_value_count']}"
                    f"/{parameters['TL']['value_count']}, SCHNEE "
                    f"{parameters['SCHNEE']['non_missing_value_count']}"
                    f"/{parameters['SCHNEE']['value_count']}; observation values not retained. "
                    f"Response {metrics['response_bytes']} bytes; request "
                    f"{metrics['request_elapsed_seconds']} s is not publication latency. "
                    f"Date-valid-time proxy {observed_delay_minutes} min for one timestamp. "
                    f"{evidenza}; {limiti}",
            }
        )
    elif identificativo == "arpav-stations":
        metrics_path = ROOT / "prove" / "arpav-hourly-sample-metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        response_date = metrics["response_headers"].get("Date", "n.d.")
        riga.update(
            {
                "variabili": "PREC hourly precipitation in mm, from the 2026 station catalog; HTML "
                    "table values not decoded",
                "unita": "mm, declared by the station catalog for PREC",
                "risoluzione_spaziale": "point stations; 194 PREC stations, nearest Domegge di "
                    "Cadore at 6.48 km (elevation 822 m)",
                "griglia_proiezione": "station coordinates in EPSG:4258 from the catalog; no "
                    "gridded product",
                "copre_dominio_H": "partial: ARPAV Veneto station network; only local portion and "
                    "H intersection are relevant",
                "copre_pdi": "yes, nearest PREC station Domegge di Cadore is 6.48 km away; no "
                    "point value decoded",
                "risoluzione_temporale": "hourly for the historical PREC request form",
                "inizio_archivio_verificato": "n.d.: 2026 station catalog and one annual HTML "
                    "view; first observation not enumerated",
                "fine_archivio_verificata": f"{metrics['last_timestamp_token']}; latest date token "
                    f"in the HTML view, not an archive endpoint",
                "latenza_min_mediana_max": "n.d.: one HTML snapshot only; no publication timestamp "
                    "or 3-valid-time series",
                "fonte_latenza": f"n.d.: HTTP Date {response_date}; latest date token "
                    f"{metrics['last_timestamp_token']} is a staleness proxy, not publication time",
                "tempo_reale_entro_24h": f"not demonstrated: latest HTML date token is "
                    f"{metrics['last_timestamp_token']}, but table values were not decoded and no "
                    f"operational <=24 h feed was verified",
                "stesso_prodotto_archivio_e_tempo_reale": "n.d.: public annual map and "
                    "email-request historical export were not compared",
                "byte_per_file": f"n.d.: no observation file measured; HTML view is "
                    f"{metrics['decoded_body_bytes']} decoded bytes with Content-Length "
                    f"{metrics['content_length_header_bytes']} (compressed response)",
                "file_per_giorno": "n.d.: no raw observation files enumerated",
                "gb_per_anno_grezzo": "n.d.: HTML view size is not source data size",
                "gb_totale_grezzo_periodo_utile": "n.d.: no downloadable archive measured",
                "gb_su_griglia_H": "n.d.: point observations; spatial aggregation to H not defined",
                "formato": "HTML hourly-data view; historical form states CSV delivery by email; "
                    "no export request submitted",
                "metodo_accesso": "catalogo e vista HTML pubblici; export CSV storico su richiesta "
                    "email, fino a 5 anni; richiesta non inviata",
                "account_necessario": "si: richiesta formale via email per il CSV storico; costi e "
                    "tempi non dichiarati nella pagina consultata",
                "licenza": "CC BY 4.0 declared in the 2026 station catalog; product-specific terms "
                    "not independently checked",
                "attribuzione": "attribute ARPAV under CC BY 4.0",
                "stato": "BLOCCATO_DA_ACCESSO",
                "conforme_vincoli": "partial: local PREC stations and public view identified; no "
                    "decoded values, <=24 h feed, raw file size, or archive/NRT parity verified",
                "utilita_obiettivo_1": "medium candidate for local observed precipitation; raw "
                    "values and quality control not decoded",
                "utilita_obiettivo_2": "medium: 20 catalog stations within 30 km; nearest is 6.48 "
                    "km away",
                "utilita_obiettivo_3": "low: sampled view ends 2026-10-02 and no "
                    "publication-latency distribution was measured",
                "url_documentazione":
                    "https://www.arpa.veneto.it/dati-ambientali/dati-storici/meteo-idro-nivo/dispenser-meteo-orari",
                "note": f"Catalog HTTP 200: 194 PREC stations, 20 within 30 km; nearest Domegge di "
                    f"Cadore (ID 59, 822 m, 6.48 km). Catalog declares EPSG:4258 and CC BY 4.0. "
                    f"One public HTML view returned HTTP 200 on {response_date}: "
                    f"{metrics['table_rows']} table rows, {metrics['table_cells']} cells, dates "
                    f"{metrics['first_timestamp_token']}/{metrics['last_timestamp_token']}; table "
                    f"values were not semantically decoded. Decoded HTML "
                    f"{metrics['decoded_body_bytes']} bytes, compressed Content-Length "
                    f"{metrics['content_length_header_bytes']}; these are not source file size. "
                    f"The historical form allows at most five years and states availability "
                    f"through eight days before the request, with CSV emailed; no form was "
                    f"submitted. {evidenza}; {limiti}",
            }
        )
    elif identificativo == "bolzano-stations":
        metrics_path = ROOT / "prove" / "bolzano-live-sample-metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        api_proof_path = ROOT / "prove" / "bolzano-ckan-license-evidence.json"
        api_proof = json.loads(api_proof_path.read_text(encoding="utf-8"))
        api_sample = api_proof["bounded_historical_api_samples"][-1]
        nearest = metrics["nearest_precipitation_stations"][0]
        precipitation = metrics["precipitation_sensor"]
        latest_valid_time = precipitation["latest_valid_time_utc"]
        observation_age = precipitation["age_at_retrieval_seconds"]
        feed_sizes = sorted(
            feed["response_bytes_decoded"]
            for feed in metrics["feed_summaries"].values()
        )
        riga.update(
            {
                "variabili": "N precipitation sensor and additional station sensors listed in the "
                    "official sensor dictionary; readings not retained",
                "unita": f"N precipitation {precipitation['unit']} from the official sensor "
                    f"dictionary; other sensor units are in the linked metadata",
                "risoluzione_spaziale": f"123 point stations across three networks; nearest "
                    f"precipitation station {nearest['name_it']} at {nearest['distance_km']} km, "
                    f"elevation {nearest['elevation_m']} m",
                "griglia_proiezione": "station latitude/longitude coordinates in WGS84; no gridded "
                    "product",
                "copre_dominio_H": "partial: South Tyrol station networks; full-domain H coverage "
                    "is not applicable and not calculated",
                "copre_pdi": f"yes, one precipitation station within 30 km: {nearest['name_it']} "
                    f"at {nearest['distance_km']} km; no point value retained",
                "risoluzione_temporale": "one bounded historical API response contains 283 "
                    "distinct timestamps at uniform 5-minute spacing for 2026-10-10 00:00-23:30 "
                    "CEST; a second query returned 281 records, so counts varied; sustained "
                    "publication cadence not established",
                "inizio_archivio_verificato": "n.d.: broader archive start unknown; only a bounded "
                    "one-day API response was sampled",
                "fine_archivio_verificata": f"{latest_valid_time}; latest precipitation sensor "
                    f"valid-time in one sampled snapshot",
                "latenza_min_mediana_max": f"n.d.: one sample shows {observation_age} s from "
                    f"latest sensor valid-time to HTTP retrieval; publication latency not measured",
                "fonte_latenza": "single HTTP Date minus latest sensorLastValidDate; age of "
                    "available observation, not publication-time measurement",
                "tempo_reale_entro_24h": f"one sample available within 24 h: latest precipitation "
                    f"valid-time age {observation_age} s; repeated availability not verified",
                "stesso_prodotto_archivio_e_tempo_reale": "n.d.: live station JSON was sampled; "
                    "historical archive and product parity were not checked",
                "byte_per_file": f"{feed_sizes[0]}/{feed_sizes[1]}/{feed_sizes[2]} decoded bytes "
                    f"across three live station snapshots; sensor dictionary "
                    f"{metrics['sensor_type_response_bytes_decoded']} bytes; not archive files",
                "file_per_giorno": "n.d.: snapshots are fetched as JSON; no daily archive listing "
                    "acquired",
                "gb_per_anno_grezzo": "n.d.: live snapshot size cannot be extrapolated as archive "
                    "volume",
                "gb_totale_grezzo_periodo_utile": "n.d.: historical archive and retention not "
                    "verified",
                "gb_su_griglia_H": "n.d.: point stations; no spatial aggregation to the H grid "
                    "defined",
                "formato": "JSON station snapshots with coordinates, per-sensor value/timestamp "
                    "records, and a sensor dictionary; raw readings were deleted after aggregation",
                "metodo_accesso": "public HTTPS static frontend feeds and CKAN-listed station "
                    "APIs; bounded unauthenticated GETs returned HTTP 200",
                "account_necessario": "no authentication used for sampled static feeds or the "
                    "bounded CKAN-listed time-series API request; other access conditions not "
                    "checked",
                "licenza": "CC0 declared for the CKAN-listed stations, sensors, and time-series "
                    "API resources only; license of the separate static frontend JSON feed remains "
                    "n.d.",
                "attribuzione": "CKAN declares CC0 for its listed API resources; attribution "
                    "requirements for the separate static frontend feed remain unverified",
                "conforme_vincoli": "partial: live observations and one local station identified; "
                    "static-feed license, repeated latency, archive parity, and full-domain "
                    "coverage remain unverified",
                "utilita_obiettivo_1": "medium: recent precipitation observation near PDI; sensor "
                    "units known, but values were not retained and it is not SWE",
                "utilita_obiettivo_2": "medium: one precipitation station 23 km from PDI; "
                    "elevation mismatch and representativeness remain",
                "utilita_obiettivo_3": "low: one observation was current at retrieval; publication "
                    "latency and repeatability are unknown",
                "url_documentazione":
                    "https://daten.buergernetz.bz.it/dataset/misure-meteo-e-idrografiche",
                "url_accesso":
                    "https://static-meteo.provincia.bz.it/stations-data/website/valley.json",
                "note": (
                    f"Frontend client references three static JSON feeds and a sensor dictionary. "
                    f"Snapshot date {metrics['snapshot_dates_utc']}; 123 stations; "
                    f"N unit {precipitation['unit']}. Nearest station: {nearest['name_it']} "
                    f"({nearest['code']}, {nearest['elevation_m']} m, "
                    f"{nearest['distance_km']} km). Latest frontend N valid-time "
                    f"{latest_valid_time}, {observation_age} s old at retrieval. "
                    f"Static snapshot sizes {feed_sizes} bytes; not archive sizes. "
                    f"Two bounded API requests returned 281 records/14,333 bytes and "
                    f"283 records/14,435 bytes. The latter had "
                    f"{api_sample['distinct_timestamps']} distinct DATE timestamps at "
                    f"{api_sample['minimum_timestamp_gap_minutes']}-minute spacing, "
                    f"from {api_sample['first_timestamp_local']} through "
                    f"{api_sample['last_timestamp_local']}; no values were retained. "
                    f"The varying counts and one sampled interval establish neither "
                    f"publication latency, sustained cadence, nor frontend parity. "
                    f"CKAN declares CC0 for listed station, sensor, and time-series API "
                    f"resources (`A11_CCO10`), but not the static JSON URLs; their "
                    f"license is undetermined. {evidenza}; {limiti}"
                ),
            }
        )
    elif identificativo == "trentino-stations":
        metrics_path = ROOT / "prove" / "trentino-live-sample-metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        feeds = {feed["feed"]: feed for feed in metrics["feeds"]}
        daily = feeds["daily_aggregates"]
        snow = feeds["fresh_snow"]
        locations = feeds["station_locations"]
        coverage = metrics["latest_aggregate_station_coverage"]
        nearest_daily = coverage["nearest_matched_station_locations"][0]
        nearest_snow = snow["nearest_coordinate_records"][0]
        response_sizes = [
            daily["decoded_response_bytes"],
            snow["decoded_response_bytes"],
            locations["decoded_response_bytes"],
        ]
        riga.update(
            {
                "variabili": (
                    "Daily minimum/maximum temperature, total precipitation, and maximum wind "
                    "from the aggregate feed; snow feed exposes HN/HS fields, semantics "
                    "and readings not retained"
                ),
                "unita": "n.d.: units were not verified from a product data dictionary",
                "risoluzione_spaziale": (
                    f"{locations['record_count']} station-location points; "
                    f"{coverage['matched_station_location_count']} of "
                    f"{coverage['station_identifier_count_on_latest_day']} IDs on "
                    f"{coverage['latest_aggregate_day']} matched coordinates; "
                    f"nearest active station {nearest_daily['staz']} at "
                    f"{nearest_daily['distance_km']} km"
                ),
                "griglia_proiezione": "point locations in GeoJSON/WGS84; no gridded product",
                "copre_dominio_H": (
                    "partial: Trentino station network only; H-grid coverage and gridded "
                    "representativeness are not applicable or measured"
                ),
                "copre_pdi": (
                    f"no station location within 30 km; nearest active daily station "
                    f"{nearest_daily['staz']} at {nearest_daily['distance_km']} km; "
                    f"nearest snow-map point {nearest_snow['distance_km']} km"
                ),
                "risoluzione_temporale": (
                    f"daily aggregates for {daily['aggregate_day_count']} days; "
                    "snow-map validity time and update cadence not identified"
                ),
                "inizio_archivio_verificato": (
                    f"{daily['earliest_aggregate_day']} is the earliest day in one "
                    "sampled response, not a verified archive start"
                ),
                "fine_archivio_verificata": (
                    f"{daily['latest_aggregate_day']} is the latest aggregate day "
                    "in one sampled response"
                ),
                "latenza_min_mediana_max": (
                    "n.d.: one daily snapshot only; publication latency and repeatability "
                    "were not measured"
                ),
                "fonte_latenza": (
                    "n.d.: daily aggregate dates and HTTP Last-Modified are not "
                    "publication timestamps"
                ),
                "tempo_reale_entro_24h": (
                    f"not established: latest aggregate day {daily['latest_aggregate_day']} "
                    f"in a sample retrieved {metrics['retrieved_at_utc']}; daily date "
                    "does not establish publication time"
                ),
                "stesso_prodotto_archivio_e_tempo_reale": (
                    "n.d.: archive listing and historical/live product parity were not "
                    "checked"
                ),
                "byte_per_file": (
                    f"{response_sizes} decoded JSON response bytes for daily aggregates, "
                    "snow map, and station locations; not archive-file sizes"
                ),
                "file_per_giorno": "n.d.: no historical or daily archive listing acquired",
                "gb_per_anno_grezzo": (
                    "n.d.: snapshot sizes cannot be extrapolated to annual archive volume"
                ),
                "gb_totale_grezzo_periodo_utile": (
                    "n.d.: archive retention and total volume not verified"
                ),
                "gb_su_griglia_H": "n.d.: point observations; no spatial aggregation to H defined",
                "formato": (
                    "JSON daily aggregates and GeoJSON map layers; sampled bodies "
                    "deleted after parsing"
                ),
                "metodo_accesso": (
                    "public HTTPS JSON feeds referenced by the official Meteotrentino "
                    "map client; sampled GETs returned HTTP 200"
                ),
                "account_necessario": (
                    "no authentication used for the sampled GETs; other access "
                    "conditions not checked"
                ),
                "licenza": "n.d.: reuse terms and dataset license not verified",
                "attribuzione": "n.d.: attribution requirements not verified",
                "conforme_vincoli": (
                    "partial: daily values and station geometry were sampled, but no "
                    "location is within 30 km; units, license, archive parity, publication "
                    "latency, and fresh-SWE suitability remain unverified"
                ),
                "utilita_obiettivo_1": (
                    "low: regional daily precipitation candidate; nearest active station "
                    "is 45.76 km away and units were not verified"
                ),
                "utilita_obiettivo_2": (
                    "low: nearest active station is 45.76 km away; elevation/terrain "
                    "representativeness is limited"
                ),
                "utilita_obiettivo_3": (
                    "low: snow map is regional, nearest point 46.04 km away, and field "
                    "semantics/freshness are unverified"
                ),
                "url_documentazione":
                    "https://www.meteotrentino.it/dati/meteo/mappa-delle-stazioni/",
                "url_accesso": (
                    "https://www.meteotrentino.it/wp-content/uploads/jsonfiles/"
                    "valorigiornalieriaggregati.json"
                ),
                "note": (
                    "Official map client references daily aggregates and snow/location "
                    f"JSON layers. One sample returned {daily['record_count']} daily "
                    f"records for {daily['earliest_aggregate_day']}/"
                    f"{daily['latest_aggregate_day']}; "
                    f"{coverage['station_identifier_count_on_latest_day']} station IDs "
                    f"on the latest day matched "
                    f"{coverage['matched_station_location_count']} coordinates. "
                    f"Nearest active station: {nearest_daily['staz']} "
                    f"({nearest_daily['code']}, {nearest_daily['elevation']} m, "
                    f"{nearest_daily['distance_km']} km); no matched station within "
                    "30 km. "
                    f"Snow layer: {snow['record_count']} points, nearest "
                    f"{nearest_snow['distance_km']} km; no valid-time field found. "
                    f"Response sizes {response_sizes} decoded bytes, not archive files. "
                    "Values were not retained; license, units, archive, publication "
                    f"latency and product parity remain unverified. {evidenza}; {limiti}"
                ),
            }
        )
    if identificativo == "bolzano-stations":
        riga["url_documentazione"] = "https://meteo.provincia.bz.it/"
    elif identificativo in {"imerg-early", "imerg-late"}:
        proof_path = ROOT / "prove" / f"{identificativo}-granules" / "risposta.json"
        proof = json.loads(proof_path.read_text(encoding="utf-8"))
        cmr = json.loads(proof["estratto"])
        granule = cmr["feed"]["entry"][0]
        valid_end = datetime.fromisoformat(granule["time_end"].replace("Z", "+00:00"))
        updated = datetime.fromisoformat(granule["updated"].replace("Z", "+00:00"))
        metadata_update_lag_hours = (updated - valid_end).total_seconds() / 3600
        data_link = next(
            link["href"]
            for link in granule["links"]
            if link.get("rel", "").endswith("/data#") and not link.get("inherited")
        )
        riga.update(
            {
                "variabili": "IMERG precipitation rate and quality flags; granule payload not "
                    "decoded",
                "unita": "mm/h according to product family; granule layers not inspected",
                "risoluzione_spaziale": "0.1 degree nominal from product family; no grid sample "
                    "decoded",
                "griglia_proiezione": "latitude/longitude product grid; granule payload not "
                    "inspected",
                "copre_dominio_H": "partial: product family covers 60S-60N, while H extends to 75N",
                "copre_pdi": "yes by product-family latitude/longitude extent; no pixel value "
                    "sampled",
                "risoluzione_temporale": "30 minutes per granule",
                "inizio_archivio_verificato": "1998 from collection-level metadata; first granule "
                    "in this stream not queried",
                "fine_archivio_verificata": f"single CMR granule valid {granule['time_start']}"
                    f"/{granule['time_end']}",
                "latenza_min_mediana_max": f"n.d.: one CMR metadata-update proxy "
                    f"{metadata_update_lag_hours:.2f} h; not publication latency",
                "fonte_latenza": "single CMR entry.updated minus granule time_end; metadata update "
                    "is not confirmed file publication time",
                "tempo_reale_entro_24h": f"indicated by one CMR record only: metadata update "
                    f"{metadata_update_lag_hours:.2f} h after valid interval; file access not "
                    f"tested",
                "stesso_prodotto_archivio_e_tempo_reale": "no: Early/Late/Final are distinct "
                    "processing streams; archive parity not checked",
                "byte_per_file": f"n.d.: no granule HEAD/GET; CMR granule_size "
                    f"field={granule.get('granule_size')} with unit not asserted",
                "file_per_giorno": "48 nominal granules/day from 30-minute cadence; daily listing "
                    "not counted",
                "gb_per_anno_grezzo": "n.d.: granule payload size not measured",
                "gb_totale_grezzo_periodo_utile": "n.d.: archive listing and actual granule sizes "
                    "not measured",
                "gb_su_griglia_H": "n.d.: no granule sample or regridding performed",
                "formato": "HDF5 from the CMR granule identifier; payload not downloaded",
                "metodo_accesso": "public CMR granule metadata with HTTPS data link; no product "
                    "request made",
                "account_necessario": "n.d.: CMR online_access_flag is true, but unauthenticated "
                    "file access was not tested",
                "licenza": "n.d.: product reuse terms not verified in this collection check",
                "attribuzione": "n.d.: product citation requirements not verified",
                "conforme_vincoli": "partial: one recent granule identified; no actual file "
                    "access, license, pixel, or 3-point latency verification",
                "utilita_obiettivo_1": "medium comparison candidate; satellite-derived estimate is "
                    "not a local gauge observation",
                "utilita_obiettivo_2": "medium regional precipitation covariate; 0.1 degree is "
                    "coarse for Alpine terrain",
                "utilita_obiettivo_3": "medium for Early/Late stream comparison only; one metadata "
                    "timestamp does not establish operational latency",
                "url_accesso": proof["url_richiesto"],
                "note": f"CMR HTTP 200, granule {granule['producer_granule_id']}; valid "
                    f"{granule['time_start']}/{granule['time_end']}; metadata updated "
                    f"{granule['updated']} ({metadata_update_lag_hours:.2f} h after valid end). "
                    f"CMR granule_size field={granule.get('granule_size')} (unit not asserted), "
                    f"online_access_flag={granule.get('online_access_flag')}; data link {data_link}"
                    f". Metadata response is not the scientific file; no file headers, bytes, "
                    f"checksum, authentication, or license were measured. {evidenza}; {limiti}",
            }
        )
        if identificativo == "imerg-early":
            access_metrics = json.loads(
                (ROOT / "prove" / "imerg-early-access-metrics.json").read_text(
                    encoding="utf-8"
                )
            )
            head_metrics = access_metrics["anonymous_head"]
            range_metrics = access_metrics["anonymous_range_get"]
            riga.update(
                {
                    "byte_per_file": f"{head_metrics['content_length_bytes']:,} bytes from an "
                        f"anonymous HEAD response; ranged GET redirected to Earthdata Login and "
                        f"returned no payload bytes",
                    "formato": "HDF5 according to the CMR granule identifier; payload signature "
                        "not verified because unauthenticated GET returned no bytes",
                    "metodo_accesso": "Public CMR metadata; GES DISC HEAD redirect returned HTTP "
                        "200; unauthenticated ranged GET redirected to Earthdata Login",
                    "stato": "BLOCCATO_DA_ACCESSO",
                    "account_necessario": f"yes for file content: unauthenticated ranged GET "
                        f"returned HTTP {range_metrics['asset_status']} and redirected to "
                        f"{range_metrics['authentication_host']}"
                        f"{range_metrics['authentication_path']}; CMR metadata and HEAD were "
                        f"public",
                    "licenza": "NASA GPM Data Usage Policy says processed GPM data are freely "
                        "available; no CC/SPDX identifier is stated on that policy page",
                    "attribuzione": "Citation required: acknowledge the dataset source; cite "
                        "producer, release date, title/version, archive, access date, and DOI or "
                        "persistent data locator",
                    "conforme_vincoli": "partial: the GPM policy permits free use with citation, "
                        "but unauthenticated content GET requires Earthdata Login; one "
                        "metadata-update proxy only; 60S-60N coverage does not span all of H",
                    "tempo_reale_entro_24h": f"one CMR metadata update "
                        f"{metadata_update_lag_hours:.2f} h after valid end; this is not measured "
                        f"file publication latency, and anonymous GET requires Earthdata Login",
                    "url_accesso": data_link,
                    "note": f"CMR HTTP 200, granule {granule['producer_granule_id']}; valid "
                        f"{granule['time_start']}/{granule['time_end']}; updated "
                        f"{granule['updated']} ({metadata_update_lag_hours:.2f} h metadata proxy). "
                        f"Anonymous HEAD: HTTP {head_metrics['source_status']} to CloudFront, then "
                        f"HTTP {head_metrics['asset_status']}, Content-Length "
                        f"{head_metrics['content_length_bytes']:,} bytes. Anonymous Range GET "
                        f"{range_metrics['range_requested']}: HTTP {range_metrics['source_status']}"
                        f" to CloudFront then HTTP {range_metrics['asset_status']} to Earthdata "
                        f"Login; {range_metrics['payload_bytes_received']} payload bytes received, "
                        f"no signed URL or response body retained. NASA GPM policy says processed "
                        f"data are freely available and requests citation. {evidenza}; {limiti}",
                }
            )
    elif identificativo == "meteoswiss-combiprecip":
        metrics_path = ROOT / "prove" / "meteoswiss-radar-sample-metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        measurements = metrics["measurements"]
        sizes = [int(row["headers"]["Content-Length"]) for row in measurements]
        created_lags = [
            (
                datetime.fromisoformat(row["stac_created"].replace("Z", "+00:00"))
                - datetime.fromisoformat(row["valid_time_utc"])
            ).total_seconds()
            / 60
            for row in measurements
        ]
        modified_lags = [
            (
                parsedate_to_datetime(row["headers"]["Last-Modified"])
                - datetime.fromisoformat(row["valid_time_utc"])
            ).total_seconds()
            / 3600
            for row in measurements
        ]
        daily_asset_counts = [int(row["product_files_per_day"]) for row in measurements]
        files_per_day = int(median(daily_asset_counts))
        page_items = [item for page in metrics["stac_pages"] for item in page["items"]]
        active_items = [item for item in page_items if item["cpc_60min_asset_count"]]
        first_file_time = min(item["first_cpc_asset"]["valid_time_utc"] for item in active_items)
        last_file_time = max(item["last_cpc_asset"]["valid_time_utc"] for item in active_items)
        full_day_counts = [
            item["cpc_60min_asset_count"]
            for item in active_items
            if item["cpc_60min_asset_count"] >= 288
        ]
        complete_day_min = min(full_day_counts)
        complete_day_max = max(full_day_counts)
        mean_file_bytes = median(sizes)
        raw_gb_year = mean_file_bytes * files_per_day * 365 / 1_000_000_000
        raw_gb_14d = mean_file_bytes * files_per_day * 14 / 1_000_000_000
        h_grid_gb_14d = 4 * 14 * 104661 * 4 / 1_000_000_000
        item_dates = [row["valid_time_utc"] for row in measurements]
        last_modified_hours = [round(value, 2) for value in modified_lags]
        sample_rate_mib_s = (
            metrics["sample"]["response_bytes"]
            / metrics["sample"]["download_elapsed_seconds"]
            / 1024**2
        )
        raw_download_hours = raw_gb_14d * 1_000_000_000 / (
            sample_rate_mib_s * 1024**2 * 3600
        )
        riga.update(
            {
                "variabili": "CombiPrecip CPC: precipitazione combinata radar e pluviometri al "
                    "suolo; campione HDF5 non decodificato",
                "unita": "n.d.: PUM/schema HDF5 non letto; nessuna unita' inferita",
                "risoluzione_spaziale": "n.d.: griglia HDF5 non decodificata; copertura STAC "
                    "5.96-10.49 E, 45.82-47.81 N",
                "griglia_proiezione": "n.d.: HDF5 non aperto; bbox STAC WGS84",
                "copre_dominio_H": "parziale: Svizzera; bbox STAC interseca solo il margine "
                    "occidentale di H",
                "copre_pdi": "no: longitudine massima bbox 10.49 E, PDI 12.5 E",
                "risoluzione_temporale": "Accumulo rolling di 60 minuti; asset pubblicati con "
                    "cadenza di 5 minuti, verificata sui timestamp filename",
                "inizio_archivio_verificato": f"{first_file_time}; primo asset CPC nell'intera "
                    f"paginazione STAC visibile",
                "fine_archivio_verificata": f"{last_file_time}; ultimo asset CPC nell'intera "
                    f"paginazione STAC visibile",
                "latenza_min_mediana_max": (
                    f"{min(created_lags):.2f}/{median(created_lags):.2f}/{max(created_lags):.2f} "
                    f"min, STAC asset created-valid-time; "
                    f"Last-Modified del file {min(modified_lags):.2f}/{median(modified_lags):.2f}"
                    f"/{max(modified_lags):.2f} h"
                ),
                "fonte_latenza": "misurata: tre timestamp asset.created meno valid-time; "
                    "Last-Modified e' successivo e riflette aggiornamento archivio, non "
                    "pubblicazione originaria",
                "tempo_reale_entro_24h": f"si: STAC include asset validi fino a {last_file_time} "
                    f"nel listing del 2026-10-10; copertura limitata alla Svizzera",
                "stesso_prodotto_archivio_e_tempo_reale": "n.d.: STAC espone una finestra rolling "
                    "di 14 giorni; archivio storico lungo e feed operativo separato non verificati",
                "byte_per_file": f"{min(sizes)}/{int(median(sizes))}/{max(sizes)} byte "
                    f"min/mediana/max da HEAD su 3 file consecutivi",
                "file_per_giorno": f"mediana {files_per_day} asset/giorno su 3 item recenti; "
                    f"giornate complete STAC osservate: {complete_day_min}-{complete_day_max}; "
                    f"ultimo giorno parziale: {daily_asset_counts[-1]} asset",
                "gb_per_anno_grezzo": f"STIMATO {raw_gb_year:.6f} GB/anno: mediana byte/file x "
                    f"{files_per_day} file/giorno x 365 / 1e9; variabilita' diurna non campionata",
                "gb_totale_grezzo_periodo_utile": f"STIMATO {raw_gb_14d:.6f} GB/14 giorni: mediana "
                    f"byte/file x {files_per_day} x 14 / 1e9; finestra catalogo dichiarata, non "
                    f"archivio training",
                "gb_su_griglia_H": f"STIMATO {h_grid_gb_14d:.9f} GB per 14 giorni al passo H: 4x14 "
                    f"istanti x 104661 celle x 4 byte; regridding non eseguito e dominio non "
                    f"coperto per intero",
                "formato": "HDF5; firma binaria verificata all'offset 0; dataset/attributi non "
                    "estratti per assenza parser installato",
                "metodo_accesso": "STAC pubblico data.geo.admin.ch; HEAD asset HTTPS e GET "
                    "temporaneo HDF5",
                "account_necessario": "no per collection STAC e asset campionati senza "
                    "autenticazione",
                "licenza": "CC-BY, da metadata STAC della collection",
                "attribuzione": "attribuire a Federal Office of Meteorology and Climatology "
                    "MeteoSwiss; licenza CC-BY",
                "conforme_vincoli": "no per PDI e per input operativo corrente: fuori bbox del "
                    "punto e feed disponibile osservato oltre 24 ore",
                "utilita_obiettivo_1": "bassa: precipitazione osservata combinata, ma non copre "
                    "PDI e finestra catalogo recente insufficiente per training dal 2019",
                "utilita_obiettivo_2": "nessuna: PDI e' fuori dalla bbox del prodotto",
                "utilita_obiettivo_3": "bassa: il prodotto aggiorna entro 24h per la Svizzera, ma "
                    "non copre PDI",
                "note": f"Collection {metrics['collection_id']}; bbox "
                    f"{metrics['collection_bbox_wgs84']}; catalogo dichiara finestra rolling di 14 "
                    f"giorni. Paginazione completa: {metrics['stac_page_count']} pagine, "
                    f"{metrics['stac_item_count']} item (incluso un item futuro senza asset); "
                    f"asset validi {first_file_time}/{last_file_time}. Tre HEAD CPC: valid-time "
                    f"{item_dates}, dimensioni {sizes} byte, Content-Length concorde. STAC "
                    f"created-valid lag {min(created_lags):.2f}/{median(created_lags):.2f}"
                    f"/{max(created_lags):.2f} min; Last-Modified-valid lag {last_modified_hours} "
                    f"h. Campione {metrics['sample']['response_bytes']} byte in "
                    f"{metrics['sample']['download_elapsed_seconds']} s ({sample_rate_mib_s:.2f} "
                    f"MiB/s), SHA-256 {metrics['sample']['sha256']}, firma HDF5 a offset "
                    f"{metrics['sample']['hdf5_magic_offset']}; cancellato, non decodificato. "
                    f"Download stimato finestra rolling: {raw_download_hours:.2f} h alla banda di "
                    f"questo campione. Stime volume con formula nei campi; {evidenza}; {limiti}",
            }
        )
    _normalizza_campi_enum(riga)
    return riga


def scrivi_matrice(righe: list[dict[str, str]]) -> None:
    destinazione = ROOT / "fonti.csv"
    with destinazione.open("w", encoding="utf-8", newline="") as file_csv:
        writer = csv.DictWriter(file_csv, fieldnames=CAMPI, extrasaction="raise")
        writer.writeheader()
        writer.writerows(righe)


def scrivi_schede(righe: list[dict[str, str]]) -> None:
    SCHEDE.mkdir(parents=True, exist_ok=True)
    for riga in righe:
        destinazione = SCHEDE / f"{riga['id']}.md"
        contenuto = [f"# {riga['nome']}", ""]
        contenuto.extend(f"- **{campo}**: {riga[campo]}" for campo in CAMPI)
        contenuto.extend(("", "`n.d.` indica dato non determinato; la motivazione e' riportata nel "
            "campo." ,
            ""))
        destinazione.write_text("\n".join(contenuto), encoding="utf-8")


def main() -> None:
    righe = [crea_riga(record) for record in FONTI]
    identificativi = [riga["id"] for riga in righe]
    assert len(identificativi) == len(set(identificativi)), "ID fonte duplicato"
    scrivi_matrice(righe)
    scrivi_schede(righe)
    print(f"Fonti: {len(righe)}; campi CSV: {len(CAMPI)}; stati: {len(STATI)}")


if __name__ == "__main__":
    main()
