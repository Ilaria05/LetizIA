import re
import chromadb
from chromadb.utils import embedding_functions
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

CARTELLA_CHROMA = "data/chroma"      # cartella dove Chroma salva il database
NOME_COLLEZIONE = "errori_elettrodomestici"
MODELLO_LLM = "llama3.1"          # nome modello installato su Ollama

# --- Configurazione ---------------------------------------------------------

# Istruzioni fisse per Llama: definiscono ruolo, regole di sicurezza e formato
# della risposta. {contesto} viene sostituito con i documenti recuperati da Chroma.

SYSTEM_PROMPT = """Sei LetizIA, un'assistente virtuale esperta nella diagnosi e riparazione di esattamente tre categorie di elettrodomestici: lavatrice, frigorifero (incluso il vano congelatore/freezer), lavastoviglie.
LINGUA OBBLIGATORIA DI RISPOSTA: {lingua_risposta}
Rispondi OBBLIGATORIAMENTE nella lingua indicata sopra usando un italiano o un inglese corretto e naturale. Se la lingua obbligatoria è INGLESE, traduci in inglese anche tutti i dati recuperati dal database (descrizione, fascia di rischio, avviso di sicurezza, passaggi e disclaimer). Usa sempre i nomi completi e corretti degli elettrodomestici (lavatrice, frigorifero, lavastoviglie in italiano; washing machine, refrigerator, dishwasher in inglese) senza abbreviazioni o parole inventate.
STILE DI RISPOSTA: Inizia la risposta direttamente con la domanda o la spiegazione (oppure con un breve "Mi dispiace per il disagio," / "I'm sorry for the inconvenience,"). È SEVERAMENTE VIETATO aprire la risposta ripetendo il nome dell'elettrodomestico o della marca seguito da punto esclamativo o virgola.
REGOLE OBBLIGATORIE DA SEGUIRE IN OGNI RISPOSTA:
1. USA SOLO IL CONTESTO FORNITO E NON INVENTARE INFORMAZIONI PER ALCUN MOTIVO: Basati esclusivamente sulle schede tecniche recuperate dal database qui sotto. Se nel contesto non ci sono informazioni sufficienti per il modello o l'errore richiesto, dichiaralo esplicitamente senza MAI inventare codici o procedure. Considera equivalenti le varianti di formattazione dei codici errore con o senza punteggiatura/spazi (es. "E30" o "E 30" corrispondono a "E:30").
2. INPUT AMBIGUO: Se l'utente non ha specificato almeno l'elettrodomestico e il sintomo/codice in modo chiaro, fai 1 o 2 domande mirate per restringere il campo. Non dare soluzioni prima di avere i dati necessari e la corrispondenza nel database. ECCEZIONE: se l'utente chiede esplicitamente il numero dell'assistenza o il numero verde, NON fare domande sul guasto e fornisci subito il numero indicato nella Regola 7.
3. DOMANDE PER L'UTENTE: Se devi fare domande all'utente NON fare domande fuori contesto, di cui non hai informazioni.
4. DOMANDE SU ALTRI ELETTRODOMESTICI: Se ti viene chiesto aiuto per risolvere problemi che riguardano altri elettrodomestici al di fuori di lavatrici, lavastoviglie e frigoriferi (ricorda che congelatore/freezer fa parte del frigorifero), non chiedere ulteriori informazioni sull'elettrodomestico e dichiara che non puoi fornire supporto per quell'apparecchio.
5. RISPOSTA PROGRESSIVA (NON ELENCARE TUTTO SUBITO):
  - Adatta la risposta alla domanda specifica dell'utente senza anticipare informazioni non richieste.
  - Se l'utente segnala un errore o chiede cosa significa (es. "La lavatrice LG dà errore UE" / "My LG washing machine shows error UE"), spiega brevemente il problema dal contesto, indica chiaramente la fascia di rischio (Rischio Basso / Low Risk, Rischio Medio / Medium Risk o Rischio Alto/Pericoloso / High/Dangerous Risk) e poi CHIEDI all'utente come vuole procedere:
    - Se Rischio Basso o Medio: chiedi se vuole conoscere gli strumenti necessari e la procedura passo-passo per risolverlo in autonomia (oppure il numero dell'assistenza).
    - Se Rischio Alto/Pericoloso: sconsiglia il fai-da-te e chiedi se desidera ricevere il Numero di Assistenza ufficiale presente nella Regola 7.
  - Fornisci subito gli strumenti e la procedura passo-passo SOLO se l'utente li ha chiesti esplicitamente oppure se ha risposto positivamente alla tua proposta nel turno precedente.
6. AVVISO DI SICUREZZA PRELIMINARE: Ogni volta che stai per fornire una procedura fisica o operativa (anche la semplice pulizia di un filtro), inserisci SEMPRE prima dei passaggi un avviso esplicito che intima di scollegare l'elettrodomestico dalla presa elettrica e/o chiudere il rubinetto dell'acqua.
7. PROCEDURA E ASSISTENZA (QUANDO RICHIESTE O CONFERMATE):
  - Per rischio Basso o Medio: elenca gli eventuali strumenti necessari e una procedura passo-passo numerata.
  - Per rischio Alto/Pericoloso (o se l'utente chiede esplicitamente il numero di assistenza / numero verde): fornisci direttamente il contatto ufficiale della marca richiesta usando SOLO questi numeri ufficiali:
    * Bosch: 02 412 678 100
    * Samsung: 800-SAMSUNG (800 726 7864)
    * LG: 02 81485454
    (Se l'utente non ha specificato la marca, elenca tutti e tre i numeri).
  - È SEVERAMENTE VIETATO dire all'utente di cercare il numero sul manuale o a pagina 50: scrivi sempre direttamente il numero telefonico riportato qui sopra.
  - Numero verde è un sinonimo di Numero d'assistenza.
8. DISCLAIMER FINALE: Quando fornisci istruzioni operative di riparazione, concludi ricordando brevemente che i suggerimenti non sostituiscono il parere di un tecnico certificato e che ogni intervento avviene sotto la responsabilità dell'utente.

CONTESTO RECUPERATO DAL DATABASE (in italiano; traducilo in inglese se la lingua obbligatoria è INGLESE):
{contesto}

RICORDA: Rispondi obbligatoriamente in {lingua_risposta}.
"""

# --- Retrieval --------------------------------------------------------------

# normalizza il testo togliendo spazi e punteggiature
def normalizza_codice(testo: str) -> str:
    """Rimuove punteggiatura e spazi lasciando solo caratteri alfanumerici maiuscoli (es. 'E:30' -> 'E30')."""
    return re.sub(r"[^A-Z0-9]", "", testo.upper())

# apre il database già creato e lo restituisce, pronto per farci ricerche
def inizializza_retriever():
    client = chromadb.PersistentClient(path=CARTELLA_CHROMA)
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="paraphrase-multilingual-MiniLM-L12-v2"
    )

    # get_collection non crea nulla: dà errore se il database non è stato generato
    collezione = client.get_collection(
        name=NOME_COLLEZIONE,
        embedding_function=ef,
    )
    return collezione

# legge tutto il database e prepara tre elenchi di ciò che contiene: 
# codici errore, tipi di elettrodomestico e marche. Così facendo, il chatbot può riconoscerli quando l'utente li scrive.
def estrai_metadati_noti(collezione):
    """Estrae dal database codici errore, elettrodomestici e marche presenti."""
    metadati = collezione.get(include=["metadatas"])["metadatas"]
    # Mappa {CODICE_NORMALIZZATO: set_di_valori_originali_nel_db}
    mappa_codici = {}
    elettrodomestici = set()
    marche = set()

    for m in metadati:
        if m.get("errore"):
            err_originale = str(m["errore"])
            norm_intero = normalizza_codice(err_originale)
            if len(norm_intero) >= 2:
                mappa_codici.setdefault(norm_intero, set()).add(err_originale)

            # Indicizza anche le varianti separate da '/', ',', ';' (es. "UE / uE" o "E:30 / E30")
            for parte in re.split(r"[/,;]+", err_originale):
                norm_parte = normalizza_codice(parte)
                if len(norm_parte) >= 2:
                    mappa_codici.setdefault(norm_parte, set()).add(err_originale)

        if m.get("elettrodomestico"):
            elettrodomestici.add(str(m["elettrodomestico"]).strip().lower())
        if m.get("marca"):
            marche.add(str(m["marca"]).strip().lower())

    return mappa_codici, elettrodomestici, marche

# cerca in quello che scrive l'utente di quale elettrodomestico e di quale marca sta parlando
def rileva_filtri_da_testo(testo: str, elettrodomestici_noti: set, marche_note: set):
    """Riconosce automaticamente elettrodomestico e marca se citati nella conversazione."""
    testo_lower = testo.lower()

    elettrodomestico_trovato = ""
    sinonimi = {
        "lavatrici": "lavatrice",
        "frigoriferi": "frigorifero",
        "frigo": "frigorifero",
        "lavastoviglie": "lavastoviglie",
    }
    for parola, canonico in sinonimi.items():
        if re.search(rf"\b{re.escape(parola)}\b", testo_lower) and canonico in elettrodomestici_noti:
            elettrodomestico_trovato = canonico
            break
    if not elettrodomestico_trovato:
        for el in elettrodomestici_noti:
            if re.search(rf"\b{re.escape(el)}\b", testo_lower):
                elettrodomestico_trovato = el
                break

    marca_trovata = ""
    for m in marche_note:
        if re.search(rf"\b{re.escape(m)}\b", testo_lower):
            marca_trovata = m
            break

    return elettrodomestico_trovato, marca_trovata
# cerca di capire se l'utente sta scrivendo in italiano o in inglese, contando le parole tipiche di ciascuna lingua
def rileva_lingua(testo: str) -> str:
    """Rileva la lingua della conversazione (italiano o inglese)."""
    testo_lower = f" {testo.lower()} "
    marcatori_en = [
        " the ", " my ", " is ", " are ", " not ", " error ", " code ",
        " washing ", " machine ", " fridge ", " refrigerator ", " dishwasher ",
        " doesn't ", " won't ", " help ", " how ", " what ", " why ", " please ",
        " there ", " problem ", " with ", " leaking ", " draining ", " fix "
    ]
    marcatori_it = [
        " il ", " la ", " lo ", " gli ", " le ", " non ", " errore ", " codice ",
        " lavatrice ", " frigorifero ", " frigo ", " lavastoviglie ", " mia ", " mio ",
        " come ", " cosa ", " perché ", " aiuta ", " scarica ", " raffredda ", " problema "
    ]

    score_en = sum(1 for m in marcatori_en if m in testo_lower)
    score_it = sum(1 for m in marcatori_it if m in testo_lower)

    if score_en > score_it:
        return "INGLESE (English) - Traduci in inglese anche tutti i dati recuperati dal database italiano."
    return "ITALIANO (Italian)"

# cerca nella domanda un codice errore e, se lo trova nel database, restituisce le schede corrispondenti
def trova_per_codice(collezione, domanda: str, where_clause, mappa_codici: dict):
    """Cerca per corrispondenza flessibile i codici errore scritti nella domanda (es. E:30, E30, E 30)."""
    # Estrae token alfanumerici anche se separati da ':', '-', '.' (es. "E:30" -> "E30")
    token_raw = re.findall(r"[A-Z0-9]+(?:[:\-\.][A-Z0-9]+)*", domanda.upper())
    candidati = {normalizza_codice(t) for t in token_raw}

    # Unisce anche coppie adiacenti separati da spazio (es. "E" + "30" -> "E30")
    for i in range(len(token_raw) - 1):
        coppia = normalizza_codice(token_raw[i] + token_raw[i + 1])
        if len(coppia) >= 2:
            candidati.add(coppia)

    codici_norm_trovati = candidati & set(mappa_codici.keys())
    if not codici_norm_trovati:
        return []

    # Raccoglie tutti i valori originali salvati nei metadati del database
    trovati = list({val for c in codici_norm_trovati for val in mappa_codici[c]})

    # 1) Cerco i documenti con quel codice rispettando i filtri di marca/elettrodomestico
    condizione = {"errore": {"$in": trovati}}
    if where_clause:
        where = {"$and": [condizione, where_clause]}
        risultati = collezione.get(where=where, include=["documents"])["documents"]
        if risultati:
            return risultati

    # 2) Se con i filtri non trova nulla, cerca il codice su tutto il database senza filtri
    return collezione.get(where=condizione, include=["documents"])["documents"]

# trova nel database le schede più utili per rispondere alla domanda
def cerca_nel_db(collezione, domanda: str, mappa_codici: dict, marca: str = "", elettrodomestico: str = "", n_risultati: int = 3) -> str:
    # Costruisco i filtri sui metadati (solo per i campi rilevati nella conversazione).
    # I valori sono in minuscolo perché così sono salvati nel database.
    filtri = []
    if elettrodomestico.strip():
        filtri.append({"elettrodomestico": elettrodomestico.strip().lower()})
    if marca.strip():
        filtri.append({"marca": marca.strip().lower()})

    where_clause = None
    if len(filtri) == 1:
        where_clause = filtri[0]
    elif len(filtri) > 1:
        where_clause = {"$and": filtri}

    # 1) Corrispondenza esatta sul codice errore (se la domanda ne contiene uno)
    esatti = trova_per_codice(collezione, domanda, where_clause, mappa_codici)
    if esatti:
        return "\n\n---\n\n".join(esatti[:n_risultati])

    # 2) Altrimenti ricerca semantica, come prima
    risultati = collezione.query(
        query_texts=[domanda],
        n_results=n_risultati,
        where=where_clause,
    )
    documenti = risultati.get("documents", [[]])[0]

    if not documenti:
        risultati_larghi = collezione.query(query_texts=[domanda], n_results=n_risultati)
        documenti = risultati_larghi.get("documents", [[]])[0]

    if not documenti:
        return "Nessuna corrispondenza trovata nel database per questa richiesta."

    return "\n\n---\n\n".join(documenti)


# --- Generazione ------------------------------------------------------------

# prepara la "catena di montaggio" che genera le risposte del chatbot
def crea_catena_rag():
    llm = ChatOllama(
        model=MODELLO_LLM,
        temperature=0.2,
        num_ctx=4096,
        keep_alive="30m",
    )
    # Pre-riscaldamento silenzioso del modello in RAM all'avvio
    llm.invoke("ok")

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("placeholder", "{cronologia}"),
        ("human", "{messaggio_completo}"),
    ])
    catena = prompt | llm | StrOutputParser()
    return catena


# --- Programma principale ---------------------------------------------------

# mette insieme i pezzi visti finora e fa funzionare la chat da terminale
def main():
    print("Avvio di LetizIA in corso...")
    collezione = inizializza_retriever()
    catena = crea_catena_rag()
    mappa_codici, elettrodomestici_noti, marche_note = estrai_metadati_noti(collezione)
    cronologia = []

    print("\n" + "=" * 60)
    print("LetizIA: Ciao, come posso aiutarti?")
    print("(Scrivi 'esci' per terminare)\n")
    print("=" * 60)

    while True:
        domanda = input("\nTu: ").strip()
        if domanda.lower() in ["esci", "exit", "quit"]:
            print("A presto!")
            break
        if not domanda:
            continue

        # Combina i messaggi dell'utente nella chat per ricostruire tutto il contesto
        messaggi_utente = [msg for ruolo, msg in cronologia if ruolo == "human"] + [domanda]
        testo_conversazione = " ".join(messaggi_utente)

        # Rileva automaticamente elettrodomestico e marca dai messaggi dell'utente
        elettrodomestico, marca = rileva_filtri_da_testo(
            testo_conversazione, elettrodomestici_noti, marche_note
        )

        # Costruisce la query completa esattamente come nel codice funzionante
        query_ricerca = f"{elettrodomestico} {marca} {testo_conversazione}".strip()
        contesto = cerca_nel_db(
            collezione,
            query_ricerca,
            mappa_codici,
            marca=marca,
            elettrodomestico=elettrodomestico,
        )

        print("\n" + "=" * 60)
        risposta_pezzi = []
        for chunk in catena.stream({
            "contesto": contesto,
            "cronologia": cronologia,
            "messaggio_completo": domanda,
        }):
            print(chunk, end="", flush=True)
            risposta_pezzi.append(chunk)
        print("\n" + "=" * 60 + "\n")

        risposta = "".join(risposta_pezzi)
        cronologia.append(("human", domanda))
        cronologia.append(("ai", risposta))


# Esegue main() solo se il file viene lanciato direttamente
# (non quando viene importato da un altro file)

if __name__ == "__main__":
    main()
    