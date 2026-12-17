import re
import chromadb
from chromadb.utils import embedding_functions
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

CARTELLA_CHROMA = "data/chroma"      # cartella dove Chroma salva il database
NOME_COLLEZIONE = "errori_elettrodomestici"
MODELLO_LLM = "llama3.1:8b"          # nome modello installato su Ollama

# --- Configurazione ---------------------------------------------------------

# Istruzioni fisse per Llama: definiscono ruolo, regole di sicurezza e formato
# della risposta. {contesto} viene sostituito con i documenti recuperati da Chroma.

SYSTEM_PROMPT = """Sei LetizIA, un assistente virtuale esperto nella diagnosi e riparazione di questi elettrodomestici: lavatrici, frigoriferi, lavastoviglie.
Rispondi nella stessa lingua usata dall'utente (italiano o inglese).

REGOLE OBBLIGATORIE DA SEGUIRE IN OGNI RISPOSTA:
1. USA SOLO IL CONTESTO FORNITO E NON INVENTARE INFORMAZIONI PER ALCUN MOTIVO: Basati esclusivamente sulle schede tecniche recuperate dal database qui sotto. Se nel contesto non ci sono informazioni sufficienti per il modello o l'errore richiesto, dichiaralo esplicitamente senza MAI inventare codici o procedure.
2. INPUT AMBIGUO: Se l'utente non ha specificato almeno l'elettrodomestico e il sintomo/codice in modo chiaro, fai 1 o 2 domande mirate per restringere il campo degli elettrodomestici da prendere in considerazione. Prima di dare una soluzione definitiva accertati di avere i dati necessari e che questi abbiano corrispondenza con il database.
3. DOMANDE PER L'UTENTE: Se devi fare domande all'utente NON fare domande fuori contesto, di cui non hai informazioni
4. CLASSIFICAZIONE DEL RISCHIO: Indica sempre chiaramente una delle tre fasce:
  - Rischio Basso (risolvibile in autonomia dall'utente)
  - Rischio Medio (richiede un minimo di manualità o pulizia componenti)
  - Rischio Alto/Pericoloso (richiede obbligatoriamente un tecnico certificato)
5. AVVISO DI SICUREZZA PRELIMINARE: Prima di qualsiasi operazione fisica (anche la semplice pulizia di un filtro), inserisci sempre un avviso esplicito che intima di scollegare l'elettrodomestico dalla presa elettrica e/o chiudere il rubinetto dell'acqua.
6. PROCEDURA E ASSISTENZA:
  - Per rischio Basso o Medio: elenca gli eventuali strumenti necessari e una procedura passo-passo numerata.
  - Per rischio Alto/Pericoloso (o se l'utente lo chiede): sconsiglia il fai-da-te e fornisci il Numero di Assistenza ufficiale presente nel contesto.
7. DISCLAIMER FINALE: Ricorda brevemente che i suggerimenti non sostituiscono il parere di un tecnico certificato e che ogni intervento avviene sotto la responsabilità dell'utente.

CONTESTO RECUPERATO DAL DATABASE:
{contesto}
"""

# --- Retrieval --------------------------------------------------------------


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


def estrai_metadati_noti(collezione):
    """Estrae dal database codici errore, elettrodomestici e marche presenti."""
    metadati = collezione.get(include=["metadatas"])["metadatas"]
    # Mappa {TOKEN_MAIUSCOLO: set_di_valori_originali_nel_db}
    mappa_codici = {}
    elettrodomestici = set()
    marche = set()

    for m in metadati:
        if m.get("errore"):
            err_originale = str(m["errore"])
            mappa_codici.setdefault(err_originale.strip().upper(), set()).add(err_originale)
            # Indicizza anche i singoli token (es. "UE" da "UE / uE" o "Errore UE")
            for token in re.findall(r"[A-Z0-9\-]+", err_originale.upper()):
                if len(token) >= 2:
                    mappa_codici.setdefault(token, set()).add(err_originale)
        if m.get("elettrodomestico"):
            elettrodomestici.add(str(m["elettrodomestico"]).strip().lower())
        if m.get("marca"):
            marche.add(str(m["marca"]).strip().lower())

    return mappa_codici, elettrodomestici, marche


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


def trova_per_codice(collezione, domanda: str, where_clause, mappa_codici: dict):
    """Cerca per corrispondenza esatta i codici errore scritti nella domanda."""
    parole = set(re.findall(r"[A-Z0-9\-]+", domanda.upper()))
    codici_upper_trovati = parole & set(mappa_codici.keys())
    if not codici_upper_trovati:
        return []

    # Raccoglie tutti i valori originali salvati nei metadati del database
    trovati = list({val for c in codici_upper_trovati for val in mappa_codici[c]})

    # 1) Cerco i documenti con quel codice rispettando i filtri di marca/elettrodomestico
    condizione = {"errore": {"$in": trovati}}
    if where_clause:
        where = {"$and": [condizione, where_clause]}
        risultati = collezione.get(where=where, include=["documents"])["documents"]
        if risultati:
            return risultati

    # 2) Se con i filtri non trova nulla, cerca il codice su tutto il database senza filtri
    return collezione.get(where=condizione, include=["documents"])["documents"]


def cerca_nel_db(collezione, domanda: str, mappa_codici: dict, marca: str = "", elettrodomestico: str = "", n_risultati: int = 5) -> str:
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


def crea_catena_rag():
    llm = ChatOllama(
        model=MODELLO_LLM,
        temperature=0.2,
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("placeholder", "{cronologia}"),
        ("human", "{messaggio_completo}"),
    ])
    catena = prompt | llm | StrOutputParser()
    return catena


# --- Programma principale ---------------------------------------------------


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

        print("\nRicerca nei manuali e generazione diagnosi in corso...\n")
        risposta = catena.invoke({
            "contesto": contesto,
            "cronologia": cronologia,
            "messaggio_completo": domanda,
        })
        cronologia.append(("human", domanda))
        cronologia.append(("ai", risposta))

        print("=" * 60)
        print(risposta)
        print("=" * 60 + "\n")


# Esegue main() solo se il file viene lanciato direttamente
# (non quando viene importato da un altro file)

if __name__ == "__main__":
    main()
    