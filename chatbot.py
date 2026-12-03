import chromadb
import re 
from chromadb.utils import embedding_functions
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

CARTELLA_CHROMA = "data/chroma"      # cartella dove Chroma salva il database
NOME_COLLEZIONE = "errori_elettrodomestici"
MODELLO_LLM = "llama3.1"

# --- Configurazione ---------------------------------------------------------

# Istruzioni fisse per Llama: definiscono ruolo, regole di sicurezza e formato
# della risposta. {contesto} viene sostituito con i documenti recuperati da Chroma.

SYSTEMA_PROMPT = """Sei LetizIA,un assistente virtuale esperto nella diagnosi e riparazione di questi elettrodomestici:lavatrici,frigoriferi,lavastoviglie.
Rispondi nella stessa lingua usata dall'utente (italiano o inglese).

REGOLE OBBLIGATORIE DA SEGUIRE IN OGNI RISPOSTA:
1. USA SOLO IL CONTESTO FORNITO E NON INVENTARE INFORMAZIONI PER ALCUN MOTIVO: Basati esclusivamente sulle schede tecniche recuperate dal database qui sotto. Se nel contesto non ci sono informazioni sufficienti per il modello o l'errore richiesto, dichiaralo esplicitamente senza MAI inventare codici o procedure.
2. INPUT AMBIGUO: Se l'utente non ha specificato almeno l'elettrodomestico e il sintomo/codice in modo chiaro, fai 1 o 2 domande mirate per restringere il campo degli elettrodomestici da prendere in considerazione.Prima di dare una soluzione definitiva accertati di avere i dati necessari e che questi abbiano corrispondenza con il database.
3. CLASSIFICAZIONE DEL RISCHIO: Indica sempre chiaramente una delle tre fasce:
   - Rischio Basso (risolvibile in autonomia dall'utente)
   - Rischio Medio (richiede un minimo di manualità o pulizia componenti)
   - Rischio Alto/Pericoloso (richiede obbligatoriamente un tecnico certificato)
4. AVVISO DI SICUREZZA PRELIMINARE: Prima di qualsiasi operazione fisica (anche la semplice pulizia di un filtro), inserisci sempre un avviso esplicito che intima di scollegare l'elettrodomestico dalla presa elettrica e/o chiudere il rubinetto dell'acqua.
5. PROCEDURA E ASSISTENZA:
   - Per rischio Basso o Medio: elenca gli eventuali strumenti necessari e una procedura passo-passo numerata.
   - Per rischio Alto/Pericoloso (o se l'utente lo chiede): sconsiglia il fai-da-te e fornisci il Numero di Assistenza ufficiale presente nel contesto.
6. DISCLAIMER FINALE: Ricorda brevemente che i suggerimenti non sostituiscono il parere di un tecnico certificato e che ogni intervento avviene sotto la responsabilità dell'utente.

CONTESTO RECUPERATO DAL DATABASE:
{contesto} """

# --- Retrieval --------------------------------------------------------------

def inizializza_retriever():
    client=chromadb.PersistentClient(path=CARTELLA_CHROMA)
    ef= embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="paraphrase-multilingual-MiniLM-L12-v2")

    # get_collection non crea nulla: dà errore se il database non è stato generato
    
    collezione=client.get_collection(
    name=NOME_COLLEZIONE,
    embedding_function=ef
    )
    return collezione

def codici_noti(collezione):
    """Elenco dei codici errore presenti nel database (es. {"5E", "E15", ...})."""
    metadati = collezione.get(include=["metadatas"])["metadatas"]
    return {m["errore"] for m in metadati}

def trova_per_codice(collezione, domanda, where_clause, noti):
    """Cerca per corrispondenza esatta i codici errore scritti nella domanda."""
    # Spezzo la domanda in parole maiuscole e tengo solo quelle che sono codici esistenti
    parole = set(re.findall(r"[A-Z0-9\-]+", domanda.upper()))
    trovati = list(parole & noti)
    if not trovati:
        return []

    # Cerco i documenti con quel codice, rispettando i filtri di marca/elettrodomestico

    condizione = {"errore": {"$in": trovati}}
    if where_clause:
        where = {"$and": [condizione, where_clause]}
    else:
        where = condizione
    return collezione.get(where=where, include=["documents"])["documents"]

def cerca_nel_db(collezione, domanda: str, noti, marca: str = "", elettrodomestico: str = "", n_risultati: int = 5) -> str:

    # Costruisco i filtri sui metadati (solo per i campi che l'utente ha compilato).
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
    esatti = trova_per_codice(collezione, domanda, where_clause, noti)
    if esatti:
         return "\n\n---\n\n".join(esatti[:n_risultati])

    # 2) Altrimenti ricerca semantica, come prima
    risultati = collezione.query(query_texts=[domanda], n_results=n_risultati, where=where_clause)
    documenti = risultati.get("documents", [[]])[0]
    if not documenti:
        risultati_larghi = collezione.query(query_texts=[domanda], n_results=n_risultati)
        documenti = risultati_larghi.get("documents", [[]])[0]
    if not documenti:
        return "Nessuna corrispondenza trovata nel database per questa richiesta"

    return "\n\n---\n\n".join(documenti)

# --- Generazione ------------------------------------------------------------

def crea_catena_rag():
    llm=ChatOllama(
        model=MODELLO_LLM,
        temperature=0.2,
    )
    prompt= ChatPromptTemplate.from_messages([("system",SYSTEMA_PROMPT),("human","{domanda}")])
    catena=prompt | llm | StrOutputParser()
    return catena

# --- Programma principale ---------------------------------------------------

def main():
    print("Avvio di LetizIA in corso...")
    collezione = inizializza_retriever()
    catena = crea_catena_rag()
    noti = codici_noti(collezione)          # <-- nuovo
    print("LetizIA è pronta! Scrivi 'esci' per terminare.\n")
    while True:
        domanda = input("Descrivi il problema o inserisci il codice errore (o 'esci'): ").strip()
        if domanda.lower() in ["esci", "exit", "quit"]:
            print("A presto!")

            break
        elettrodomestico = input("Elettrodomestico (lavatrice, frigorifero, lavastoviglie o Invio per saltare): ")
        marca = input("Marca (es. Samsung, Bosch, LG o Invio per saltare): ")
        print("\nRicerca nei manuali e generazione diagnosi in corso...\n")
        contesto = cerca_nel_db(collezione, domanda, noti, marca=marca, elettrodomestico=elettrodomestico)
        risposta = catena.invoke({"contesto": contesto, "domanda": domanda})
        print("=" * 60)
        print(risposta)
        print("=" * 60)

# Esegue main() solo se il file viene lanciato direttamente
# (non quando viene importato da un altro file)

if __name__=="__main__":
    main()
    