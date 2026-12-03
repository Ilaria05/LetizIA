import chromadb
from chromadb.utils import embedding_functions
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

CARTELLA_CHROMA = "data/chroma"
NOME_COLLEZIONE = "errori_elettrodomestici"
MODELLO_LLM = "llama3.1:8b" #nome modello installato su Ollama

SYSTEM_PROMPT = """Sei LetizIA, un assistente virtuale esperto nella diagnosi e riparazione di questi elettrodomestici: lavatrici, frigoriferi, lavastoviglie.
Rispondi nella stessa lingua usata dall'utente (italiano o inglese).

REGOLE OBBLIGATORIE DA SEGUIRE IN OGNI RISPOSTA:
1. USA SOLO IL CONTESTO FORNITO E NON INVENTARE PER ALCUN MOTIVO: Basati esclusivamente sulle schede tecniche recuperate dal database qui sotto. Se nel contesto non ci sono informazioni sufficienti per il modello o l'errore richiesto, dichiaralo esplicitamente senza MAI inventare codici o procedure.
2. INPUT AMBIGUO: Se l'utente non ha specificato almeno l'elettrodomestico e il sintomo/codice in modo chiaro, fai 1 o 2 domande mirate per restringere il campo degli elettrodomestici da prendere in considerazione. Prima di dare una soluzione definitiva, accertati di avere i dati necessari e che questi abbiano corrispondenza con il database.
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
{contesto}
"""

def inizializza_retriever():
    client = chromadb.PersistentClient(path=CARTELLA_CHROMA)
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="paraphrase-multilingual-MiniLM-L12-v2"
    )
    collezione = client.get_collection(
        name = NOME_COLLEZIONE,
        embedding_function=ef,
    )
    return collezione

def cerca_nel_db(collezione, domanda:str, marca:str = "", elettrodomestico:str = "", n_risultati:int = 3) ->str:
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
    risultati = collezione.query(
        query_texts=[domanda],
        n_results=n_risultati,
        where=where_clause,
    )
    documenti = risultati.get("documents", [[]])[0]
    if not documenti:
        risultati_larghi = collezione.query(query_texts=[domanda], n_results=n_risultati)
        documenti = risultati_larghi.get("documents",[[]])[0]
    if not documenti:
        return "Nessuna corrispondenza trovata nel database per questa richiesta."
    return "\n\n---\n\n".join(documenti)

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

def main ():
    print("Avvio di LetizIA in corso...")
    collezione = inizializza_retriever()
    catena = crea_catena_rag()
    cronologia = []
    print("LetizIA è pronta! Scrivi 'esci' per terminare.\n")

    elettrodomestico = input ("Elettrodomestico (es. lavatrice, frigorifero, lavastoviglie o Invio per saltare)")
    marca = input ("Marca (Es. Samsung, Bosch, LG o Invio per saltare)")


    dettagli=[]
    if elettrodomestico:
        dettagli.append(f"Elettrodomestico: {elettrodomestico}")
    if marca:
        dettagli.append(f"Marca: {marca}")
    intestazione = " | ". join(dettagli)

    while True:
        domanda = input("\nDescrivi il problema o inserisci il codice errore: ").strip()
        if domanda.lower() in ["esci", "exit", "quit"]:
            print("A presto!")
            break
        if not domanda:
            continue
        messaggio_completo = f"[{intestazione}] {domanda}" if intestazione else domanda
        query_ricerca = f"{elettrodomestico} {marca} {domanda}".strip()
        contesto = cerca_nel_db(collezione, query_ricerca, marca = marca, elettrodomestico = elettrodomestico)
            
        print("\nRicerca nei manuali e generazione diagnosi in corso...\n")
        risposta = catena.invoke ({
            "contesto": contesto, 
            "cronologia":cronologia,
            "messaggio_completo":messaggio_completo,
        })
        cronologia.append(("human", messaggio_completo))
        cronologia.append(("ai", risposta))

        print("="* 60)
        print(risposta)
        print("="*60+"\n")

if __name__ == "__main__":
    main()
