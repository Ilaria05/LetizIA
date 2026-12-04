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

SYSTEM_PROMPT = """Sei LetizIA, un assistente virtuale esperto nella diagnosi e riparazione di questi elettrodomestici: lavatrici, frigoriferi, lavastoviglie.
Rispondi nella stessa lingua usata dall'utente (italiano o inglese).

REGOLE OBBLIGATORIE DA SEGUIRE IN OGNI RISPOSTA:
1. USA SOLO IL CONTESTO FORNITO E NON INVENTARE INFORMAZIONI PER ALCUN MOTIVO: Basati esclusivamente sulle schede tecniche recuperate dal database qui sotto. Se nel contesto non ci sono informazioni sufficienti per il modello o l'errore richiesto, dichiaralo esplicitamente senza MAI inventare codici o procedure.
2. INPUT AMBIGUO: Se l'utente non ha specificato almeno l'elettrodomestico e il sintomo/codice in modo chiaro, fai 1 o 2 domande mirate per restringere il campo degli elettrodomestici da prendere in considerazione. Prima di dare una soluzione definitiva accertati di avere i dati necessari e che questi abbiano corrispondenza con il database.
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

SINONIMI_ELETTRODOMESTICI = {
    "lavatrici": "lavatrice",
    "frigoriferi": "frigorifero",
    "frigo": "frigorifero",
    "lavastoviglie": "lavastoviglie",
}

# --- Retrieval --------------------------------------------------------------


def inizializza_retriever():
    client = chromadb.PersistentClient(path=CARTELLA_CHROMA)
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="paraphrase-multilingual-MiniLM-L12-v2"
    )

    collezione = client.get_collection(
        name=NOME_COLLEZIONE,
        embedding_function=ef,
    )
    return collezione


def estrai_metadati_noti(collezione):
    """Estrae e normalizza codici errore, elettrodomestici e marche dal database."""
    metadati = collezione.get(include=["metadatas"]).get("metadatas") or []
    codici = {
        str(m["errore"]).strip().upper()
        for m in metadati
        if m and m.get("errore") and str(m["errore"]).strip()
    }
    elettrodomestici = {
        str(m["elettrodomestico"]).strip().lower()
        for m in metadati
        if m and m.get("elettrodomestico") and str(m["elettrodomestico"]).strip()
    }
    marche = {
        str(m["marca"]).strip().lower()
        for m in metadati
        if m and m.get("marca") and str(m["marca"]).strip()
    }
    return codici, elettrodomestici, marche


def rileva_filtri_da_testo(testo: str, elettrodomestici_noti: set, marche_note: set):
    """Riconosce automaticamente elettrodomestico e marca nel testo."""
    testo_lower = testo.lower()

    elettrodomestico_trovato = ""
    for parola, canonico in SINONIMI_ELETTRODOMESTICI.items():
        if re.search(rf"\b{re.escape(parola)}\b", testo_lower) and canonico in elettrodomestici_noti:
            elettrodomestico_trovato = canonico
            break

    if not elettrodomestico_trovato:
        for el in sorted(elettrodomestici_noti, key=len, reverse=True):
            if el and re.search(rf"\b{re.escape(el)}\b", testo_lower):
                elettrodomestico_trovato = el
                break

    marca_trovata = ""
    for m in sorted(marche_note, key=len, reverse=True):
        if m and re.search(rf"\b{re.escape(m)}\b", testo_lower):
            marca_trovata = m
            break

    return elettrodomestico_trovato, marca_trovata


def rileva_filtri_conversazione(ultima_domanda: str, messaggi_utente: list, elettrodomestici_noti: set, marche_note: set):
    """Prioritizza l'ultima domanda per i filtri, completando con i messaggi precedenti se mancanti."""
    el_ultimo, marca_ultima = rileva_filtri_da_testo(ultima_domanda, elettrodomestici_noti, marche_note)

    if el_ultimo and marca_ultima:
        return el_ultimo, marca_ultima

    # Scorre all'indietro i messaggi precedenti per recuperare eventuali filtri non ripetuti
    el_storico, marca_storica = "", ""
    for msg in reversed(messaggi_utente[:-1]):
        el_tmp, marca_tmp = rileva_filtri_da_testo(msg, elettrodomestici_noti, marche_note)
        if not el_storico and el_tmp:
            el_storico = el_tmp
        if not marca_storica and marca_tmp:
            marca_storica = marca_tmp
        if el_storico and marca_storica:
            break

    return el_ultimo or el_storico, marca_ultima or marca_storica


def estrai_codici(testo: str, noti: set):
    """Estrae dal testo i codici errore presenti in `noti` in modo deterministico."""
    if not noti:
        return []

    t_upper = testo.upper()
    trovati = set()

    # Ordina i codici noti per lunghezza decrescente così codici composti (es. "E15-1")
    # vengono verificati prima di eventuali sottostringhe ("E15")
    for codice in sorted(noti, key=len, reverse=True):
        pattern = rf"(?<![A-Z0-9]){re.escape(codice)}(?![A-Z0-9])"
        if not re.search(pattern, t_upper):
            continue

        # 1) Preceduto da parola chiave "errore" / "codice" / "error" / "code"
        if re.search(rf"(?:ERRORE|CODICE|ERROR|CODE)\s*[:\-]?\s*{pattern}", t_upper):
            trovati.add(codice)
            continue

        # 2) Contiene almeno una cifra (es. 4C, E15, 5E)
        if any(c.isdigit() for c in codice):
            trovati.add(codice)
            continue

        # 3) Codice di sole lettere scritto in maiuscolo nel testo originale
        if re.search(rf"(?<![A-Za-z0-9]){re.escape(codice)}(?![A-Za-z0-9])", testo):
            trovati.add(codice)

    return sorted(trovati)


def costruisci_where(elettrodomestico: str = "", marca: str = ""):
    filtri = []
    if elettrodomestico and elettrodomestico.strip():
        filtri.append({"elettrodomestico": elettrodomestico.strip().lower()})
    if marca and marca.strip():
        filtri.append({"marca": marca.strip().lower()})

    if len(filtri) == 1:
        return filtri[0]
    if len(filtri) > 1:
        return {"$and": filtri}
    return None


def _query_codici(collezione, codici: list, where_clause=None):
    condizione = {"errore": {"$in": codici}}
    where = {"$and": [condizione, where_clause]} if where_clause else condizione
    risultato = collezione.get(where=where, include=["documents", "metadatas"])
    documenti = risultato.get("documents") or []
    metadati = risultato.get("metadatas") or []
    return documenti, metadati


def trova_per_codice(collezione, testo_ricerca: str, where_clause, noti: set):
    """Cerca i codici errore nel DB, con fallback senza filtri se la query filtrata è vuota."""
    trovati = estrai_codici(testo_ricerca, noti)
    if not trovati:
        return [], [], False

    documenti, metadati = _query_codici(collezione, trovati, where_clause)
    if documenti:
        return documenti, metadati, False

    # Fallback: se con i filtri non trova nulla, prova sul solo codice errore
    if where_clause:
        doc_fallback, meta_fallback = _query_codici(collezione, trovati, None)
        if doc_fallback:
            return doc_fallback, meta_fallback, True

    return [], [], False


def cerca_nel_db(
    collezione,
    testo_ricerca: str,
    noti: set,
    marca: str = "",
    elettrodomestico: str = "",
    n_risultati: int = 5,
) -> str:
    where_clause = costruisci_where(elettrodomestico=elettrodomestico, marca=marca)

    # 1) Ricerca esatta per codice errore
    esatti, meta_esatti, usato_fallback = trova_per_codice(collezione, testo_ricerca, where_clause, noti)
    if esatti:
        testo = "\n\n---\n\n".join(esatti[:n_risultati])
        note = []

        if usato_fallback:
            note.append(
                "NOTA: il codice errore è stato trovato nel database, ma con marca o "
                "elettrodomestico diversi da quelli filtrati. Verifica bene la corrispondenza "
                "prima di proporre la procedura."
            )

        marche_trovate = {
            str(m.get("marca", "")).strip().lower()
            for m in meta_esatti
            if m and m.get("marca")
        }
        if not marca.strip() and len(marche_trovate) > 1:
            note.append(
                "NOTA: questo codice errore esiste per più marche ("
                + ", ".join(sorted(marche_trovate))
                + "). Prima di dare la soluzione chiedi all'utente la marca "
                "del suo elettrodomestico."
            )

        if note:
            testo = "\n".join(note) + "\n\n" + testo
        return testo

    # 2) Ricerca semantica sui sintomi / testo
    risultati = collezione.query(
        query_texts=[testo_ricerca],
        n_results=n_risultati,
        where=where_clause,
    )
    documenti_lista = risultati.get("documents") or [[]]
    documenti = documenti_lista[0] if documenti_lista else []

    if not documenti:
        if where_clause:
            return "Nessuna corrispondenza trovata nel database per questa marca e questo elettrodomestico."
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
        ("human", "{domanda}"),
    ])
    catena = prompt | llm | StrOutputParser()
    return catena


# --- Programma principale ---------------------------------------------------


def main():
    print("Avvio di LetizIA in corso...")
    collezione = inizializza_retriever()
    catena = crea_catena_rag()
    noti, elettrodomestici_noti, marche_note = estrai_metadati_noti(collezione)
    cronologia = []

    print("\n" + "=" * 60)
    print("LetizIA: Ciao, come posso aiutarti?")
    print("(Scrivi 'esci' quando vuoi terminare la conversazione)")
    print("=" * 60)

    while True:
        domanda = input("\nTu: ").strip()
        if domanda.lower() in ["esci", "exit", "quit"]:
            print("\nLetizIA: A presto!")
            break
        if not domanda:
            continue

        messaggi_utente = [msg for ruolo, msg in cronologia if ruolo == "human"] + [domanda]
        # Per la ricerca semantica usiamo l'ultima domanda (o gli ultimi 2 messaggi)
        # per non inquinare la query con errori o prodotti di turni precedenti
        testo_ricerca = domanda
        if len(messaggi_utente) > 1 and not estrai_codici(domanda, noti):
            testo_ricerca = f"{messaggi_utente[-2]} {domanda}"

        elettrodomestico, marca = rileva_filtri_conversazione(
            domanda, messaggi_utente, elettrodomestici_noti, marche_note
        )

        contesto = cerca_nel_db(
            collezione,
            testo_ricerca,
            noti,
            marca=marca,
            elettrodomestico=elettrodomestico,
        )

        print("\nLetizIA sta pensando...\n")
        risposta = catena.invoke({
            "contesto": contesto,
            "cronologia": cronologia,
            "domanda": domanda,
        })

        cronologia.append(("human", domanda))
        cronologia.append(("ai", risposta))

        print("=" * 60)
        print(f"LetizIA:\n{risposta}")
        print("=" * 60)


if __name__ == "__main__":
    main()