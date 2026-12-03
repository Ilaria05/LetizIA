import json
import os
import chromadb
from chromadb.utils import embedding_functions


CARTELLA_JSON = "data/json"        # JSON generati da conversione_in_json.py
CARTELLA_CHROMA = "data/chroma"      # cartella dove Chroma salva il database
NOME_COLLEZIONE = "errori_elettrodomestici"

#Trasforma un record JSON nel testo che Chroma indicizza.
#Questo testo viene convertito in embedding (per la ricerca semantica)
#e viene anche restituito al chatbot come contesto per Llama.

def costruisci_testo_documento(record: dict) -> str:
    
    descrizione = " ".join(record.get("descrizione", []))
    passaggi = "\n".join(
        f"{i + 1}. {step}"
        for i, step in enumerate(record.get("soluzione_step", []))
    )
    return (
        f"Elettrodomestico: {record.get('elettrodomestico', '')}\n"
        f"Marca: {record.get('marca', '')}\n"
        f"Codice Errore: {record.get('errore', '')}\n"
        f"Descrizione: {descrizione}\n"
        f"Soluzione step-by-step:\n{passaggi}\n"
        f"Numero Assistenza: {record.get('numero_assistenza', '')}\n"
    )


def main():
    # Database persistente su disco: i dati restano anche dopo la chiusura
    client = chromadb.PersistentClient(path=CARTELLA_CHROMA)

    # Modello multilingua: capisce l'italiano (il default di Chroma è inglese)
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="paraphrase-multilingual-MiniLM-L12-v2"
    )

    # Ricreo la collezione da zero a ogni esecuzione, così non ci sono duplicati
    try:
        client.delete_collection(name=NOME_COLLEZIONE)
    except Exception:
        pass  # la collezione non esiste ancora: va bene

    collezione = client.create_collection(
        name=NOME_COLLEZIONE,
        embedding_function=ef,
    )

    # Liste parallele: l'elemento i di ciascuna descrive lo stesso errore
    documenti = []   # testo da cercare
    metadati = []    # info per filtrare (marca, elettrodomestico, ...)
    ids = []         # identificativi univoci
    contatore = 0

    # Leggo tutti i file JSON nella cartella, in ordine alfabetico
    for nome_file in sorted(os.listdir(CARTELLA_JSON)):
        if not nome_file.endswith(".json"):
            continue  # salto i file che non sono JSON

        percorso = os.path.join(CARTELLA_JSON, nome_file)
        with open(percorso, "r", encoding="utf-8") as f:
            dati = json.load(f)

        # Ogni record del JSON diventa un elemento della collezione
        for record in dati:
            contatore += 1
            documenti.append(costruisci_testo_documento(record))
            metadati.append({
                "elettrodomestico": record.get("elettrodomestico", "").lower(),
                "marca": record.get("marca", "").lower(),
                "errore": record.get("errore", "").upper(),
                "numero_assistenza": str(record.get("numero_assistenza", "")),
            })
            ids.append(f"err_{contatore}")

    if not documenti:
        print(f"Attenzione: nessun dato trovato in {CARTELLA_JSON}")
        return

    # Inserimento in Chroma: gli embedding vengono calcolati automaticamente
    collezione.add(documents=documenti, metadatas=metadati, ids=ids)

    print(f"Indicizzazione completata! Inseriti {len(documenti)} errori in '{CARTELLA_CHROMA}'.")


if __name__ == "__main__":
    main()