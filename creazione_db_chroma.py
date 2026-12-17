import json
import os 
import chromadb
from chromadb.utils import embedding_functions

CARTELLA_JSON = "data/json" #cartella di partenza dove si trovano i 3 file JSON
CARTELLA_CHROMA = "data/chroma" # cartella su disco doe Chroma DB salva in modo permanente il database
NOME_COLLEZIONE = "errori_elettrodomestici" #nome della "tabella interna a ChromaDB che conterrà tutti gli errori"

def costruisci_testo_documento(record:dict) -> str:
    descerizione = " ".join(record.get("descrizione", [])) #unisce le frasi della lista 'descrizione' separandole con uno spazio
    passaggi = "\n" .join(
        f"{i+1}.{step}" for i, step in enumerate(record.get("soluzione", []))
    )
    return (
        f"Elettrodomestico: {record.get('elettrodomestico', '')}\n"
        f"Marca: {record.get('marca', '')}\n"
        f"Errore: {record.get('errore', '')}\n"
        f"Descrizione: {descerizione}\n"
        f"Soluzione: \n{passaggi}\n"
        f"Numero Assistenza: {record.get('numero_assistenza', '')}\n"
    )

def main():
    client = chromadb.PersistentClient(path=CARTELLA_CHROMA)
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="paraphrase-multilingual-MiniLM-L12-v2"
    )

    try:
        client.delete_collection(name=NOME_COLLEZIONE)
    except Exception:
        pass

    collezione =client.create_collection(
        name=NOME_COLLEZIONE,
        embedding_function=ef,
    )

    documenti = []
    metadati = []
    ids = []
    contatore = 0

    for nome_file in sorted(os.listdir(CARTELLA_JSON)):
        if not nome_file.endswith(".json"):
            continue
        percorso = os.path.join(CARTELLA_JSON, nome_file)
        with open(percorso, "r", encoding="utf-8") as f:
            dati = json.load(f)
        for record in dati:
            contatore +=1
            testo = costruisci_testo_documento(record)

            documenti.append(testo)
            metadati.append({
                "elettrodomestico": record.get("elettrodomestico", "").lower(),
                "marca": record.get("marca", "").lower(),
                "errore": record.get("errore", "").upper(),
                "numero_assistenza": record.get("numero_assistenza", ""),
            })
            ids.append(f"err_{contatore}")
    if not documenti:
        print(f"Attenzione: nessun dato trovato in {CARTELLA_JSON}")
        return
    collezione.add(
        documents=documenti,
        metadatas=metadati,
        ids=ids,
    )
    print(f"Indicizzazione completata! Inseriti {len(documenti)} errori in '{CARTELLA_CHROMA}',")
if __name__ == "__main__":
    main()