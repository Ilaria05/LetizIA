import json
import os
import re
import pandas as pd

CARTELLA_EXCEL = "data/excel"
CARTELLA_JSON = "data/json"

os.makedirs(CARTELLA_JSON, exist_ok=True)

# Funzione per pulire il testo rimuovendo spazi bianchi e gestendo valori NaN

def pulisci_testo(valore):
    if pd.isna(valore):
        return ""
    return str(valore).strip()


#Uniforma i dati del numero verde Samsung

def normalizza_assistenza(valore):
    val=pulisci_testo(valore)
    if "800-SAMSUNG" in val.upper():
        return "800-SAMSUNG (800 726 7864)"
    return val

#Trasforma le frasi separate dal simbolo '|' in un elenco ordinato

def dividi_pipe(testo):
    if not testo:
        return []
    return [parte.strip() for parte in testo.split('|') if parte.strip()]

#Legge il foglio chiamato "Errori"dal file Excel e lo carica in una tabella

def processa_excel(percorso_excel):
    df= pd.read_excel(percorso_excel, sheet_name="Errori")
    df.columns=[c.strip().lower() for c in df.columns]
    lista_errori=[]
    for _, riga in df.iterrows():
        lista_errori.append({
            "elettrodomestico":pulisci_testo(riga.get("elettrodomestico")),
            "marca":pulisci_testo(riga.get("marca")),
            "errore":pulisci_testo(riga.get("errore")),
            "descrizione": dividi_pipe(pulisci_testo(riga.get("descrizione dell'errore"))),
            "soluzione":dividi_pipe(pulisci_testo(riga.get("soluzione"))),
            "numero_assistenza":normalizza_assistenza(riga.get("numero assistenza")),
        })

    #Conversione in JSON
    
    nome_base = os.path.splitext(os.path.basename(percorso_excel))[0].lower()
    nome_file = re.sub(r"[^a-z0-9_\-]", "_", nome_base) + ".json"
    percorso_output= os.path.join(CARTELLA_JSON, nome_file)

    with open(percorso_output,"w",encoding="utf-8") as f:
        json.dump(lista_errori, f, ensure_ascii=False, indent=2)

    print(f"Creato {percorso_output} con {len(lista_errori)} errori!")

#Crea una lista con  tutti i file Excel nella cartella 'data/excel' che finiscono con '.xlsx'(ignorando file temporanei '~$')

def main():
    files=[f
           for f in os.listdir(CARTELLA_EXCEL)
           if f.endswith(".xlsx") and not f.startswith("~$")
           ]
    if not files:
        print("Attenzione: nessun file Excel trovato in {CARTELLA_EXCEL}")
        return 

    for file in files:
        processa_excel(os.path.join(CARTELLA_EXCEL, file))


if __name__=="__main__":
    main()