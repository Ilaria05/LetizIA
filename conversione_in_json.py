import json
import os
import re
import pandas as pd 

CARTELLA_EXCEL = "data/excel"
CARTELLA_JSON = "data/json"
os.makedirs(CARTELLA_JSON, exist_ok=True)

def pulisci_testo (valore):#rimuove spazi inutili e gestisce eventali celle vuote
    if pd.isna(valore):
        return ""
    return str(valore).strip()

def normalizza_assistenza (valore): #uniforma i due formati del numero verde Samsung
    val = pulisci_testo(valore) #Pulisce il testo rimuovendo spazi bianchi e gestendo valori NaN    
    if "800-SAMSUNG" in val.upper():#Controlla se il testo contiene la stringa "800-SAMSUNG" (ignorando maiuscole/minuscole)
        return "800-SAMSUNG(800-7267864)"#Restituisce sempre lo syesso formato standard per Samsung
    return val #Per le altre marche, restituisce il numero così com'è, senza modifiche.

def dividi_pipe (testo): #trasforma le frasi separate dal simbolo "|" in un elemento ordinato
    if not testo: #se il testo è vuoto...
        return [] #...restituisce una lista vuota
    return [parte.strip()for parte in testo.split("|") if parte.strip()]

def processa_excel (percorso_excel): 
    df = pd.read_excel(percorso_excel, sheet_name="Errori") #legge il foglio chiamato 'Errori' dal file Excel indicato e lo carica in una tabella (DataFrame)
    df.columns = [c.strip().lower() for c in df.columns]
    
    lista_errori = [] #crea una lista vuota che conterrà tutti gli errori del file excel
    for _, riga in df.iterrows(): #scorre il file excel riga per riga # type: ignore
        lista_errori.append({
            "elettrodomestico": pulisci_testo(riga.get("elettrodomestico")), #estrae e pulische la categoria
            "marca": pulisci_testo(riga.get("marca")), #estrae e pulisce la marca
            "errore": pulisci_testo(riga.get("errore")), #estrae e pulisce l'errore
            "descrizione": dividi_pipe (#trasforma la descrizione in una lista di frasi separate
            pulisci_testo(riga.get("descrizione dell'errore")) #legge e pulisce la colonna 'descrizione dell'errore'
            ),
            "soluzione": dividi_pipe( #trasforma i passaggi della soluzione in una lista ordinata
            pulisci_testo(riga.get("soluzione")) 
             ),
            "numero_assistenza": normalizza_assistenza( #uniforma il numero verde del produttore
            riga.get("numero dell'assistenza")
             ),
    })
    prima_categoria = lista_errori[0]["elettrodomestico"].split()[0].lower() #prede la prima parola del primo elettrodomestico in minuscolo per dare il nome al file (es.frigorifero)
    nome_file = re.sub(r"[^a-z0-9_/-]","_", prima_categoria) + ".json" #sostituisce eventuali caratteri non validi con "_" e aggiunge l'estensione .json
    percorso_output = os.path.join(CARTELLA_JSON, nome_file)#unisce il percorso della cartella di destinazione con il nome del file (Es. 'data/json/frigorifero.json')

    with open(percorso_output, "w", encoding="utf-8") as f: #apre (o crea) il file json in modalità scrittura ('w'w)usando la codifica UTF-8 per mantenere gli accenti italiani
        json.dump(lista_errori, f, ensure_ascii=False, indent=2)#scrive la lista di errori nel file JSON formattandola con indentazione di 2 spazi e caratteri accentati leggibili
    print(f"Creato{percorso_output} con {len(lista_errori)} errori!")

def main():
    files =  [ f
        for f in os.listdir(CARTELLA_EXCEL)
        if f.endswith(".xlsx") and not f.startswith("~$")
    ]
    if not files:
            print(f"Attenzione_ nessun file .xlsx trovato in {CARTELLA_EXCEL}")
            return
    for file in files:
        processa_excel(os.path.join(CARTELLA_EXCEL, file))


if __name__== "__main__":
    main()
   

