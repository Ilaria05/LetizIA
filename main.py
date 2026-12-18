import os

# Il database Chroma (data/chroma) e index.html usano percorsi relativi:
# mi sposto nella cartella del progetto così funziona da qualsiasi posizione
# lo si lanci (doppio clic, altro terminale, ecc.).
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from waitress import serve

# L'import esegue il caricamento di Chroma e di Llama (una volta sola, all'avvio)
from server import app

HOST = "127.0.0.1"   # solo questo PC. Usa "0.0.0.0" per aprirlo ad altri dispositivi della rete
PORT = 5000 # in caso di sistema operativo MacOS cambiare il numero della porta a 5001
THREADS = 4          # richieste gestite in parallelo (Ollama le mette comunque in coda)

if __name__ == "__main__":
    print(f"LetizIA online su http://{HOST}:{PORT}  (CTRL+C per fermare)")
    serve(app, host=HOST, port=PORT, threads=THREADS)