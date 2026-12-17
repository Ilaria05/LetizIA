import os

# imposta la cartella di lavoro corrente sulla stessa cartella 
# in cui si trova lo script in esecuzione, indipendentemente da dove lo lancio
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# avvia il server in ascolto sulle richieste HTTP
from waitress import serve

# L'import esegue il caricamento di Chroma e di Llama (una volta sola, all'avvio)
from server import app

# parametri per avviare waitress
HOST = "127.0.0.1"   
PORT = 5000
THREADS = 4          # richieste gestite in parallelo (Ollama le mette comunque in coda)

# esegue lo script solo se viene lanciato il main
if __name__ == "__main__":
    print(f"LetizIA online su http://{HOST}:{PORT}  (CTRL+C per fermare)")
    serve(app, host=HOST, port=PORT, threads=THREADS)