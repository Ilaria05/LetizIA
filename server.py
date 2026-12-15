import threading
import time
from collections import defaultdict, deque

from flask import Flask, jsonify, request, send_from_directory

from chatbot import (
    inizializza_retriever,
    estrai_metadati_noti,
    rileva_filtri_da_testo,
    cerca_nel_db,
    crea_catena_rag,
)

app = Flask(__name__)

# Caricati una sola volta all'avvio del server, non a ogni richiesta
print("Caricamento di LetizIA...")
collezione = inizializza_retriever()
catena = crea_catena_rag()
mappa_codici, elettrodomestici_noti, marche_note = estrai_metadati_noti(collezione)
print("LetizIA è pronta!")


# --- Limite di messaggi per utente -----------------------------------------

LIMITE_MESSAGGI = 15     # messaggi consentiti a ogni utente...
FINESTRA_SECONDI = 60    # ...in questo intervallo di tempo

# {ip: coda con gli istanti degli ultimi messaggi}. Resta in memoria:
# si azzera quando il server viene riavviato.
_richieste = defaultdict(deque)
_lock = threading.Lock()  # Waitress usa più thread: serve per non confondere i conteggi


def ip_utente() -> str:
    """Indirizzo dell'utente. Dietro Cloudflare Tunnel tutte le richieste arrivano
    da 127.0.0.1, quindi l'IP vero si legge dall'header CF-Connecting-IP.
    L'header è creduto solo se la richiesta arriva dal PC stesso (cioè dal tunnel):
    da altri indirizzi potrebbe essere falsificato per aggirare il limite."""
    if request.remote_addr in ("127.0.0.1", "::1"):
        ip_cloudflare = request.headers.get("CF-Connecting-IP")
        if ip_cloudflare:
            return ip_cloudflare.strip()
    return request.remote_addr or "sconosciuto"


def secondi_di_attesa(ip: str) -> int:
    """Restituisce 0 se il messaggio è consentito (e lo conteggia),
    altrimenti i secondi che l'utente deve aspettare."""
    adesso = time.monotonic()
    with _lock:
        coda = _richieste[ip]

        # Elimina i messaggi più vecchi della finestra
        while coda and adesso - coda[0] > FINESTRA_SECONDI:
            coda.popleft()

        if len(coda) >= LIMITE_MESSAGGI:
            return int(FINESTRA_SECONDI - (adesso - coda[0])) + 1

        coda.append(adesso)

        # Ogni tanto elimina gli utenti inattivi, così la memoria non cresce all'infinito
        if len(_richieste) > 1000:
            inattivi = [
                k for k, v in _richieste.items()
                if not v or adesso - v[-1] > FINESTRA_SECONDI
            ]
            for k in inattivi:
                del _richieste[k]

        return 0


@app.get("/")
def home():
    # Serve la pagina dallo stesso server: pagina e API hanno lo stesso indirizzo
    return send_from_directory(app.root_path, "index.html")


@app.post("/api/chat")
def chat():
    # Limite di messaggi per utente. Rispondo con un normale "reply" (come per gli
    # altri errori) così index.html lo mostra come messaggio del bot.
    attesa = secondi_di_attesa(ip_utente())
    if attesa:
        return jsonify({
            "reply": f"Stai scrivendo troppo velocemente. Riprova tra {attesa} secondi."
        })

    dati = request.get_json(silent=True) or {}

    # Messaggio dell'utente (con limite di lunghezza)
    messaggio = str(dati.get("message", "")).strip()[:1000]
    if not messaggio:
        return jsonify({"reply": "Scrivi un messaggio per iniziare."}), 400

    # Cronologia inviata dal browser: il frontend usa who = "user" / "bot",
    # chatbot.py vuole "human" / "ai". Tengo solo gli ultimi 6 messaggi.
    cronologia = []
    for m in (dati.get("history") or [])[-6:]:
        if not isinstance(m, dict):
            continue
        testo = str(m.get("text", ""))[:2000]
        if not testo:
            continue
        ruolo = "human" if m.get("who") == "user" else "ai"
        cronologia.append((ruolo, testo))

    # Stessa logica del main() di chatbot.py
    messaggi_utente = [t for r, t in cronologia if r == "human"] + [messaggio]
    testo_conversazione = " ".join(messaggi_utente)

    elettrodomestico, marca = rileva_filtri_da_testo(
        testo_conversazione, elettrodomestici_noti, marche_note
    )
    query_ricerca = f"{elettrodomestico} {marca} {testo_conversazione}".strip()

    try:
        contesto = cerca_nel_db(
            collezione,
            query_ricerca,
            mappa_codici,
            marca=marca,
            elettrodomestico=elettrodomestico,
        )
        risposta = catena.invoke({
            "contesto": contesto,
            "cronologia": cronologia,
            "messaggio_completo": messaggio,
        })
    except Exception as e:
        # L'errore completo resta nel terminale del server
        print("[Errore]", e)
        return jsonify({
            "reply": "Non riesco a contattare il modello in questo momento. "
                     "Controlla che Ollama sia attivo e riprova."
        })

    return jsonify({"reply": risposta})


if __name__ == "__main__":
    # use_reloader=False evita che il modello venga caricato due volte
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)