from flask import Flask, jsonify, request, send_from_directory

from chatbot import (
    inizializza_retriever,
    estrai_metadati_noti,
    rileva_filtri_da_testo,
    rileva_lingua,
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


@app.get("/")
def home():
    # Serve la pagina dallo stesso server: pagina e API hanno lo stesso indirizzo
    return send_from_directory(app.root_path, "index.html")


@app.post("/api/chat")
def chat():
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
    lingua_risposta = rileva_lingua(testo_conversazione)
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
            "lingua_risposta": lingua_risposta,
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