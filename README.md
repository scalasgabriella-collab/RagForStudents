# RAG sui propri PDF con Google Colab

Demo didattica di un sistema **RAG** (*Retrieval-Augmented Generation*): si caricano dei PDF, si costruisce un indice di ricerca semantica e si fanno domande a un modello linguistico, che risponde usando solo i passaggi trovati e cita file e pagina.

| Componente | Scelta |
|---|---|
| Ambiente | Google Colab |
| Estrazione del testo | `pypdf` |
| Embedding | [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3) (multilingue, 1024 dimensioni, gira su Colab) |
| Indice vettoriale | FAISS (`IndexFlatIP`, vettori normalizzati: prodotto scalare = coseno) |
| Generazione | Google Gemini, tramite l'interfaccia compatibile con OpenAI |
| Interfaccia | Gradio (facoltativa) |

## Come funziona

```
PDF → testo → chunk → embedding (vettori) → indice FAISS           (indicizzazione, una volta)
domanda → embedding → passaggi più simili → prompt → Gemini        (interrogazione, a ogni domanda)
```

Il notebook offre due modi di rispondere:

- **`ask(domanda)`** – ricerca fissa: una sola ricerca, poi la risposta. Veloce, economica, prevedibile.
- **`agente(domanda)`** – il modello riceve la ricerca come strumento e decide da solo quando e con quali parole cercare (anche più volte). Utile per domande che richiedono ricerche diverse; costa più chiamate.

## File del repository

| File | Contenuto |
|---|---|
| `RAG_demo_colab.ipynb` | Notebook principale: FAISS su Drive, Gemini, agente e interfaccia Gradio |
| `RAG_demo_colab_didattico.ipynb` | Stessa pipeline, con spiegazioni e commenti pensati per gli studenti |
| `RAG_demo_colab_chroma.ipynb` | Variante con Chroma al posto di FAISS (salva su Drive la cartella del database) |
| `LICENSE` | Licenza CC0 |

## Requisiti

- Un account Google (Colab e Google Drive).
- Una chiave API di Google Gemini, creata in [Google AI Studio](https://aistudio.google.com).
- Facoltativo: un token Hugging Face (`HF_TOKEN`). Il modello bge-m3 è pubblico e si scarica anche senza.

## Preparazione

1. Apri il notebook in Colab (*File → Carica notebook*, oppure apri il file direttamente da GitHub).
2. Nei **Secrets** di Colab (icona a forma di chiave, a sinistra) crea il segreto `GEMINI_API_KEY` con la tua chiave e attiva **Accesso da notebook**.
3. Facoltativo: per un'esecuzione più veloce dell'embedding scegli una GPU (*Runtime → Cambia tipo di runtime → T4 GPU*).

> Non scrivere mai la chiave dentro il notebook e non caricarla su GitHub.

## Ordine di esecuzione

### Prima volta

| Cella | Che cosa fa |
|---|---|
| 1. Installazione | Installa `sentence-transformers`, `faiss-cpu`, `openai`, `pypdf` |
| 2. Carica i PDF | Apre la finestra di selezione ed estrae il testo pagina per pagina |
| 3. Chunking | Divide il testo in blocchi (`CHUNK_WORDS`, `OVERLAP`) |
| 4. Embedding e indice | Calcola i vettori con bge-m3 e costruisce l'indice FAISS (fase lenta) |
| 4b. Salvataggio | Salva `indice.faiss` e `chunks.pkl` su Google Drive, in `MyDrive/rag_demo` |
| 5. Ricerca | Definisce `retrieve()` |
| 6. Generazione | Configura Gemini e definisce `ask()` |
| Agente (facoltativa) | Definisce lo strumento `cerca_appunti` e `agente()` |
| Interfaccia (facoltativa) | Avvia la pagina Gradio |
| 7. Prova | Lancia `ask(...)` oppure `agente(...)` |

### Nuova sessione (indice già salvato)

L'embedding non va rifatto. Ordine:

**1 → ricarica da Drive → 5 → 6 → agente → interfaccia → prova**

Si saltano le celle 2, 3, 4 e 4b. La cella di ricarica rilegge `indice.faiss` e `chunks.pkl` da Drive e carica di nuovo bge-m3, che serve per codificare le domande.

> I due file vanno sempre tenuti **insieme**. `indice.faiss` contiene solo i vettori, `chunks.pkl` contiene i testi nello stesso ordine. Se non corrispondono, le risposte saranno sbagliate senza alcun errore. Se rifai l'embedding, sostituisci entrambi.

## Parametri

| Parametro | Cosa fa | Dove | Rifare l'embedding? |
|---|---|---|---|
| `CHUNK_WORDS` | Dimensione dei blocchi, in parole | cella 3 | sì |
| `OVERLAP` | Parole ripetute tra blocchi consecutivi | cella 3 | sì |
| `k` | Quanti passaggi recuperare (top-k) | `ask(..., k=4)` | no |
| soglia di somiglianza | Scarta i passaggi poco simili | `retrieve` | no |
| `temperature` | Fedeltà (valori bassi) o creatività (alti) della risposta | cella 6 | no |
| `max_passi` | Numero massimo di passi dell'agente | `agente(..., max_passi=6)` | no |

Come regola pratica: per risposte fedeli ai testi tieni `temperature` tra 0 e 0,3 e `k` tra 4 e 8. Per risposte più ampie alza `k`, abbassa la soglia e chiedi nel prompt di coprire tutti gli aspetti della domanda.

## Interfaccia con Gradio

La cella Gradio mostra una pagina con una casella di testo per la domanda, la scelta tra ricerca fissa e agente e due cursori. Si apre in una nuova finestra del browser; se il browser blocca i popup, consenti i popup per `colab.research.google.com` oppure clicca sul link che Colab mostra.

- Con `share=True` Gradio crea un link pubblico temporaneo: chiunque lo abbia usa **la tua** chiave Gemini e la tua quota.
- A fine uso chiudi la pagina con `demo.close()`, per liberare la porta.

## Problemi comuni

| Messaggio | Significato e rimedio |
|---|---|
| `429 ... quota` / `RESOURCE_EXHAUSTED` | Hai esaurito la quota del piano gratuito (per richieste al minuto o al giorno, per modello). Aspetta il ripristino, oppure usa un altro modello. Ricorda che l'agente fa più chiamate per ogni domanda. |
| `503 ... high demand` | Il modello è sovraccarico. Riprova dopo qualche secondo, o passa a un altro modello. |
| `model not found` / `404` | Il nome del modello non esiste più. Elenca quelli disponibili con `client.models.list()` e copia un nome valido. |
| `Raggiunto il numero massimo di passi` | L'agente ha cercato troppe volte senza rispondere. Aumenta `max_passi` e riserva l'ultimo passo alla risposta, senza strumenti. |
| `NameError: name 'index' is not defined` | Hai saltato la cella di ricarica (o l'embedding). Eseguila prima delle celle di ricerca. |
| Porta occupata | Chiudi la pagina precedente con `demo.close()` e rilancia la cella. |
| «Nessun testo estratto» | I PDF sono scansioni: serve l'OCR prima dell'estrazione. |

I nomi dei modelli Gemini cambiano spesso: controlla quello valido per la tua chiave prima di partire.

## Limiti

- Il chunking per parole è semplice: un blocco può cominciare a metà frase.
- La ricerca è solo semantica: codici, sigle e numeri esatti possono non essere trovati. Per questo caso servono la ricerca ibrida (parole chiave + embedding) e il reranking.
- Con il piano gratuito di Gemini le richieste giornaliere sono limitate.
- Le citazioni di file e pagina sono un aiuto alla verifica, non una garanzia: controlla i passaggi.

## Cosa non caricare su GitHub

- Le **chiavi** e i token (usa sempre i Secrets di Colab).
- I **PDF** e l'indice (`indice.faiss`, `chunks.pkl`): possono contenere materiale protetto da copyright o personale.

Esempio di `.gitignore`:

```
*.pdf
*.faiss
*.pkl
.env
```

## Licenza

CC0 1.0 (dominio pubblico), vedi `LICENSE`. I PDF che usi restano soggetti ai diritti dei rispettivi autori.
