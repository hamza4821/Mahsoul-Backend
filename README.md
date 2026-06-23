# Mahsoul AI Agriculture Platform — Backend

Production FastAPI backend for an AI agricultural assistant focused on tomato
farming. It provides three capabilities:

1. **Disease prediction** — image classification of tomato leaf diseases (TensorFlow model).
2. **RAG knowledge base** — bilingual (Arabic/English) Q&A grounded in a tomato
   knowledge PDF, using BGE-M3 embeddings + Qdrant + OpenAI `gpt-4o-mini`.
3. **AI farm assistant** — conversational chat endpoint.

---

## 📦 For the DevOps Engineer — READ THIS FIRST

This repository contains **code only**. Several large/secret files are **intentionally
excluded** from git (see [`.gitignore`](.gitignore)). You must obtain these
**separately from the project owner** and place them on the server before the app will run:

| File you must obtain | Place it at | Purpose | Size |
|---|---|---|---|
| `mahsoul_production_model.h5` | `app/models/ml/mahsoul_production_model.h5` | Disease-prediction model weights | ~110 MB |
| `class_indices.json` | `app/models/ml/class_indices.json` | Class label map for the model | tiny |
| `tomato_knowledge.snapshot` | (uploaded to Qdrant — see step 5) | Vector DB backup | ~4 MB |
| `tomato_knowledge.pdf` *(optional)* | `data/tomato_knowledge.pdf` | Source PDF, only needed to re-ingest from scratch | ~72 MB |
| **`.env` values** | create `.env` from [`.env.example`](.env.example) | Secrets incl. `OPENAI_API_KEY` | — |

> The Qdrant snapshot is the **backup** the owner sends you. Restoring it (step 5)
> means you do **not** need the PDF or to re-run ingestion — the vector DB is ready immediately.

---

## Architecture & Stack

```
                        ┌─────────────────────────────┐
   Client (Flutter) ──▶ │  FastAPI (mahsoul-backend)  │
                        │   :8000                     │
                        └──────┬───────────┬──────────┘
                               │           │
              disease/predict  │           │  rag/ask, rag/ingest
              (TensorFlow .h5) │           │
                               ▼           ▼
                        ┌──────────┐  ┌──────────┐   ┌──────────┐
                        │ TF model │  │  Qdrant  │   │  Redis   │
                        │ (in proc)│  │  :6333   │   │  :6379   │
                        └──────────┘  └──────────┘   └──────────┘
                                       vector DB      chat history
                                            │
                                            ▼
                                     OpenAI gpt-4o-mini
```

| Component | Technology |
|---|---|
| API framework | FastAPI + Uvicorn |
| Disease model | TensorFlow 2.17 (`.h5`), single process |
| Embeddings | `BAAI/bge-m3` (SentenceTransformers, 1024-dim, multilingual) |
| Vector DB | Qdrant (collection: `tomato_knowledge`) |
| Chat history | Redis (per-user, 7-day TTL) |
| LLM | OpenAI `gpt-4o-mini` |

---

## Server Prerequisites

- **Docker** + **Docker Compose v2** (`docker compose`, not `docker-compose`).
- **Disk:** ≥ 5 GB free (TF base image + model + Python deps).
- **RAM:** ≥ 4 GB (8 GB recommended; the embedding model loads into memory).
- **GPU (optional):** the current `docker-compose.yml` requests an NVIDIA GPU for
  the backend service. If the server has **no GPU**, see
  [Running without a GPU](#running-without-a-gpu) below — otherwise the stack will fail to start.
- **Outbound internet:** required at runtime for OpenAI API calls, and on first
  build to download the BGE-M3 model weights from Hugging Face.

---

## Project Structure

```
mahsoul-backend/
├── app/
│   ├── main.py                  ← FastAPI app, middleware, lifespan, /health
│   ├── core/
│   │   ├── config.py            ← Pydantic settings (reads .env)
│   │   ├── logging.py           ← Structured JSON logging
│   │   └── dependencies.py      ← DI providers
│   ├── api/v1/
│   │   ├── disease_routes.py    ← /disease/predict
│   │   ├── assistant_routes.py  ← /assistant/chat
│   │   └── rag_routes.py        ← /rag/ask, /rag/ingest, /rag/history
│   ├── services/                ← business logic
│   ├── schemas/                 ← Pydantic request/response models
│   ├── models/ml/               ← model_loader.py (+ YOUR .h5 goes here)
│   ├── utils/                   ← image preprocessing, gpu utils
│   └── rag/                     ← RAG pipeline (embeddings, vectordb, retriever,
│                                  generator, memory, ingest)
├── Dockerfile
├── docker-compose.yml           ← backend + qdrant + redis
├── requirements.txt
├── .env.example                 ← copy to .env and fill in
└── .gitignore
```

---

## Environment Configuration

Create the real `.env` from the template:

```bash
cp .env.example .env
```

Then fill in values obtained from the owner. **Critical:** set the OpenAI key:

```
OPENAI_API_KEY=sk-...        # obtain privately from the owner
```

### ⚠️ Docker networking gotcha (must change for container deployment)

`.env.example` defaults to `localhost`, which is correct only when running the app
directly on the host. **Inside Docker Compose, services talk to each other by service
name**, so on the server set these in `.env`:

```
QDRANT_URL=http://qdrant:6333
REDIS_URL=redis://redis:6379
```

(Use `localhost` only if you run `uvicorn` on the host and Qdrant/Redis are published to it.)

---

## Deployment (Docker Compose) — step by step

### 1. Clone the repo
```bash
git clone <REPO_URL> mahsoul-backend
cd mahsoul-backend
```

### 2. Add the model files (obtained separately)
```bash
mkdir -p app/models/ml
cp /path/to/mahsoul_production_model.h5 app/models/ml/
cp /path/to/class_indices.json         app/models/ml/
```

### 3. Configure `.env`
```bash
cp .env.example .env
# edit .env: set OPENAI_API_KEY, and QDRANT_URL/REDIS_URL to service names (see gotcha above)
```

### 4. Start the infrastructure (Qdrant + Redis) first
```bash
docker compose up -d qdrant redis
docker compose ps            # confirm both are healthy
```

### 5. Restore the vector DB from the backup snapshot
Copy the `tomato_knowledge.snapshot` the owner sent you to the server, then:

```bash
curl -X POST 'http://localhost:6333/collections/tomato_knowledge/snapshots/upload' \
  -H 'Content-Type:multipart/form-data' \
  -F 'snapshot=@tomato_knowledge.snapshot'
```
Verify the collection now exists and has points:
```bash
curl http://localhost:6333/collections/tomato_knowledge
```

> **Alternative (no snapshot):** if you only received the PDF, place it at
> `data/tomato_knowledge.pdf` and run ingestion instead of this step:
> `docker compose run --rm mahsoul-backend python -m app.rag.ingest.run_ingest`

### 6. Build & start the backend
```bash
docker compose up -d --build mahsoul-backend
```

### 7. Verify
```bash
curl http://localhost:8000/health
```
Expected: `"status": "healthy"` with `"model_loaded": true`.

---

## Running without a GPU

The backend service in `docker-compose.yml` declares an NVIDIA GPU reservation.
On a CPU-only server, **remove or comment out** this block in the
`mahsoul-backend` service before deploying:

```yaml
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

The Dockerfile already uses the CPU TensorFlow base image
(`tensorflow/tensorflow:2.17.0`), so CPU inference works out of the box once the
GPU reservation is removed. For GPU, switch the Dockerfile `FROM` to
`tensorflow/tensorflow:2.17.0-gpu` and install `nvidia-container-toolkit` on the host.

---

## Ports

| Service | Container port | Published | Notes |
|---|---|---|---|
| Backend API | 8000 | 8000 | Put a reverse proxy (nginx/Caddy) + TLS in front for production |
| Qdrant | 6333 / 6334 | 6333 / 6334 | REST + dashboard / gRPC. Do **not** expose publicly |
| Redis | 6379 | 6379 | Do **not** expose publicly |

> For production, restrict Qdrant/Redis to the internal Docker network (remove their
> `ports:` mappings) so only the backend can reach them.

---

## API Reference

Interactive docs once running: `http://<server>:8000/docs`

### System
- `GET /` — service info
- `GET /health` — health + model/GPU status

### Disease Prediction
```
POST /api/v1/disease/predict
Content-Type: multipart/form-data
file=@leaf.jpg
```

### RAG — Ask the Knowledge Base
```
POST /api/v1/rag/ask
Content-Type: application/json

{ "user_id": "farmer_001", "question": "What are the symptoms of early blight?", "top_k": 5 }
```

### RAG — Ingest PDF (rebuild vector DB)
```
POST /api/v1/rag/ingest
Content-Type: application/json

{ "pdf_path": "data/tomato_knowledge.pdf" }   // pdf_path optional
```

### RAG — Chat History
```
GET    /api/v1/rag/history/{user_id}
DELETE /api/v1/rag/history/{user_id}
```

### AI Farm Assistant
```
POST /api/v1/assistant/chat
Content-Type: application/json

{ "message": "My tomato leaves have dark spots", "conversation_history": [], "context": {} }
```

---

## Operations

### Logs
```bash
docker compose logs -f mahsoul-backend
docker compose logs -f qdrant redis
```

### Restart / stop
```bash
docker compose restart mahsoul-backend
docker compose down            # stop all (volumes persist)
```

### Backing up the vector DB (create a fresh snapshot anytime)
```bash
# create
curl -X POST http://localhost:6333/collections/tomato_knowledge/snapshots
# download (replace <NAME> with the value returned above)
curl http://localhost:6333/collections/tomato_knowledge/snapshots/<NAME> --output backup.snapshot
```

### Persistent data
- Qdrant data → Docker volume `qdrant_storage`
- Redis data  → Docker volume `redis_data`

`docker compose down` keeps volumes. `docker compose down -v` **deletes them** — do not use unless you intend to wipe the vector DB and chat history.

---

## Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| `/health` shows `model_loaded: false` | `.h5` not placed in `app/models/ml/`, or wrong `MODEL_PATH` in `.env` |
| `RAG service unavailable` (503) | Qdrant/Redis not reachable — check `QDRANT_URL`/`REDIS_URL` use service names, not `localhost` |
| Stack won't start, GPU error | Server has no GPU — remove the `deploy.resources` block (see above) |
| RAG returns empty/irrelevant answers | Vector DB not restored — re-run step 5, verify collection has points |
| OpenAI auth errors | `OPENAI_API_KEY` missing/invalid in `.env` |
| First request very slow / startup ~60s | Embedding model loading on first start — expected |

---

## Security notes

- **Never commit `.env`** — it holds the OpenAI key. It is gitignored.
- Put the API behind a reverse proxy with TLS in production.
- Keep Qdrant and Redis off the public internet (internal network only).
- Restrict `ALLOWED_ORIGINS` in `.env` to your real frontend domain(s) instead of `["*"]`.
