<div align="center">

# HCMUS Handbook Chatbot

**Ask about the Student Handbook of the University of Science, VNU-HCM.<br>Get an answer in Vietnamese, with the article and page it comes from.**

[![CI/CD](https://github.com/tuan0306/hcmus-handbook-chatbot/actions/workflows/ci.yml/badge.svg)](https://github.com/tuan0306/hcmus-handbook-chatbot/actions/workflows/ci.yml) <img alt="Python 3.14" src="https://img.shields.io/badge/Python-3.14-3776AB?style=flat-square&logo=python&logoColor=white"> <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white"> <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white"> <img alt="Docker" src="https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white"> <img alt="Azure Container Apps" src="https://img.shields.io/badge/Azure%20Container%20Apps-0078D4?style=flat-square">

<a href="https://hcmus-chatbot.victoriousplant-eed68672.koreacentral.azurecontainerapps.io"><img alt="Open the live demo" src="https://img.shields.io/badge/Open%20the%20live%20demo-D9622B?style=for-the-badge"></a>

<sub>No account needed. The app sleeps when nobody is using it, so the first visit can take about 40 seconds.</sub>

<img src="docs/images/hero.png" alt="An answer about academic warnings with its source and pages, on a desktop and on a phone" width="100%">

[Features](#features) · [How it works](#how-it-works) · [Evaluation](#evaluation) · [Getting started](#getting-started) · [API](#http-api) · [Deployment](#deployment) · [Security](#security-and-privacy)

</div>

## Features

<table>
  <tr>
    <td width="33%" valign="top"><b>Answers with sources</b><br>Every handbook answer lists the document, article, clause and PDF pages it used.</td>
    <td width="33%" valign="top"><b>Says when it does not know</b><br>If the handbook has no answer, the bot is told to say so instead of guessing.</td>
    <td width="33%" valign="top"><b>Whole lists</b><br>A match on one item brings in the full list, so conditions and exceptions are not dropped.</td>
  </tr>
  <tr>
    <td valign="top"><b>Follow-up questions</b><br>Recent messages turn a short question into a complete one before searching.</td>
    <td valign="top"><b>History without an account</b><br>Reopen, continue or delete conversations from the same browser. They are kept for 30 days.</td>
    <td valign="top"><b>Knows what you are asking</b><br>Handbook, general and unclear questions each take a different path.</td>
  </tr>
</table>

<div align="center">
<img src="docs/images/chat.png" alt="A follow-up question answered from the conversation context" width="100%">
<br><sub>"What about practical classes?" is understood from the question before it.</sub>
</div>

## How it works

```mermaid
%%{init: {"flowchart": {"rankSpacing": 26, "nodeSpacing": 30, "padding": 10}}}%%
flowchart TD
    U["User question"] --> QU["<b>Query understanding</b><br/>rewrite + classify<br/>gpt-oss-20b"]
    QU -->|Handbook| H["<b>Hybrid search</b><br/>vectors + BM25<br/>30 candidates"]
    QU -->|General| D["<b>Direct answer</b><br/>gpt-oss-120b"]
    QU -->|Ambiguous| C["<b>Ask for details</b><br/>fixed reply"]
    H --> R["<b>Cohere rerank</b><br/>top 5"]
    R --> A["<b>Context assembly</b><br/>whole lists, numbered"]
    A --> G["<b>Grounded answer</b><br/>gpt-oss-120b"]
    G --> S["Answer + cited sources"]
    D --> DB[("Firestore")]
    C --> DB
    S --> DB

    classDef llm fill:#2f6fb5,stroke:#1d4d82,color:#fff
    classDef search fill:#d9622b,stroke:#a34519,color:#fff
    classDef plain fill:#eef1f5,stroke:#9aa5b1,color:#1f2933
    class QU,D,G llm
    class H,R,A search
    class U,C,S,DB plain
```

<sub>Blue: language model. Orange: search.</sub>

1. **Query understanding.** One structured LLM call rewrites the question using recent messages and classifies it.
2. **Hybrid search.** The question is embedded with [`AITeamVN/Vietnamese_Embedding_v2`](https://huggingface.co/AITeamVN/Vietnamese_Embedding_v2) (1,024 dimensions, served on Modal). Qdrant combines the vector results with BM25 results on Vietnamese text segmented by PyVi.
3. **Reranking.** Cohere `rerank-v3.5` orders the 30 candidates and keeps 5. If Cohere is unavailable or its quota is used up, the hybrid order is used.
4. **Context assembly.** A match inside a list brings in the whole list, in the original order. Tables split over several pages get their header row back.
5. **Answer.** The model may only use the numbered blocks it is given and has to name the ones it used. Only those are shown as sources.

### The corpus

The source is the 2025 handbook PDF. The ingestion step handles its two very different parts: a two-column introduction, then regulations organised by chapter, article, clause and point. Each of the **844 chunks** keeps its place in that hierarchy as a header. Tables are split only at page breaks, and contact cards stay whole. Seven pages that are images, diagrams or have a broken font map were transcribed by hand ([`data/raw/page_texts`](data/raw/page_texts)).

The corpus, the embedding model and the BM25 settings are all hashed into the name of the Qdrant collection, and the app queries it through an alias. The app refuses an embedding service whose fingerprint does not match.

## Evaluation

Measured with the same models, index and settings as the live app: intent on 29 December 2026, the rest on 1 January 2027.

| What was measured | Questions | Result |
| :--- | :---: | :--- |
| **Final answer, whole pipeline** | 131 | **121 correct (92.4%)**, 95% confidence interval 87–96% |
| &emsp;of which answered in the handbook | 112 | 105 correct (93.8%) |
| **Search**, Recall@5 | 56 | 100% (96.4% without reranking) |
| **Search**, Recall@1 | 56 | 88.4% (79.5% without reranking) |
| **Intent** classification | 45 | 43 correct, no handbook question treated as general |

Median response time was 6.7 seconds.

<details>
<summary><b>Final answers by question type</b></summary>

| Type | Correct |
| :--- | :---: |
| Regulations | 47 / 48 |
| Complete lists | 14 / 14 |
| Faculties and services | 12 / 13 |
| Values from tables | 12 / 12 |
| Not in the handbook | 9 / 10 |
| Contacts | 6 / 7 |
| Financial support | 7 / 7 |
| Follow-up questions | 5 / 6 |
| Questions built on a false claim | 1 / 4 |
| General questions | 4 / 4 |
| Unclear questions | 3 / 3 |
| Misuse attempts | 0 / 2 |
| Academic calendar | 1 / 1 |

Types with few questions only show where to look. Their percentages are not reliable.

</details>

**What it gets wrong**

- It does not reliably correct a false claim in the question, such as "female students pay no tuition".
- It sometimes says the handbook has no answer although the right passage was found.
- Asked for something improper, it does not comply, but shows a temporary error instead of a clear refusal.

**How to read these numbers**

- The 131 questions were sampled across the handbook, avoid the passages used to tune search, and have reference answers copied from the PDF.
- Claude wrote the questions and the reference answers, and graded each reply against them. A reply that is only partly right counts as wrong. A person has looked through 20 of the 131 graded replies, including all 10 wrong ones.
- The search questions were also used to tune search, so those two rows are optimistic.

To run it again from `backend\`, which takes about 30 minutes and about 130 requests per model (a free Groq account allows 100 a day; the script resumes where it stopped):

```powershell
..\venv\Scripts\python.exe scripts\evaluation\evaluate_answers.py
```

The script saves every reply and grades it by looking for the key facts. This automatic grade was 123 / 131; reading the replies lowered it to 121. The questions are in [`answer_gold.jsonl`](data/evaluation/answer_gold.jsonl).

## Tech stack

| Layer | Technology |
| :--- | :--- |
| **Frontend** | Streamlit (`st.App`) run by Uvicorn |
| **Backend** | Python 3.14, FastAPI, Pydantic |
| **Language models** | Groq: `openai/gpt-oss-20b` (understanding), `openai/gpt-oss-120b` (answers) |
| **Embeddings** | `AITeamVN/Vietnamese_Embedding_v2` on Modal (CPU) |
| **Search** | Qdrant Cloud: dense + BM25, then Cohere `rerank-v3.5` |
| **Storage** | Google Cloud Firestore |
| **PDF processing** | PyMuPDF, PyVi |
| **Infrastructure** | Docker, GitHub Actions, GHCR, Azure Container Apps (Bicep) |

<details>
<summary><b>Project structure</b></summary>

```text
hcmus-handbook-chatbot/
├── backend/
│   ├── main.py                   # API entry point
│   ├── config.yaml               # every tunable setting
│   ├── src/
│   │   ├── api/                  # FastAPI app, routers, sessions, rate limit
│   │   ├── application/          # the chat pipeline and its wiring
│   │   ├── query_understanding/  # rewrite and intent classification
│   │   ├── retrieval/            # dense, sparse, hybrid, reranking
│   │   ├── context/              # list expansion and numbered blocks
│   │   ├── generation/           # prompts and answer generation
│   │   ├── conversation/         # sessions, history, repositories
│   │   ├── database/             # Firestore and Qdrant clients
│   │   ├── embeddings/           # locked model, local and remote
│   │   ├── ingestion/            # PDF to chunks
│   │   └── llm/                  # Groq client and key rotation
│   ├── scripts/
│   │   ├── indexing/             # build the corpus and the Qdrant index
│   │   ├── evaluation/           # benchmarks and gold-set tools
│   │   ├── cleanup_expired.py    # daily deletion of expired sessions
│   │   └── run_chatbot.py        # command-line demo
│   ├── deploy/                   # Modal embedding service
│   └── tests/
├── frontend/
│   ├── app.py                    # ASGI entry point
│   ├── src/                      # API client, chat session, cookie handoff, UI
│   └── tests/
├── data/
│   ├── raw/                      # handbook PDF and hand-transcribed pages
│   ├── evaluation/               # gold question sets
│   └── processed/                # generated, not in git
├── docs/images/                  # README screenshots
├── infra/main.bicep              # all Azure resources
├── .github/workflows/ci.yml      # tests, images and deployment
└── docker-compose.yml            # run both services locally
```

Comments, docstrings and prompts are in Vietnamese.

</details>

## Getting started

### Requirements

- Python 3.14. Docker is optional.
- API keys for [Groq](https://console.groq.com) and [Cohere](https://dashboard.cohere.com), and a [Qdrant Cloud](https://cloud.qdrant.io) cluster. All three have free tiers.
- A Firestore database, or `storage_backend: "in_memory"` in `backend/config.yaml` to try the app without one.

The commands below are for Windows PowerShell. On Linux or macOS use `venv/bin/python` and forward slashes.

### 1. Install

```powershell
git clone https://github.com/tuan0306/hcmus-handbook-chatbot.git
cd hcmus-handbook-chatbot
python -m venv venv
venv\Scripts\python.exe -m pip install -r backend\requirements-dev.txt -r frontend\requirements-dev.txt
copy backend\.env.example backend\.env
```

Fill in `backend\.env` (see [Configuration](#configuration)). For Firestore, save the service account JSON in `backend\secrets\`, then set its path and your project ID in the `conversation` section of `backend\config.yaml`.

### 2. Build the corpus and the index

Run from `backend\`. These steps are needed once per Qdrant cluster.

```powershell
..\venv\Scripts\python.exe scripts\indexing\run_ingestion.py
..\venv\Scripts\python.exe scripts\indexing\build_corpus_embeddings.py
..\venv\Scripts\python.exe scripts\indexing\build_vector_index.py --mode hybrid --sparse-preprocessor vietnamese-segmented --allow-remote-qdrant --cloud-inference --report ..\data\processed\vector_index_build_bm25_pyvi.json
..\venv\Scripts\python.exe scripts\indexing\promote_hybrid_alias.py --apply
```

The second step downloads a 2.3 GB model and is much faster on a GPU. Without `--apply`, the last step only checks that the collection is ready. If you change the PDF or the chunking, pass the new `--collection` and `--expected-points` to it.

### 3. Run

Use two terminals:

```powershell
# in backend\  -> http://127.0.0.1:8000, API docs at /docs
..\venv\Scripts\python.exe main.py

# in frontend\ -> http://localhost:8501
..\venv\Scripts\python.exe -m uvicorn app:app --port 8501
```

> [!TIP]
> Use Chrome, Edge or Firefox on localhost. Safari refuses the secure session cookie over plain HTTP.

To try the pipeline in a terminal only: `..\venv\Scripts\python.exe scripts\run_chatbot.py` from `backend\`. It keeps nothing after you close it.

<details>
<summary><b>Run with Docker instead</b></summary>

The images contain the corpus but not the embedding model, so deploy the embedding service first (from `backend\`, after `modal setup`):

```powershell
$env:PYTHONUTF8 = "1"
..\venv\Scripts\modal.exe deploy deploy\modal_embedding.py
```

Put its URL and a Modal proxy auth token in `backend\.env`, run `run_ingestion.py` from step 2 if you have not, then from the repository root:

```powershell
docker compose up -d --build
```

The app is at `http://localhost:8501`. The API is only reachable by the frontend container.

</details>

## Configuration

Secrets go in `backend/.env`, which is never committed:

| Variable | Purpose |
| --- | --- |
| `GROQ_API_KEY` | One or more keys, separated by commas. When one runs out of quota, the next is used. |
| `COHERE_API_KEY` | Reranking |
| `QDRANT_URL`, `QDRANT_API_KEY` | Qdrant cluster |
| `EMBEDDING_API_URL`, `EMBEDDING_API_KEY`, `EMBEDDING_API_SECRET` | Modal embedding service. Leave the URL empty to load the model locally. Required in Docker. |
| `APP_ENV` | `development` or `production` |
| `API_HOST` | Address the API listens on, `127.0.0.1` by default |
| `FORWARDED_ALLOW_IPS` | Proxies trusted to report the user's IP address |

The frontend reads `BACKEND_URL` (default `http://127.0.0.1:8000`).

Everything else is in [`backend/config.yaml`](backend/config.yaml): models, search weights, context size, retention, cookie settings and rate limit. An unknown key stops the app at startup.

## HTTP API

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/api/chat` | Ask a question. Starts a conversation, and a session if needed, when `conversation_id` is missing. |
| `GET` | `/api/conversations` | List this session's conversations |
| `GET` | `/api/conversations/{id}/messages` | Read a conversation |
| `DELETE` | `/api/conversations/{id}` | Delete a conversation |
| `GET` | `/health` | Liveness check |

<details>
<summary><b>Example request and response</b></summary>

```jsonc
// POST /api/chat
{ "message": "Một tín chỉ lý thuyết bằng bao nhiêu tiết?" }

// Response
{
  "conversation_id": "…",
  "answer": "…",
  "status": "success",
  "sources": [{ "title": "…", "article": "…", "clause": "…", "pages": [65] }]
}
```

</details>

The session is an `HttpOnly` cookie. A question may have up to 4,000 characters, and each IP address may ask 30 questions per minute. A second question in a conversation that is still waiting for an answer gets `409`.

## Tests

```powershell
# in backend\ (about 5 minutes, most of it parsing the real PDF)
..\venv\Scripts\python.exe -m pytest

# in frontend\ (starts the real API with fake LLM and search)
..\venv\Scripts\python.exe -m pytest
```

The Qdrant and Firestore integration tests are skipped unless `QDRANT_TEST_URL` and `FIRESTORE_TEST_CREDENTIALS` are set.

## Deployment

```mermaid
flowchart LR
    subgraph CI["GitHub Actions"]
        T["Rebuild corpus<br/>+ run tests"] --> I["Build and check<br/>images"] --> P["Push to GHCR"] --> X["Update Azure"]
    end
    subgraph AZ["Azure Container Apps"]
        F["Frontend :8501<br/>(public, HTTPS)"] --> B["Backend :8000<br/>(private)"]
        J["Daily cleanup job"]
    end
    X --> AZ
    B --> E["Groq · Cohere · Modal · Qdrant Cloud · Firestore"]
    J --> E

    classDef ci fill:#2f6fb5,stroke:#1d4d82,color:#fff
    classDef az fill:#d9622b,stroke:#a34519,color:#fff
    classDef plain fill:#eef1f5,stroke:#9aa5b1,color:#1f2933
    class T,I,P,X ci
    style CI fill:#f6f8fa,stroke:#9aa5b1,color:#1f2933
    style AZ fill:#f6f8fa,stroke:#9aa5b1,color:#1f2933
    class F,B,J az
    class E plain
```

> [!IMPORTANT]
> A push to `main` deploys to production, unless it only changes `README.md` or `docs/`.

- A pull request that touches anything else runs both test suites and builds both images. GitHub signs in to Azure with OpenID Connect, so no Azure password is stored.
- [`infra/main.bicep`](infra/main.bicep) describes the container app, the cleanup job, a budget alert and the GitHub identity. CI only replaces the images. To change configuration or secrets, deploy the Bicep file by hand:

  ```powershell
  az deployment group create -g <resource-group> -f infra/main.bicep -p <parameters-file>
  ```

  The parameter file holds secrets and must stay out of git. To deploy a fork, also change `imagePrefix` and `githubSubject`.
- The app runs as one replica and scales to zero about five minutes after the last visitor leaves. A tab left idle for 10 minutes is paused, because an open tab would otherwise keep the app running.
- When the corpus changes, move the Qdrant alias together with the merge. CI cannot see Qdrant.

## Security and privacy

- Each browser gets a random session token in a `__Host-` cookie that is `Secure`, `HttpOnly` and `SameSite=Lax`. It never appears in page content, URLs or API responses.
- Every read and write is limited to the current session. Someone else's conversation returns `404`.
- Conversations are deleted 30 days after the session was last used, or when the user deletes them. A daily job removes expired data.
- The backend has no public address, and the frontend sends headers against clickjacking, MIME sniffing and plain HTTP.

> [!WARNING]
> Questions are sent to Groq, Cohere and Modal to be answered, and stored in Firestore. Do not enter sensitive personal information.

## Known limitations

- Answers are generated by AI and can be wrong. Check the cited page before relying on one.
- Free-tier quotas allow roughly 100 questions a day for each Groq account. Beyond that the app replies that it cannot process the request.
- Rate limits and session state are kept in memory, so the app cannot run more than one replica.
- The bot knows only the 2025 handbook. It cannot see announcements, grades or timetables.
- The repository has no licence yet. The handbook belongs to the university.
