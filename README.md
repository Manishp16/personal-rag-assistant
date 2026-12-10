# Personal RAG Assistant with Memory

Ask questions about your local PDF, Markdown, and text documents. The assistant retrieves relevant passages, uses Gemini to answer with source labels, and keeps recent conversation context for follow-up questions.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Gemini](https://img.shields.io/badge/LLM-Google%20Gemini-4285F4?logo=google&logoColor=white)

> **Demo:** No public demo or recorded walkthrough is available yet. Capture a short demo before presenting this project publicly.

## Features

- Ask questions about PDF, `.txt`, and `.md` files placed in `docs/`.
- Split documents into overlapping chunks and create local embeddings with `all-MiniLM-L6-v2`.
- Retrieve up to four relevant chunks for a question.
- Generate answers with Google Gemini and show source file names and PDF page numbers when available.
- Use a Streamlit chat interface or a terminal-based CLI.
- Generate a Daily Digest from document text in the Streamlit sidebar.
- Use local Chroma storage by default, or configure PGVector for the Streamlit app.

## Architecture

```mermaid
flowchart TD
    DOCS["Local documents<br/>PDF / TXT / MD in docs/"] --> LOAD["Load documents<br/>PyPDFLoader / TextLoader"]
    LOAD --> SPLIT["Split into chunks<br/>1,000 characters / 200 overlap"]
    SPLIT --> EMB["Local embeddings<br/>all-MiniLM-L6-v2"]
    EMB --> CHROMA["Chroma<br/>local persistent store"]
    EMB -. "Optional in Streamlit<br/>PGVECTOR_CONNECTION_STRING" .-> PG["PostgreSQL + PGVector"]

    UI["Streamlit app"] --> RETRIEVE["Retrieve top 4 chunks"]
    CLI["Terminal CLI"] --> RETRIEVE
    CHROMA --> RETRIEVE
    PG --> RETRIEVE
    RETRIEVE --> PROMPT["Retrieved context + recent<br/>session/process chat history"]
    PROMPT --> GEMINI["Google Gemini<br/>gemini-3.5-flash-lite"]
    GEMINI --> ANSWER["Answer + source labels"]
    ANSWER --> UI
    ANSWER --> CLI

    DOCS --> DIGEST["Streamlit Daily Digest<br/>first 12,000 characters"]
    DIGEST --> GEMINI
```

The CLI uses Chroma. In the Streamlit app, PGVector is selected when `PGVECTOR_CONNECTION_STRING` is set; otherwise, the app uses Chroma. There is no separate API service, authentication layer, cloud deployment, or persistent conversation-history database.

## How it works

1. The application reads supported files from `docs/`.
2. `rag.py` splits the loaded text into chunks of 1,000 characters with 200 characters of overlap.
3. Hugging Face sentence-transformer embeddings are created locally and stored in Chroma, or in PGVector when configured in Streamlit.
4. For a question, the retriever returns up to four chunks. Their content and recent chat history are sent to Gemini to produce an answer.
5. The interface displays source file names and, for PDF pages, page numbers.

The Daily Digest is a separate Streamlit action: it concatenates document text, truncates it to the first 12,000 characters, and sends that text to Gemini for summarization.

## Engineering decisions and trade-offs

- **Local sentence-transformer embeddings:** Embeddings are generated on the local machine and do not require a separate embedding API key. The first run downloads the model, which adds setup time and local disk use.
- **Chroma by default, optional PGVector in Streamlit:** Chroma keeps the default setup local and simple. PGVector offers a PostgreSQL-backed alternative but requires a separately provisioned database and connection string; the CLI currently uses Chroma only.
- **Gemini for answer generation:** The project uses a hosted model rather than running an LLM locally. This avoids local LLM hosting requirements, but requires network access and sends prompts and retrieved document context to Google.
- **Recent in-memory chat context:** Up to 20 messages are passed as recent context. This enables follow-up questions without a conversation database, but history is lost when the CLI process or Streamlit session ends.
- **Small fixed retrieval/chunk settings:** The implementation uses four retrieved chunks and fixed chunk sizing. This keeps the pipeline straightforward, but retrieval quality has not been evaluated across document types or workloads.

## Evaluation scorecard

| Measure | Result |
|---|---|
| Automated tests | Not measured; no test suite is currently included |
| Retrieval / answer quality | Not measured |
| API or end-to-end p95 latency | Not measured |
| Cost per 1,000 questions | Not measured |
| Demo walkthrough | Not available yet |

No performance or quality figures are claimed. To establish a baseline, add a small, permission-cleared question/answer set and measure retrieval relevance, answer correctness, latency, and model usage against a documented environment and date.

## Local setup

### Prerequisites

- Python 3.10 or newer
- A Google Gemini API key
- PDF, Markdown, or text documents you are permitted to process
- Internet access for Gemini requests and the first-time embedding-model download

### Windows PowerShell

From the project directory:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

Add your key to `.env`:

```env
GOOGLE_API_KEY=your_gemini_api_key_here
```

Never commit `.env` or paste a real API key into source files, screenshots, or shared logs.

Create `docs/` if it does not exist and place permitted documents there. Then launch the web app:

```powershell
streamlit run app.py
```

To use the terminal interface instead:

```powershell
python rag.py
```

The first run downloads the embedding model and builds the local vector store. The Streamlit app can use PGVector instead of Chroma when `PGVECTOR_CONNECTION_STRING` is configured in the environment and points to a ready PostgreSQL database.

### Tests

There is currently no automated test suite, so no test command is available. Add and run tests before publishing test badges or reporting a pass rate.

## Configuration

| Variable | Required | Description |
|---|---:|---|
| `GOOGLE_API_KEY` | Yes | Google Gemini API key used for answer generation and Daily Digest. |
| `PGVECTOR_CONNECTION_STRING` | No | PostgreSQL connection string; when set, the Streamlit app uses PGVector instead of local Chroma. |

`.env.example` currently documents `GOOGLE_API_KEY`. Keep secrets in the ignored local `.env` file.

## Project structure

```text
.
├── app.py             # Streamlit interface
├── rag.py             # Document loading, retrieval setup, and CLI
├── requirements.txt   # Python dependencies
├── .env.example       # Safe environment-variable template
├── docs/              # Local input documents; ignored by Git
├── chroma_db/         # Generated local vector store; ignored by Git
└── README.md
```

## Limitations and future work

- Conversation history is temporary: it is held in CLI process memory or Streamlit session state, not persisted across sessions.
- Documents are added from the local `docs/` directory; there is no upload or re-indexing control in the UI.
- Existing local Chroma data is reused by the Streamlit app. There is no UI workflow for updating the index after changing documents.
- The Daily Digest summarizes only the first 12,000 characters of combined document text.
- Requests and retrieved context are sent to Google Gemini. Do not use documents you are not allowed to share with that service.
- The app has no authentication or multi-user access controls.
- Retrieval quality, latency, and model cost have not been benchmarked.
- There is no automated test suite or CI workflow yet.

Potential next steps: add a safe, redistributable demo corpus; provide an explicit re-index workflow; evaluate retrieval and answer quality; add automated tests and CI; and capture a short product demo.

## License

No license file is included yet. Add a license before granting reuse or redistribution rights.
