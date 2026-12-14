# PDF RAG Chatbot

A Streamlit app for asking questions about uploaded PDF documents. It extracts PDF text, splits it into chunks, stores embeddings locally, and uses Google Gemini to answer questions with source pages.

## Requirements

- Python 3.10 or later
- A Google AI API key for Gemini

## Setup

From the project directory, create and activate a virtual environment, then install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Set your Google API key in PowerShell before starting the app:

```powershell
$env:GOOGLE_API_KEY = "your-google-api-key"
```

The app also reads a `GEMINI_CHAT_MODEL` environment variable. It defaults to `gemini-3.8-flash`; set it before launch to use another supported Gemini chat model:

```powershell
$env:GEMINI_CHAT_MODEL = "gemini-3.8-flash"
```

## Run

```powershell
streamlit run app.py
```

In the app, upload one or more PDFs from the sidebar and select **Process Documents**. Once processing finishes, enter a question in the chat box. Answers include source filenames and page numbers when relevant. Use **Clear Chat** to clear the conversation.

## How it works

1. `src/pdf_loader.py` extracts text from each PDF page.
2. `src/text_splitter.py` splits page text into overlapping chunks (1,000 characters with 100 characters of overlap during ingestion).
3. `src/embeddings.py` creates embeddings with `sentence-transformers/all-MiniLM-L6-v2`.
4. `src/vector_database.py` stores chunks in a local Chroma collection.
5. `src/retriever.py` finds the four most relevant chunks, and `src/rag_pipeline.py` sends their context and the question to Gemini.

## Local data

- Uploaded PDFs are saved under `data/uploaded_pdfs/`.
- The Chroma database is persisted under `vector_databse/`.

These local files are created as documents are processed. Keep your API key private and do not commit it to source control.

## Limitations

- Only PDF uploads are supported.
- Text is extracted directly from PDF pages; image-only or scanned PDFs may need OCR and are not processed by this app.
- Answer generation requires a valid Google API key and network access to the Gemini API.
