# Frequently Asked Questions (FAQ)

## Can I use ChatDoctor without an OpenAI API key?

Yes. **Local Check** mode (symptom checker + medicine lookup) runs 100% offline using the local Random Forest model and bundled CSV data. An API key is only needed when you switch to **AI Consult**.

## What if OpenAI's API is restricted in my region?

You can point **AI Consult** at any OpenAI-compatible provider (or a local model server such as Ollama / vLLM) by setting `OPENAI_BASE_URL` and `OPENAI_MODEL` in `.env`:

```env
OPENAI_API_KEY=your_key
OPENAI_BASE_URL=https://your-compatible-endpoint/v1
OPENAI_MODEL=your-model-name
```

## How does the integrated RAG work? Does it upload files to OpenAI?

No. RAG is fully integrated into the main app via `chatdoctor.rag.LocalKnowledgeRetriever` using local TF-IDF retrieval with a disk cache (`.cache/rag_index.joblib`). Nothing is uploaded to external vector stores, and it works with any OpenAI-compatible chat model.

You can toggle RAG on/off directly in the top bar while in **AI Consult** mode, and mount your own `.txt`/`.md` notes via `RAG_CORPUS_DIR`.

## Why were the large textbook files removed from `data/rag_data/`?

Commercial medical textbooks cannot be redistributed under the MIT License and bloated the repository by ~89 MB. The repository keeps the 652 compact medical knowledge-triple files for out-of-the-box RAG and lets you mount personal reference documents locally through `RAG_CORPUS_DIR`.

## Is ChatDoctor a medical diagnostic tool?

No. Both offline predictions and LLM responses are strictly for educational and informational reference. Always consult a licensed clinician for diagnosis or treatment decisions.
