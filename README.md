# 🧠 WikiRAG Bot

A **Retrieval-Augmented Generation (RAG)** chatbot that answers questions from Wikipedia articles using LangChain, FAISS, Google Gemini, and Streamlit.

## 🚀 Tech Stack

| Component | Technology |
|-----------|-----------|
| LLM | Google Gemini 1.5 Flash |
| Embeddings | Google Generative AI Embeddings |
| Vector Database | FAISS (Facebook AI Similarity Search) |
| RAG Framework | LangChain |
| Knowledge Source | Wikipedia API |
| Frontend | Streamlit |

## ⚙️ How It Works

1. **Fetch** — Pulls a Wikipedia article based on user topic
2. **Chunk** — Splits text into overlapping chunks (800 tokens, 100 overlap)
3. **Embed** — Converts each chunk to a vector using Gemini Embeddings
4. **Index** — Stores all vectors in a FAISS index (in-memory)
5. **Retrieve** — On query, fetches top-4 most similar chunks via cosine similarity
6. **Generate** — Gemini LLM answers strictly from retrieved context (no hallucination)

## 📦 Installation

```bash
git clone https://github.com/yourusername/wiki-rag-bot
cd wiki-rag-bot
pip install -r requirements.txt
streamlit run app.py
```

## 🔑 Setup

1. Get a free Gemini API key at [aistudio.google.com](https://aistudio.google.com)
2. Enter the key in the sidebar when running the app
3. Type any Wikipedia topic and start asking questions!

## 💡 Example Use Cases

- Ask about **Large Language Models** → "How does attention mechanism work?"
- Ask about **IPL** → "Who has the most centuries in IPL history?"
- Ask about **Python** → "What are Python's key features?"

## 📁 Project Structure

```
wiki-rag-bot/
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
└── README.md          # Project documentation
```

## 🎯 Key Concepts Demonstrated

- **RAG Pipeline** — Combining retrieval with generation
- **Vector Embeddings** — Semantic search over text
- **FAISS Indexing** — Efficient similarity search
- **LangChain Chains** — RetrievalQA with custom prompts
- **Prompt Engineering** — Context-constrained answering
