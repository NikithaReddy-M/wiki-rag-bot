import streamlit as st
import wikipedia
import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# ─── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="WikiRAG Bot", page_icon="🧠", layout="wide")

st.markdown("""
<style>
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white; border: none; border-radius: 8px;
        padding: 0.5rem 1.5rem; font-weight: bold; width: 100%;
    }
    .answer-box {
        background: #1e1e2e;
        border-left: 4px solid #667eea;
        border-radius: 10px; padding: 20px; margin: 10px 0;
        color: #e0e0e0; font-size: 1rem; line-height: 1.7;
    }
    .source-box {
        background: #1a1a2a; border: 1px solid #333;
        border-radius: 8px; padding: 10px 15px; margin: 5px 0;
        font-size: 0.85rem; color: #aaa;
    }
    .badge {
        display: inline-block; background: #667eea22; color: #667eea;
        border: 1px solid #667eea55; border-radius: 20px;
        padding: 3px 12px; font-size: 0.75rem; font-weight: bold; margin: 3px;
    }
</style>
""", unsafe_allow_html=True)

# ─── Simple Vector Store using TF-IDF ─────────────────────────────────────────
class SimpleVectorStore:
    def __init__(self, chunks):
        self.chunks = chunks
        self.texts = [c.page_content for c in chunks]
        self.vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
        self.matrix = self.vectorizer.fit_transform(self.texts)

    def retrieve(self, query, k=4):
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.matrix).flatten()
        top_k = np.argsort(scores)[-k:][::-1]
        return [self.chunks[i] for i in top_k]

# ─── Session State ─────────────────────────────────────────────────────────────
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "topic" not in st.session_state:
    st.session_state.topic = ""
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "chunks_count" not in st.session_state:
    st.session_state.chunks_count = 0

# ─── Header ────────────────────────────────────────────────────────────────────
st.markdown("# 🧠 WikiRAG Bot")
st.markdown("**Retrieval-Augmented Generation** · Wikipedia · TF-IDF · LangChain · Gemini")
st.markdown("---")

# ─── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    api_key = st.text_input("🔑 Gemini API Key", type="password", placeholder="AIzaSy...")
    st.markdown("---")
    st.markdown("### 📚 How it Works")
    st.markdown("""
1. **Fetch** — Pulls Wikipedia article  
2. **Chunk** — Splits into overlapping text chunks  
3. **Index** — Builds TF-IDF vector index  
4. **Retrieve** — Finds top-k relevant chunks via cosine similarity  
5. **Generate** — Gemini answers using only those chunks  
    """)
    st.markdown("---")
    st.markdown("### 🛠️ Tech Stack")
    for tech in ["LangChain", "TF-IDF Vectors", "Cosine Similarity", "Google Gemini", "Wikipedia API", "Streamlit"]:
        st.markdown(f'<span class="badge">{tech}</span>', unsafe_allow_html=True)

# ─── Main Layout ───────────────────────────────────────────────────────────────
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.markdown("### 🔍 Step 1: Load a Wikipedia Topic")
    topic_input = st.text_input(
        "Enter any topic",
        placeholder="e.g. Large Language Models, GPT-4, Virat Kohli, IPL...",
        label_visibility="collapsed"
    )

    if st.button("📥 Fetch & Build Knowledge Base", use_container_width=True):
        if not api_key:
            st.error("Please enter your Gemini API key in the sidebar.")
        elif not topic_input.strip():
            st.warning("Please enter a topic.")
        else:
            with st.spinner(f"🌐 Fetching Wikipedia article on **{topic_input}**..."):
                try:
                    search_results = wikipedia.search(topic_input, results=3)
                    if not search_results:
                        st.error("No Wikipedia results found. Try a different topic.")
                        st.stop()
                    page = wikipedia.page(search_results[0], auto_suggest=False)
                    raw_text = page.content
                    actual_title = page.title
                    st.success(f"✅ Loaded: **{actual_title}** ({len(raw_text):,} characters)")
                except wikipedia.exceptions.DisambiguationError as e:
                    page = wikipedia.page(e.options[0], auto_suggest=False)
                    raw_text = page.content
                    actual_title = page.title
                    st.success(f"✅ Loaded: **{actual_title}** ({len(raw_text):,} characters)")
                except Exception as e:
                    st.error(f"Error fetching Wikipedia: {e}")
                    st.stop()

            with st.spinner("✂️ Splitting into chunks & building index..."):
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=800, chunk_overlap=100,
                    separators=["\n\n", "\n", ".", " "]
                )
                chunks = splitter.create_documents([raw_text])
                vectorstore = SimpleVectorStore(chunks)
                st.session_state.vectorstore = vectorstore
                st.session_state.topic = actual_title
                st.session_state.api_key = api_key
                st.session_state.chunks_count = len(chunks)
                st.session_state.chat_history = []
                st.success(f"🧠 Index built with **{len(chunks)} chunks**. Ready to answer!")

    if st.session_state.vectorstore:
        st.markdown("---")
        st.markdown("### 📊 Knowledge Base Stats")
        c1, c2 = st.columns(2)
        c1.metric("📄 Topic", st.session_state.topic[:20] + "..." if len(st.session_state.topic) > 20 else st.session_state.topic)
        c2.metric("🔢 Chunks Indexed", st.session_state.chunks_count)

with col2:
    st.markdown("### 💬 Step 2: Ask Anything")

    question = st.text_input(
        "Your question",
        placeholder="What is...? How does...? Explain...",
        label_visibility="collapsed",
        disabled=st.session_state.vectorstore is None
    )

    ask_btn = st.button(
        "🚀 Ask WikiRAG",
        use_container_width=True,
        disabled=st.session_state.vectorstore is None
    )

    if ask_btn and question:
        with st.spinner("🔍 Retrieving chunks & generating answer..."):
            try:
                api_key_used = st.session_state.get("api_key", api_key)

                # Retrieve relevant chunks
                source_docs = st.session_state.vectorstore.retrieve(question, k=4)
                context = "\n\n".join([doc.page_content for doc in source_docs])

                # Generate answer with Gemini
                llm = ChatGoogleGenerativeAI(
                    model="gemini-2.0-flash-lite",
                    google_api_key=api_key_used,
                    temperature=0.3
                )

                prompt = PromptTemplate.from_template("""You are a knowledgeable assistant.
Use ONLY the context below to answer the question.
If the answer is not in the context, say "I don't have enough information about that in the loaded article."

Context:
{context}

Question: {question}

Answer (be clear and detailed):""")

                chain = prompt | llm | StrOutputParser()
                answer = chain.invoke({"context": context, "question": question})

                st.session_state.chat_history.append({
                    "question": question,
                    "answer": answer,
                    "sources": [doc.page_content[:200] + "..." for doc in source_docs]
                })

            except Exception as e:
                st.error(f"Error: {e}")

    if st.session_state.chat_history:
        for chat in reversed(st.session_state.chat_history):
            st.markdown(f"**🙋 Q: {chat['question']}**")
            st.markdown(f'<div class="answer-box">🤖 {chat["answer"]}</div>', unsafe_allow_html=True)
            with st.expander(f"📎 View {len(chat['sources'])} source chunks used"):
                for j, src in enumerate(chat["sources"]):
                    st.markdown(f'<div class="source-box"><b>Chunk {j+1}:</b> {src}</div>', unsafe_allow_html=True)
            st.markdown("---")
    elif st.session_state.vectorstore:
        st.info("💡 Ready! Ask anything about **" + st.session_state.topic + "**")
    else:
        st.info("👈 Load a Wikipedia topic first, then ask questions here.")
