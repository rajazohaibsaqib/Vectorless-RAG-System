<h1 align="center">
  🔬 PageIndex RAG — Vectorless RAG Developer Dashboard
</h1>

<p align="center">
  <b>Query any PDF using LLM reasoning over a hierarchical tree — no vector database, no chunking, no embeddings.</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/Streamlit-1.56+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white"/>
  <img src="https://img.shields.io/badge/OpenAI-GPT--4o-412991?style=for-the-badge&logo=openai&logoColor=white"/>
  <img src="https://img.shields.io/badge/PageIndex-Cloud%20API-10b981?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/RAG-Vectorless-3b82f6?style=for-the-badge"/>
</p>

---

## 📌 What Is This?

This is a **full-stack RAG (Retrieval-Augmented Generation) system** built with a developer-first mindset.  
Unlike traditional RAG, **no vector database is used**. Instead, an LLM reads the document's structure, builds a hierarchical JSON tree, and reasons over that tree at query time — like a human scanning a Table of Contents.

> **Traditional RAG:** chunk → embed → cosine similarity → retrieve  
> **This project:** upload → build tree → LLM reasons over tree → retrieve exact sections → answer with citations

The **Developer Pipeline Dashboard** (built with Streamlit) exposes every internal step — what data flows in, what the LLM sees, what it selects, and how the final cited answer is assembled.

---

## 🖼️ Screenshots

### 📤 Ingest Pipeline — Live Step-by-Step
![Ingest Pipeline](assets/01_ingest_pipeline.png)

### 🔎 Step-by-Step Breakdown — API Calls & LLM Index Build
![Step Breakdown](assets/02_step_breakdown.png)

### 🌲 Fetch Document Tree — 23 Nodes, Sample Node Inspector
![Fetch Tree](assets/03_fetch_tree.png)

### 🗂️ Tree Explorer — Full Hierarchy + Node Inspector
![Tree Explorer](assets/04_tree_explorer.png)

### 🔍 Query Pipeline — 6-Step Full Developer Trace
![Query Pipeline](assets/05_query_pipeline.png)

### 💬 Chat — Multi-turn Conversation with Cited Answers
![Chat](assets/06_chat.png)

---

## ✨ Key Features

| Feature | Description |
|---|---|
| **Zero Vector DB** | No Pinecone, FAISS, or ChromaDB needed — retrieval is pure LLM reasoning |
| **Hierarchical Tree Index** | Document is indexed as a nested JSON tree respecting natural section boundaries |
| **LLM Tree Search** | At query time, the LLM scans the tree like a Table of Contents to pick relevant nodes |
| **Token Compression** | Full text stripped before sending tree to LLM — saves up to 85% of tokens |
| **Expert-Guided Retrieval** | Domain routing rules injected into the prompt — no fine-tuning needed |
| **Full Developer Trace** | Every pipeline step is visible: tokens in/out, reasoning, nodes selected, content fetched |
| **Tree Explorer** | Browse the full document hierarchy, inspect any node's raw text, summary, and JSON |
| **Multi-turn Chat** | Conversation history maintained across turns via PageIndex Chat API |
| **Dark Theme** | Professional dark UI optimised for developer use |

---

## 🏗️ How It Works

### Ingest Pipeline
```
Upload PDF  →  Submit to PageIndex API  →  LLM Builds Tree Index  →  Fetch & Cache Tree
```
1. PDF is uploaded to the PageIndex cloud
2. PageIndex scans for an existing Table of Contents (first ~20 pages)
   - **TOC found** → uses it as skeleton, LLM enriches and nests the hierarchy
   - **No TOC** → LLM reads the full document, infers structure from headings
3. Each section boundary becomes one tree node: `{ node_id, title, page_index, text, summary, nodes[] }`
4. Tree is **cached server-side** — one-time cost per document

### Query Pipeline
```
Query  →  Compress Tree  →  LLM Reasoning  →  Node Select  →  Fetch Content  →  Generate Answer
```
1. **Compress Tree** — strip raw text, keep only `node_id + title + page + summary[:150]` to save tokens
2. **LLM Reasoning** — GPT-4o scans the compressed tree and returns `{ thinking, node_list }`
3. **Node Select** — `find_nodes_by_ids()` walks the tree depth-first to fetch full node content
4. **Generate** — LLM produces a grounded, cited answer (`Section: 'title' | Page N`)

---

## 📁 Project Structure

```
RAG_Project/
├── app.py                 # Streamlit developer dashboard (4 tabs)
├── main.py                # CLI demo runner (all 7 pipeline sections)
├── config.py              # API keys + constants loaded from .env
├── document_manager.py    # Upload, poll indexing, fetch tree, helpers
├── tree_search.py         # compress_tree(), llm_tree_search(), find_nodes_by_ids()
├── rag_pipeline.py        # generate_answer(), vectorless_rag() — full 3-step pipeline
├── expert_rules.py        # Domain routing rules + llm_tree_search_with_expert()
├── chat_api.py            # PageIndex Chat API — single-turn & multi-turn
├── requirements.txt       # Dependencies
├── .env.example           # API key template
└── .streamlit/
    └── config.toml        # Dark theme configuration
```

---

## 🚀 Quick Start

### 1. Clone and install
```bash
git clone https://github.com/your-username/RAG_Project.git
cd RAG_Project
pip install -r requirements.txt
```

### 2. Set up API keys
```bash
copy .env.example .env
```
Edit `.env`:
```env
PAGEINDEX_API_KEY=your_pageindex_key_here
OPENAI_API_KEY=your_openai_key_here
```

| Key | Where to get it |
|---|---|
| `PAGEINDEX_API_KEY` | https://dash.pageindex.ai/api-keys |
| `OPENAI_API_KEY` | https://platform.openai.com/api-keys |

### 3. Run the dashboard
```bash
python -m streamlit run app.py
```
Open **http://localhost:8501**

---

## 🖥️ Dashboard Tabs

### 📤 Ingest Pipeline
- Upload any PDF and watch each step execute live
- See the exact API call, response, poll count, and what PageIndex does internally
- First 3 tree nodes shown with all fields (`node_id`, `title`, `summary`, `text`)

### 🌲 Tree Explorer
- Full document hierarchy on the left
- Click any node to inspect: **Summary** | **Raw Text** | **Full JSON**
- Shows page, children count, and character count per node

### 🔍 Query Pipeline
- Answer appears **first**, then the full 6-step trace below
- Step 2 shows token savings (how much is stripped before sending to LLM)
- Step 3 shows the LLM's complete step-by-step reasoning
- Step 4 shows the tree traversal algorithm and matched sections
- Step 5 shows section content previews with char/token counts

### 💬 Chat
- Multi-turn conversation via PageIndex Chat API
- No OpenAI key needed for this tab — PageIndex runs the LLM internally
- Full conversation history maintained across messages

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Frontend | [Streamlit](https://streamlit.io) |
| LLM | [OpenAI GPT-4o](https://platform.openai.com) |
| Document Indexing | [PageIndex](https://pageindex.ai) |
| Tree Retrieval | Custom recursive traversal (`tree_search.py`) |
| Configuration | `python-dotenv` |
| Language | Python 3.10+ |

---

## 🧠 Why Vectorless RAG?

| | Traditional Vector RAG | This Project (Vectorless) |
|---|---|---|
| **Document prep** | Chunk into fixed pieces | Build hierarchical tree |
| **Indexing** | Embed each chunk | LLM reads structure |
| **Storage** | Vector database | JSON tree (cached) |
| **Retrieval** | Cosine similarity | LLM reasons over tree |
| **Result** | Anonymous flat chunks | Named sections + page refs |
| **Explainability** | ❌ Opaque similarity score | ✅ Full reasoning trace |
| **Domain expertise** | ❌ Needs embedding fine-tune | ✅ Prompt-level routing rules |
| **Infrastructure** | Pinecone / FAISS / ChromaDB | No vector DB |

---

## 📋 Environment Variables

| Variable | Required | Description |
|---|---|---|
| `PAGEINDEX_API_KEY` | ✅ | PageIndex cloud API key |
| `OPENAI_API_KEY` | ✅ | OpenAI API key (GPT-4o recommended) |

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).

---

<p align="center">
  Built with 🔬 by <a href="https://github.com/your-username">your-username</a>
</p>
