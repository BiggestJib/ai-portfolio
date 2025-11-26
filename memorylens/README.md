# 🧠 MemoryLens: AI That Remembers Your Life

> **Production-Grade "Second Brain" & Personal Memory System**
> *Capture, Index, and Recall your life using Multimodal AI, Knowledge Graphs, and Vector Search.*

[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)](https://streamlit.io/)
[![Qdrant](https://img.shields.io/badge/Qdrant-Vector_DB-blue?style=for-the-badge)](https://qdrant.tech/)
[![NetworkX](https://img.shields.io/badge/NetworkX-Knowledge_Graph-green?style=for-the-badge)](https://networkx.org/)
[![OpenAI Whisper](https://img.shields.io/badge/Whisper-Audio_Intelligence-orange?style=for-the-badge)](https://openai.com/research/whisper)

## 🎯 Overview

**MemoryLens** is a sophisticated "Second Brain" application designed to solve the problem of information overload. Unlike simple note-taking apps, it uses **active intelligence** to organize your memories.

It ingests **Text, Images, and Audio**, processes them into semantic embeddings, and links them via a **Knowledge Graph**. This allows for "Intelligent Retrieval" - finding memories not just by keywords, but by *meaning* and *relationships*.

## ✨ Key Features

### 1. 🕸️ Hybrid Retrieval Engine
*   **Semantic Search:** Uses vector embeddings (FastEmbed) to find conceptually similar memories.
*   **Graph Expansion:** Traverses the Knowledge Graph (NetworkX) to find related entities (e.g., "Paris" -> "Eiffel Tower" -> "2023 Trip").
*   **Temporal Decay:** Intelligently weights memories based on recency and relevance.

### 2. 👁️ Multimodal Ingestion
*   **Visual Memory:** Upload photos; the system extracts objects, scenes, and text (OCR) to make them searchable.
*   **Auditory Memory:** Record voice notes; OpenAI Whisper transcribes and summarizes them automatically.
*   **Text Memory:** Journal entries, notes, and thoughts.

### 3. 📊 Interactive Visualization
*   **Knowledge Graph View:** 3D interactive visualization of your memory connections.
*   **Memory Timeline:** Scrollable timeline of your life events.
*   **Analytics Dashboard:** Insights into your memory patterns and retrieval stats.

### 4. 🛡️ Production-Ready Core
*   **Modular Architecture:** Clean separation of `core`, `storage`, `models`, and `ui`.
*   **Caching Strategy:** Optimized performance with Streamlit caching and persistent vector storage.
*   **Pluggable LLMs:** Support for OpenAI, Anthropic, and Groq.

## 🛠️ Tech Stack

| Domain | Technologies |
| :--- | :--- |
| **Frontend** | Streamlit, Plotly, PyVis |
| **Vector Store** | Qdrant / ChromaDB |
| **Graph Store** | NetworkX |
| **Embeddings** | FastEmbed (Quantized Models) |
| **Audio Processing** | OpenAI Whisper, FFmpeg |
| **LLM Orchestration** | Custom Factory Pattern (OpenAI/Groq) |

## 🚀 Quick Start

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/yourusername/memorylens.git
    cd memorylens
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Set up Environment:**
    Create a `.env` file:
    ```bash
    OPENAI_API_KEY=your_key
    GROQ_API_KEY=your_key
    ```

4.  **Run the App:**
    ```bash
    streamlit run app.py
    ```

## 📐 Architecture

```mermaid
graph LR
    Input[User Input] --> Processor{Processor}
    Processor -->|Text| Embed[Embedder]
    Processor -->|Image| Vision[Vision Model]
    Processor -->|Audio| Whisper[Whisper Model]
    
    Vision --> Embed
    Whisper --> Embed
    
    Embed --> VectorDB[(Vector Store)]
    Embed --> GraphDB[(Knowledge Graph)]
    
    Query[User Query] --> Retriever[Hybrid Retriever]
    Retriever <--> VectorDB
    Retriever <--> GraphDB
    
    Retriever --> LLM[LLM Reasoner]
    LLM --> Response[Final Answer]
```

## 🤝 Contributing

Contributions are welcome! Please see `CONTRIBUTING.md` for details.

## 📄 License

MIT License.
