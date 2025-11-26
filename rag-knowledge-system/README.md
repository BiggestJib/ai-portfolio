# 🧠 Ultimate RAG Knowledge System

> **Enterprise-Grade Retrieval-Augmented Generation Platform**
> *Combining Vector Search, Knowledge Graphs, and LLMs for Intelligent Document Querying.*

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://python.langchain.com/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_Store-orange?style=for-the-badge)](https://www.trychroma.com/)
[![NetworkX](https://img.shields.io/badge/NetworkX-Knowledge_Graph-green?style=for-the-badge)](https://networkx.org/)

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [Architecture](#-architecture)
- [Installation](#-installation)
- [Quick Start](#-quick-start)
- [Usage Guide](#-usage-guide)
- [Configuration](#-configuration)
- [API Documentation](#-api-documentation)
- [Performance](#-performance)
- [Deployment](#-deployment)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🎯 Overview

The **Ultimate RAG Knowledge System** is an enterprise-ready solution for intelligent document analysis and question-answering. It combines three powerful technologies:

- **🔍 Vector Search**: Semantic similarity using ChromaDB and embeddings
- **🕸️ Knowledge Graphs**: Entity-relationship extraction with NetworkX
- **🤖 LLMs**: Advanced reasoning with OpenAI GPT-4 / Groq models

### Use Cases

- **Enterprise Knowledge Management**: Centralize and query company documents
- **Research & Academia**: Extract insights from scientific papers
- **Customer Support**: Intelligent FAQ and documentation systems
- **Legal & Compliance**: Analyze contracts and regulatory documents
- **Technical Documentation**: Query codebases and technical manuals

---

## ✨ Key Features

### 📄 Document Processing

- ✅ Multi-format support (PDF, DOCX, TXT)
- ✅ Intelligent chunking with overlap
- ✅ Metadata enrichment
- ✅ Batch processing with progress tracking
- ✅ File validation and error handling

### 🔍 Advanced Retrieval

- ✅ **Vector Search**: Semantic similarity with embeddings
- ✅ **Hybrid RAG**: Combines vector + graph retrieval
- ✅ **Graph Search**: Semantic node matching with caching
- ✅ **Multi-doc Summarization**: Hierarchical answer generation
- ✅ **Context-aware**: Public/private knowledge bases

### 🧠 Knowledge Graph

- ✅ **Auto-extraction**: LLM-powered triple extraction
- ✅ **Semantic Linking**: Automatic relationship discovery
- ✅ **Graph Enrichment**: AI-suggested relationships
- ✅ **Interactive Visualization**: PyVis network graphs
- ✅ **Persistent Storage**: GraphML format with versioning

### 👤 Personalization

- ✅ **User Profiling**: Learn from interaction history
- ✅ **Adaptive Responses**: Tone and format preferences
- ✅ **Source Boosting**: Prioritize preferred documents
- ✅ **Session Management**: Persistent user preferences

### 📊 Analytics & Monitoring

- ✅ **Query Logging**: Comprehensive interaction tracking
- ✅ **Performance Metrics**: Response time and accuracy
- ✅ **Usage Analytics**: Query patterns and trends
- ✅ **Export Capabilities**: CSV/JSON data export

### 🛠️ Production-Ready

- ✅ **Type Hints**: Full type safety throughout codebase
- ✅ **Error Handling**: Comprehensive exception management
- ✅ **Logging**: Structured logging with multiple levels
- ✅ **Testing**: Unit and integration test coverage
- ✅ **Documentation**: Extensive docstrings and comments

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     STREAMLIT UI LAYER                       │
│  (Document Upload, Query Interface, Graph Viz, Analytics)   │
└─────────────────┬───────────────────────────────────────────┘
                  │
┌─────────────────▼───────────────────────────────────────────┐
│                   ORCHESTRATION LAYER                        │
│                                                              │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐     │
│  │   RAG Engine │  │ Hybrid RAG   │  │  Multi-Doc   │     │
│  │   Pipeline   │  │    Engine    │  │  Chain       │     │
│  └──────────────┘  └──────────────┘  └──────────────┘     │
└─────────────────┬───────────────────────────────────────────┘
                  │
┌─────────────────▼───────────────────────────────────────────┐
│                    RETRIEVAL LAYER                           │
│                                                              │
│  ┌──────────────────┐              ┌──────────────────┐    │
│  │  Vector Store    │              │  Graph Store     │    │
│  │   (ChromaDB)     │◄────────────►│   (NetworkX)     │    │
│  │                  │              │                  │    │
│  │  • Embeddings    │              │  • Triples       │    │
│  │  • Similarity    │              │  • Relationships │    │
│  │  • Filtering     │              │  • Semantic Search│   │
│  └──────────────────┘              └──────────────────┘    │
└─────────────────┬───────────────────────────────────────────┘
                  │
┌─────────────────▼───────────────────────────────────────────┐
│                   PROCESSING LAYER                           │
│                                                              │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐     │
│  │  Document    │  │   Graph      │  │  Enrichment  │     │
│  │  Processor   │  │  Extractor   │  │    Agent     │     │
│  └──────────────┘  └──────────────┘  └──────────────┘     │
└──────────────────────────────────────────────────────────────┘
                  │
┌─────────────────▼───────────────────────────────────────────┐
│                      DATA LAYER                              │
│                                                              │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐     │
│  │   Uploads    │  │   Processed  │  │    Logs      │     │
│  │  (PDF, TXT)  │  │  (Vectors)   │  │  (Analytics) │     │
│  └──────────────┘  └──────────────┘  └──────────────┘     │
└──────────────────────────────────────────────────────────────┘
```

### Component Breakdown

| Layer             | Component          | Technology        | Purpose                           |
| ----------------- | ------------------ | ----------------- | --------------------------------- |
| **UI**            | Streamlit App      | Streamlit 1.28+   | User interface and interaction    |
| **Orchestration** | RAG Engines        | LangChain         | Query processing and routing      |
| **Retrieval**     | Vector Store       | ChromaDB          | Semantic document search          |
| **Retrieval**     | Graph Store        | NetworkX          | Relationship-based retrieval      |
| **Processing**    | Document Processor | LangChain Loaders | Multi-format document parsing     |
| **Processing**    | Graph Extractor    | GPT-4 / Groq      | Triple extraction from text       |
| **Processing**    | Enrichment Agent   | LLM               | Intelligent suggestion generation |
| **Data**          | Storage            | File System       | Persistent data management        |

---

## 🚀 Installation

### Prerequisites

- **Python**: 3.9 or higher
- **pip**: Latest version
- **Git**: For cloning repository
- **API Keys**: OpenAI and/or Groq (see Configuration)

### Step 1: Clone Repository

```bash
git clone https://github.com/yourusername/rag-knowledge-system.git
cd rag-knowledge-system
```

### Step 2: Create Virtual Environment

```bash
# Using venv
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (macOS/Linux)
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Set Up Environment Variables

Create a `.env` file in the project root:

```bash
# LLM Configuration
LLM_PROVIDER=groq                    # Options: openai, groq
OPENAI_API_KEY=your_openai_key_here
GROQ_API_KEY=your_groq_key_here

# Embedding Configuration
EMBEDDING_MODEL=hf                   # Options: openai, hf
# OPENAI_EMBEDDING_MODEL=text-embedding-3-small

# Graph Configuration
NODE_SIM_THRESHOLD=0.85             # Similarity threshold for auto-linking

# System Configuration
MAX_WORKERS=4                        # Parallel processing workers
LOG_LEVEL=INFO                       # Logging level
```

### Step 5: Initialize Directories

```bash
python -c "from pathlib import Path; [Path(d).mkdir(parents=True, exist_ok=True) for d in ['data/uploads', 'data/private_uploads', 'data/processed', 'data/graph', 'data/profiles', 'logs']]"
```

---

## 🎬 Quick Start

### Launch Application

```bash
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`

### Basic Workflow

1. **📄 Upload Documents**

   - Navigate to "Documents" tab
   - Upload PDF, DOCX, or TXT files
   - Click "Process Files"

2. **🔮 Extract Knowledge**

   - Click "Extract Knowledge Graph"
   - Wait for triple extraction
   - Review extracted relationships

3. **🔍 Ask Questions**

   - Go to "Query System" tab
   - Enter your question
   - Select RAG mode (Hybrid recommended)
   - Get intelligent answers with sources

4. **🧠 Visualize Graph**
   - Visit "Knowledge Graph" tab
   - View interactive network
   - Search semantically

---

## 📖 Usage Guide

### Document Processing

#### Supported Formats

- **PDF**: `.pdf` (via PyPDF)
- **Word**: `.docx` (via Unstructured)
- **Text**: `.txt` (UTF-8/Latin-1)

#### Processing Options

```python
# In app.py or via API
processor = DocumentProcessor(
    chunk_size=1000,        # Characters per chunk
    chunk_overlap=200,      # Overlap for context
    max_file_size_mb=50     # Safety limit
)

chunks, stats = processor.process_folder("data/uploads")
```

#### Chunking Strategy

- **Paragraph breaks** (`\n\n`) - Primary separator
- **Sentences** (`. `, `! `, `? `) - Secondary
- **Smart overlap** - Preserves context across boundaries

### Query Modes

#### 1. Vector Search Only

- Pure semantic similarity
- Fast and accurate
- Best for: Factual questions

```python
result = run_rag_pipeline(
    query="What is machine learning?",
    k=4,
    context_mode="Public KB"
)
```

#### 2. Hybrid RAG (Recommended)

- Combines vectors + graph
- Comprehensive answers
- Best for: Complex queries

```python
result = run_hybrid_rag(
    query="Explain neural networks",
    top_k_docs=4,
    top_k_triples=5,
    use_semantic_search=True
)
```

#### 3. Multi-Doc Summarization

- Hierarchical processing
- Synthesized answers
- Best for: Broad topics

```python
result = multi_doc_chain(
    query="Summarize key concepts",
    k=5
)
```

### Knowledge Graph

#### Automatic Extraction

```python
# Extract triples from documents
triples = extract_triples_bulk(chunks)

# Example output:
# [
#   ("Einstein", "born_in", "Germany"),
#   ("Python", "created_by", "Guido van Rossum"),
#   ("Neural Networks", "is_a", "Machine Learning")
# ]
```

#### Manual Enrichment

```python
# Suggest new triples
suggestions = suggest_new_triples(chunks, max_chunks=10)

# Merge into graph
graph_manager.merge_triples(selected_triples)
```

#### Semantic Linking

```python
# Auto-link similar nodes
result = add_similarity_links_with_stats()

# Output:
# LinkingResult(
#   new_links=15,
#   avg_similarity=0.87
# )
```

### User Profiles

#### Build from History

```python
profile_manager = UserProfileManager()

profile = profile_manager.build_profile(
    history=query_history,
    user_id="user123"
)

# Detected preferences:
# - Tone: technical
# - Format: bullets
# - Preferred files: ["ml_intro.pdf"]
```

#### Apply Personalization

```python
result = run_rag_pipeline(
    query="Explain transformers",
    user_profile={
        "tone": "technical",
        "format": "detailed"
    }
)
```

---

## ⚙️ Configuration

### Environment Variables

| Variable             | Default | Description                  |
| -------------------- | ------- | ---------------------------- |
| `LLM_PROVIDER`       | `groq`  | LLM provider (openai, groq)  |
| `EMBEDDING_MODEL`    | `hf`    | Embedding model (openai, hf) |
| `NODE_SIM_THRESHOLD` | `0.85`  | Graph auto-linking threshold |
| `MAX_WORKERS`        | `4`     | Parallel processing workers  |
| `LOG_LEVEL`          | `INFO`  | Logging verbosity            |

### Model Configuration

#### LLM Models

```python
# OpenAI
LLM_PROVIDER=openai
MODEL=gpt-4o-mini

# Groq
LLM_PROVIDER=groq
MODEL=moonshotai/kimi-k2-instruct-0905
```

#### Embedding Models

```python
# OpenAI Embeddings
EMBEDDING_MODEL=openai
MODEL=text-embedding-3-small

# HuggingFace Embeddings
EMBEDDING_MODEL=hf
MODEL=sentence-transformers/all-MiniLM-L6-v2
```

### Performance Tuning

```python
# Document Processing
CHUNK_SIZE=1000              # Increase for longer context
CHUNK_OVERLAP=200            # 20% overlap recommended

# Retrieval
TOP_K_DOCS=4                 # Number of documents
TOP_K_TRIPLES=5              # Number of graph triples

# Graph
MAX_NODES_FOR_LINKING=1000   # Auto-linking limit
CACHE_EMBEDDINGS=True        # Enable embedding cache
```

---

## 📚 API Documentation

### Core Modules

#### `tools.document_processor`

```python
class DocumentProcessor:
    """Production-grade document processor."""

    def process_folder(self, folder: str) -> Tuple[List[Document], ProcessingStats]:
        """
        Process all documents in a folder.

        Args:
            folder: Path to folder containing documents

        Returns:
            Tuple of (document chunks, processing statistics)
        """
```

#### `tools.rag_engine`

```python
def run_rag_pipeline(
    query: str,
    k: int = 4,
    context_mode: str = "Public KB",
    user_profile: Optional[Dict] = None
) -> Dict[str, Any]:
    """
    Run standard RAG pipeline.

    Args:
        query: User question
        k: Number of documents to retrieve
        context_mode: Knowledge base selection
        user_profile: Optional user preferences

    Returns:
        Dictionary with answer, sources, and metadata
    """
```

#### `tools.hybrid_rag`

```python
def run_hybrid_rag(
    query: str,
    top_k_docs: int = 4,
    top_k_triples: int = 5,
    use_semantic_search: bool = True,
    user_profile: Optional[Dict] = None
) -> Dict[str, Any]:
    """
    Run hybrid RAG combining vector + graph retrieval.

    Args:
        query: User question
        top_k_docs: Number of documents
        top_k_triples: Number of graph triples
        use_semantic_search: Enable semantic graph search
        user_profile: Optional user preferences

    Returns:
        Dictionary with answer, sources, triples, and metadata
    """
```

### Data Models

```python
@dataclass
class ProcessingStats:
    """Document processing statistics."""
    total_files: int
    successful_files: int
    failed_files: int
    total_pages: int
    total_chunks: int
    errors: List[Dict[str, str]]

@dataclass
class MergeResult:
    """Graph merge result."""
    nodes_added: int
    edges_added: int
    edges_skipped: int
    total_nodes: int
    total_edges: int
    merge_timestamp: str

@dataclass
class UserPreferences:
    """User profile preferences."""
    preferred_files: List[str]
    preferred_context_mode: str
    preferred_tone: str
    preferred_format: str
    feedback_summary: Dict[str, int]
    interaction_count: int
```

---

## ⚡ Performance

### Benchmarks

| Operation                       | Time    | Notes              |
| ------------------------------- | ------- | ------------------ |
| Document Upload (10MB PDF)      | ~2-3s   | Includes chunking  |
| Vector Embedding (1000 chunks)  | ~5-8s   | HuggingFace model  |
| Triple Extraction (20 chunks)   | ~30-45s | LLM-dependent      |
| Hybrid Query                    | ~3-5s   | Vector + Graph     |
| Graph Visualization (100 nodes) | ~1-2s   | Interactive render |

### Optimization Tips

1. **Enable Caching**

   ```python
   CACHE_EMBEDDINGS=True
   ```

2. **Batch Processing**

   ```python
   processor.process_folder(folder, batch_size=100)
   ```

3. **Limit Graph Size**

   ```python
   MAX_NODES_FOR_LINKING=1000
   ```

4. **Use Local Models**
   ```python
   EMBEDDING_MODEL=hf  # Faster than API calls
   ```

---

## 🌐 Deployment

### Docker Deployment

```dockerfile
FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

Build and run:

```bash
docker build -t rag-system .
docker run -p 8501:8501 -v $(pwd)/data:/app/data rag-system
```

### Cloud Deployment

#### Streamlit Cloud

1. Push to GitHub
2. Connect at [streamlit.io/cloud](https://streamlit.io/cloud)
3. Add secrets in dashboard
4. Deploy!

#### AWS/GCP/Azure

- Use Docker container
- Configure load balancer
- Set up persistent storage
- Add monitoring

### Production Checklist

- [ ] Set up monitoring (Prometheus, Grafana)
- [ ] Configure logging aggregation
- [ ] Enable SSL/TLS
- [ ] Set up backups
- [ ] Add rate limiting
- [ ] Implement authentication
- [ ] Configure CI/CD pipeline

---

## 🧪 Testing

### Run Tests

```bash
# All tests
pytest

# Specific module
pytest tests/test_document_processor.py

# With coverage
pytest --cov=tools --cov-report=html
```

### Test Structure

```
tests/
├── test_document_processor.py
├── test_vector_store.py
├── test_graph_store.py
├── test_rag_engine.py
├── test_hybrid_rag.py
└── test_integration.py
```

---

## 🤝 Contributing

We welcome contributions! Please follow these guidelines:

### Development Setup

```bash
# Clone and install dev dependencies
git clone https://github.com/yourusername/rag-knowledge-system.git
cd rag-knowledge-system
pip install -r requirements-dev.txt

# Install pre-commit hooks
pre-commit install
```

### Code Standards

- **Style**: Black formatter, isort
- **Type Hints**: Required for all functions
- **Docstrings**: Google style
- **Tests**: Minimum 80% coverage

### Pull Request Process

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open Pull Request

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

### Technologies Used

- **LangChain** - LLM orchestration framework
- **Streamlit** - Web application framework
- **ChromaDB** - Vector database
- **NetworkX** - Graph processing
- **OpenAI** - GPT models
- **Groq** - Fast LLM inference
- **HuggingFace** - Embeddings and models

### Inspiration

This project builds upon research in:

- Retrieval-Augmented Generation (RAG)
- Knowledge Graph Construction
- Semantic Search Technologies

---

## 📞 Support

### Documentation

- **Full Docs**: [docs.example.com](https://docs.example.com)
- **API Reference**: [api.example.com](https://api.example.com)
- **Tutorials**: [tutorials.example.com](https://tutorials.example.com)

### Community

- **Discord**: [discord.gg/rag-system](https://discord.gg/rag-system)
- **GitHub Issues**: [Report bugs](https://github.com/yourusername/rag-knowledge-system/issues)
- **Email**: support@example.com

---

## 🗺️ Roadmap

### Version 1.1 (Q1 2024)

- [ ] Multi-language support
- [ ] Advanced graph algorithms
- [ ] Real-time collaboration

### Version 2.0 (Q2 2024)

- [ ] Neo4j integration
- [ ] Fine-tuned models
- [ ] Enterprise SSO

### Version 3.0 (Q3 2024)

- [ ] Multi-modal support (images, audio)
- [ ] Federated learning
- [ ] Cloud-native architecture

---

<div align="center">

**Built with ❤️ by the RAG Knowledge System Team**

[⭐ Star us on GitHub](https://github.com/yourusername/rag-knowledge-system) | [📖 Read the Docs](https://docs.example.com) | [🐛 Report Bug](https://github.com/yourusername/rag-knowledge-system/issues)

</div>
