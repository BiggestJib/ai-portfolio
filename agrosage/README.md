# 🌾 AgroSage AI: Production-Grade Agricultural Intelligence

> **Advanced Multi-Modal AI System for Crop Disease Diagnosis & Animal Health Assessment**
> *Combines Computer Vision, RAG Agents, and Real-Time Weather Data for Precision Farming.*

[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)](https://streamlit.io/)
[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://python.langchain.com/)
[![Computer Vision](https://img.shields.io/badge/Computer_Vision-Transformers-orange?style=for-the-badge)](https://huggingface.co/)

## 🎯 Executive Summary

**AgroSage AI** is not just a chatbot; it's a **comprehensive diagnostic platform** engineered for agricultural use cases. It orchestrates multiple AI models to solve complex problems:

1.  **👁️ Computer Vision:** Instantly detects crop diseases and animal health issues from images.
2.  **🧠 Dual RAG System:** Retrieves scientific knowledge from a curated vector database of agricultural research.
3.  **🤖 Agentic Workflow:** Autonomous agents (CropAgent, AnimalAgent) synthesize vision data, weather conditions, and user symptoms to provide actionable treatment plans.

## ✨ Key Features

### 1. 🔬 Advanced Crop Diagnostics
*   **Visual Disease Detection:** Uses fine-tuned Transformer models to identify pathogens (e.g., Blight, Rust, Spot).
*   **Symptom Analysis:** Correlates visual findings with text-based symptom descriptions.
*   **Environmental Context:** Integrates real-time weather data (humidity, temp) to validate disease probability.

### 2. 🐄 Veterinary Health Assessment
*   **Multi-Modal Analysis:** Analyzes animal images for physical signs of illness (posture, eyes, coat).
*   **Triage System:** Determines urgency levels (Routine vs. Emergency) and suggests immediate first aid.
*   **Differential Diagnosis:** Generates a ranked list of potential conditions based on symptoms and history.

### 3. 🏗️ Production Architecture
*   **Factory Pattern:** Modular model loading for easy swapping of LLM providers (Groq, OpenAI, Anthropic).
*   **Robust Error Handling:** Graceful degradation and user feedback loops.
*   **Session State Management:** Persists diagnosis context across the user journey.

## 🛠️ Tech Stack

| Component | Technology |
| :--- | :--- |
| **Orchestration** | LangChain, Python |
| **Frontend** | Streamlit (Custom CSS & Components) |
| **Vision Models** | PyTorch, Transformers (HuggingFace) |
| **LLMs** | Groq (Llama 3), OpenAI (GPT-4), Anthropic (Claude 3) |
| **Vector DB** | ChromaDB (RAG Knowledge Base) |
| **External APIs** | OpenWeatherMap |

## 🚀 Quick Start

### Prerequisites
*   Python 3.9+
*   API Keys (Groq, OpenAI, or Anthropic)

### Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/yourusername/agrosage.git
    cd agrosage
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Configure Environment:**
    Create a `.env` file:
    ```bash
    GROQ_API_KEY=your_key
    OPENAI_API_KEY=your_key
    WEATHER_API_KEY=your_key
    ```

4.  **Run the Application:**
    ```bash
    streamlit run app.py
    ```

## 🧠 System Architecture

```mermaid
graph TD
    User[User Input] --> UI[Streamlit UI]
    UI --> Router{Input Type}
    
    Router -->|Image| Vision[Vision Model Factory]
    Router -->|Text| Agent[Agent Orchestrator]
    
    Vision -->|Embeddings| RAG[Dual RAG System]
    Agent -->|Query| RAG
    
    RAG -->|Context| LLM[LLM Inference (Groq/GPT-4)]
    Weather[Weather API] -->|Data| LLM
    
    LLM -->|Diagnosis| Report[Final Report Generator]
    Report --> UI
```

## 🤝 Contributing

We welcome contributions! Please see `CONTRIBUTING.md` for details on how to submit a Pull Request.

## 📄 License

MIT License. See `LICENSE` for more information.
