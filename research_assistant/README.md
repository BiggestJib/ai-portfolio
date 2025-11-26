# 🧠 Multi-Agent Research Assistant

> **Autonomous Research Squad Powered by LangGraph & AutoGen**
> *Orchestrating a team of AI agents to search, summarize, and present deep research reports.*

[![LangGraph](https://img.shields.io/badge/LangGraph-Orchestration-blue?style=for-the-badge)](https://langchain-ai.github.io/langgraph/)
[![AutoGen](https://img.shields.io/badge/AutoGen-Multi_Agent-purple?style=for-the-badge)](https://microsoft.github.io/autogen/)
[![Groq](https://img.shields.io/badge/Groq-LPU_Inference-orange?style=for-the-badge)](https://groq.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)](https://streamlit.io/)

This project is a **multi-agent research assistant** powered by LangGraph, AutoGen, and Groq LLMs. It takes in a research query, uses agents to search the web, summarize results, format them, and optionally export a beautiful PDF report – all automated using a modular agent architecture.

🚀 Demo Flow 1. User enters a research query (or picks a sample). 2. Agents are orchestrated via LangGraph:
• SearchAgent uses web tools to search the query.
• SummarizerAgent creates a concise Markdown summary.
• PresenterAgent formats the output for display.
• ExporterAgent converts it to PDF (optional). 3. Output is displayed in Streamlit and optionally downloadable.

⸻

📦 Tech Stack

Layer Tool/Library
UI 🧩 Streamlit
Agents 🧠 AutoGen
Orchestration 🔁 LangGraph
Language Model ⚡ Groq LLMs
PDF Export 📝 ReportLab or FPDF
Search Tool 🌐 Tavily / Serper.dev
Env Config 📄 dotenv

⸻

🗂️ Project Structure

multi_agent_research_assistant/
│
├── agents/
│ ├── search_agent.py # Uses Groq + Tavily to search web
│ ├── summarizer_agent.py # Summarizes results in Markdown
│ ├── presenter_agent.py # Formats final output
│ └── exporter_agent.py # (Optional) Exports Markdown to PDF
│
├── tools/
│ └── export_tool.py # Uses ReportLab or FPDF to create PDF
│
├── graph/
│ └── langgraph_builder.py # LangGraph workflow setup
│
├── app.py # Streamlit UI entrypoint
├── .env # API keys & model config
└── README.md # You're here

⸻

🔐 .env Configuration

Make sure to create a .env file at the root:

# Required

GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=llama3-70b-8192

# Optional

TAVILY_API_KEY=your_tavily_key
MODEL_PROVIDER=groq

⸻

✅ Example Queries

You can try these out directly from the Streamlit UI:
• 🤖 Top Open Source LLMs
• 🔐 AI Safety Trends
• 💼 How Businesses Use AI

⸻

📄 Sample Output
• Formatted Markdown summary displayed in Streamlit
• Optional clean PDF download with title, AI summary, and timestamp
• Supports Unicode-safe rendering and emoji stripping

⸻

▶️ How to Run

1. Install Dependencies

pip install -r requirements.txt

If you’re using ReportLab for rich PDF export, also ensure:

pip install reportlab markdown2

2. Set Environment Variables

Create .env as shown above.

3. Run the App

streamlit run app.py

⸻

⚙️ Supported Models

Provider Model Notes
Groq llama3-70b-8192 Best for tool use & fast inference
OpenAI gpt-4-turbo Fully supported (optional)
Ollama Local models (manual) Optional if using local inference

⸻

🧠 Architecture

flowchart LR
A[User Input] --> B[LangGraph Orchestrator]
B --> C[SearchAgent]
C --> D[SummarizerAgent]
D --> E[PresenterAgent]
E --> F[ExporterAgent (PDF)]
F --> G[Streamlit UI Display]

⸻

📂 Future Ideas
• Add RAG with vector store
• Add voice query input
• Export to Markdown + PDF
• Add chat history memory
• Use LangSmith for trace visualization

⸻

👨‍💻 Author

Built by Olaosebikan Ajibola Peter.
Inspired by multi-agent systems and Groq tool-based LLMs.
