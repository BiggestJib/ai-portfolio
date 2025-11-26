# 🚀 OpsMind Streamlit UI

Beautiful, interactive web interface for OpsMind MCP Server

## 🎯 Features

- **💬 AI Chat Interface** - Talk to your infrastructure using Groq/Gemini
- **📊 Real-Time Monitoring** - Live dashboards with Docker & Database metrics
- **📝 Audit Trail** - Complete history of all actions taken
- **🎨 Premium Design** - Modern glassmorphism UI with animations
- **⚡ Blazing Fast** - Powered by Groq (70+ tokens/second)

## 🚀 Quick Start

### 1. Install Dependencies

```bash
cd ui
pip install -r requirements.txt
```

### 2. Get FREE Groq API Key

1. Go to: https://console.groq.com
2. Sign up (free)
3. Create an API key
4. Copy it!

### 3. Run the UI

```bash
streamlit run app.py
```

The UI will open at: **http://localhost:8501**

## 📸 Screenshot

The UI includes:
- **Sidebar:** API key input, model selection, system status
- **Chat Tab:** Interactive AI conversation
- **Monitoring Tab:** Real-time charts and metrics
- **Audit Tab:** Complete activity logs
- **Tools Tab:** List of all available MCP tools

## 🎨 Design Features

✅ Gradient backgrounds  
✅ Animated metrics  
✅ Real-time charts (Plotly)  
✅ Chat bubbles with syntax highlighting  
✅ Responsive layout  
✅ Dark mode compatible  

## 🔑 Why Groq?

- **FREE** - No credit card required
- **FAST** - 70+ tokens/second (vs Claude's ~20)
- **POWERFUL** - Llama 3.3 70B model
- **GENEROUS** - 14,400 requests/day free tier

## 💡 Example Prompts

Try asking:

- "Check the health of all Docker containers"
- "Show me slow database queries"
- "What containers are running?"
- "Restart the failing-service container"
- "Send me a summary of system status"

## 🛠️ Tech Stack

- **Frontend:** Streamlit
- **LLM:** Groq (Llama 3.3 70B)
- **Charts:** Plotly
- **Styling:** Custom CSS with gradients

---

Built with ❤️ by Olaosebikan Ajibola
