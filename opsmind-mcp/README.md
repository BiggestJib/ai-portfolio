# 🤖 OpsMind: AI-Powered Autonomous SRE

**An intelligent infrastructure automation system that uses AI to monitor, diagnose, and automatically heal server issues—reducing downtime and saving engineering hours.**

![TypeScript](https://img.shields.io/badge/TypeScript-007ACC?style=for-the-badge&logo=typescript&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-316192?style=for-the-badge&logo=postgresql&logoColor=white)

> **Portfolio Project by Olaosebikan Ajibola**  
> *Demonstrating: Full-Stack Development, DevOps, AI Integration, System Architecture*

---

## 📖 What is OpsMind?

OpsMind is an **AI-powered Site Reliability Engineering (SRE) assistant** that:

- **Monitors** your Docker containers and PostgreSQL databases in real-time
- **Detects** failures, performance issues, and anomalies automatically  
- **Heals** crashed services with intelligent retry logic (exponential backoff + circuit breakers)
- **Responds** to natural language commands via AI chat interface
- **Alerts** your team through Slack/Discord webhooks

**Think of it as:** A robot SRE that watches your infrastructure 24/7 and fixes problems before you even wake up.

### The Problem It Solves

**Without OpsMind:**
- 💤 Server crashes at 3 AM → You get paged → You manually restart → Lost sleep + downtime
- 🔥 Database connection pool exhausted → App is down → Manual investigation required
- 📊 No visibility into resource usage → Reactive firefighting → Expensive incidents

**With OpsMind:**
- ✅ Server crashes → Auto-detected and restarted in <10 seconds → You sleep peacefully
- ✅ Performance issues → Real-time alerts + AI diagnosis → Proactive fixes
- ✅ Full observability → Live dashboards + metrics → Prevent issues before they happen


## 🎯 Key Features

### 1. 🤖 Auto-Healing System (Senior-Level)

Automatically detects and repairs failed containers with production-grade error handling:

```
Container Fails → Auto-Detected (5s) → Exponential Backoff → Restart
                                    ↓
                        ⏰ 10s → 20s → 40s (max 3 attempts)
                                    ↓
                        ✅ Success → Reset counter after 60s stability
```

**Features:**
- Exponential backoff prevents "thundering herd" 
- Circuit breaker pattern stops cascade failures
- Maximum retry limits (3 attempts)
- 60-second stability check before reset
- Full event audit trail

**Code:** [`ui/auto_healing.py`](./ui/auto_healing.py) - 180 lines

### 2. 📊 Live Performance Monitoring

Real-time metrics collection with Prometheus-like architecture:

- **Time-series data** - 30-minute retention in circular buffers
- **5-second intervals** - Live CPU, Memory, Network I/O
- **Smart alerts** - Threshold-based warnings (CPU >80%, Memory >85%)
- **Historical graphs** - Interactive Plotly visualizations
- **Container-level stats** - Per-container resource usage

**Code:** [`ui/metrics_collector.py`](./ui/metrics_collector.py) - 200 lines

### 3. 💬 AI Chat Interface (Groq-Powered)

Talk to your infrastructure using natural language:

**Examples:**
- "What containers are running?" → Lists all with status
- "Turn off the database" → Stops PostgreSQL container
- "Restart the demo app" → Restarts nginx
- "Check database health" → Shows connections, size, slow queries
- "Is anything broken?" → Scans for issues

**Powered by:** Groq (llama-3.3-70b) - 70+ tokens/second, FREE tier

### 4. 🎨 Interactive Dashboard

Professional Streamlit UI with:

- **Auto-Healing Controls** - Start/Stop autonomous repair
- **Live Metrics Graphs** - CPU & Memory over time
- **Container Resource Charts** - Per-container usage bars
- **Active Alerts Panel** - Real-time warnings with severity
- **Healing Event Log** - Auto-repair operation history

### 5. 🐳 Docker Operations

Complete container lifecycle management:

| Operation | Command Example | What It Does |
|-----------|----------------|--------------|
| List | `list_containers()` | Shows all containers + status |
| Health Check | `check_container_health(name)` | Detailed container info |
| Stop | `stop_container(name)` | Gracefully stops container |
| Start | `start_container(name)` | Starts stopped container |
| Restart | `restart_container(name)` | Restart with health check |
| Logs | `stream_logs(name)` | Real-time log streaming |

### 6. 🗄️ PostgreSQL Diagnostics

Database health monitoring and optimization:

- **Connection Health** - Active connections vs. pool size
- **Slow Query Detection** - Find queries >5 seconds
- **Table Size Analysis** - Disk usage per table
- **Database Metrics** - Size, connections, performance stats

### 7. 🔔 Notifications

Smart alerting via webhooks:

- **Slack Integration** - Rich messages with severity colors
- **Discord Support** - Embedded alerts with timestamps
- **Incident Severity** - Low, Medium, High, Critical
- **Auto-Resolution** - Sends "fixed" notification when healed

---

## 🏗️ Architecture

### System Design

```
┌─────────────────────────────────────────────────┐
│         Streamlit UI (Python)                   │
│  Chat | Monitoring | Auto-Healing | Alerts      │
└────────────────┬────────────────────────────────┘
                 │
                 │ HTTP/MCP Protocol
                 │
┌────────────────▼────────────────────────────────┐
│         MCP Server (TypeScript)                 │
│  Tools | Resources | Prompts | Metrics          │
└────────┬────────────┬───────────┬───────────────┘
         │            │           │
    ┌────▼────┐  ┌───▼────┐  ┌──▼─────┐
    │ Docker  │  │ Postgres│  │ Webhooks│
    │  API    │  │   SQL   │  │  HTTP  │
    └─────────┘  └─────────┘  └────────┘
```

### Senior-Level Patterns

**Event-Driven Architecture**
- Auto-healing monitors containers via polling (5s interval)
- Emits events on failure detection → triggers restart workflow
- Publishes metrics to time-series buffers → consumed by UI

**Error Handling & Resilience**
- **Circuit Breakers** - Prevent cascade failures in Docker/DB services
- **Exponential Backoff** - 10s × 2^attempt with max 3 retries
- **Graceful Degradation** - System remains functional even if components fail

**Performance Optimization**
- **Circular Buffers** - O(1) time-series data insertion
- **Zero-Copy Metrics** - In-memory storage, no disk I/O
- **Concurrent Collection** - Non-blocking threads for metric gathering

See [`ARCHITECTURE.md`](./ARCHITECTURE.md) for detailed diagrams and explanations.

---

## 🚀 Quick Start

### Prerequisites

- **Node.js** 18+ (for MCP server)
- **Python** 3.10+ (for UI)
- **Docker** Desktop running
- **PostgreSQL** 14+ (or use Docker Compose)

### 1. Setup MCP Server (TypeScript)

```bash
cd opsmind-mcp

# Install dependencies
npm install

# Create .env file
cp env.example .env
# Edit .env with your configuration

# Build TypeScript
npm run build

# Test compilation
npm run dev
```

### 2. Setup UI (Python/Streamlit)

```bash
cd ui

# Install dependencies
pip install -r requirements.txt

# Get FREE Groq API Key
# Visit: https://console.groq.com
# Copy your API key

# Run dashboard
streamlit run app.py
```

### 3. Start Test Environment

```bash
# Start PostgreSQL + demo containers
docker-compose up -d

# Verify containers are running
docker ps
```

### 4. Open Dashboard

Navigate to: **http://localhost:8502**

---

## 🎬 Demo & Usage

### Try These Commands in the Chat:

1. **"What containers are running?"**
   ```
   ✅ Found 3 containers:
   • opsmind-postgres - Status: running
   • opsmind-demo-app - Status: running
   • opsmind-failing-service - Status: running
   ```

2. **"Check database health"**
   ```
   Database Status: ✅ Healthy
   📊 Database: opsmind_test
   💾 Size: 7516 kB
   🔌 Active Connections: 1/100
   ```

3. **"Turn off the database"**
   ```
   ✅ Container 'opsmind-postgres' stopped successfully
   ```

4. **"Start auto-healing"**
   - Go to Monitoring tab
   - Click "🤖 Start Auto-Healing"
   - Watch it automatically restart failed containers

---

## 📁 Project Structure

```
opsmind-mcp/
├── src/                    # TypeScript MCP Server
│   ├── index.ts           # Main server entry (680 lines)
│   ├── services/
│   │   ├── docker.ts      # Docker SDK integration
│   │   ├── database.ts    # PostgreSQL client
│   │   ├── notifications.ts # Slack/Discord webhooks
│   │   ├── audit.ts       # Audit logging service
│   │   └── metrics.ts     # Metrics collection
│   ├── utils/
│   │   ├── resilience.ts  # Circuit breaker + retry
│   │   ├── logger.ts      # Winston structured logging
│   │   └── config.ts      # Environment config
│   └── types/             # TypeScript definitions
│
├── ui/                     # Python Streamlit UI
│   ├── app.py             # Main dashboard (650 lines)
│   ├── auto_healing.py    # Auto-healing service
│   └── metrics_collector.py # Metrics collector
│
├── docker-compose.yml      # Test environment
├── package.json           # Node dependencies
├── tsconfig.json          # TypeScript config
├── ARCHITECTURE.md        # System design docs
└── README.md              # This file
```

**Total Lines of Code:** ~3,500 lines across 14 production files

---

## 🛠️ Tech Stack

### Backend (MCP Server)
- **TypeScript** - Type-safe backend with strict mode
- **Node.js** - Runtime environment
- **Dockerode** - Docker Engine API client
- **pg** - PostgreSQL client
- **Winston** - Structured logging with rotation
- **Zod** - Runtime schema validation

### Frontend (Dashboard)
- **Python** - Main language
- **Streamlit** - Interactive web UI
- **Plotly** - Real-time charts and graphs
- **Groq SDK** - Fast LLM inference (70 tokens/sec)
- **psutil** - System metrics collection

### Infrastructure
- **Docker** - Container orchestration
- **PostgreSQL** - Database monitoring target
- **Docker Compose** - Multi-container test environment

### AI & Integrations
- **MCP Protocol** - Model Context Protocol (Nov 2024)
- **Groq API** - Llama 3.3 70B model
- **Slack/Discord** - Webhook notifications

---

## 📊 Performance Metrics

| Metric | Value |
|--------|-------|
| Auto-healing detection time | <5 seconds |
| Container restart latency | <10 seconds |
| LLM response time (Groq) | <2 seconds |
| Metrics collection interval | 5 seconds |
| Time-series retention | 30 minutes |
| Docker API latency | <100ms |
| Database query time | <50ms |

---

## 🎓 What This Project Demonstrates

### For Software Engineers
✅ **Full-Stack Development** - TypeScript backend + Python frontend  
✅ **API Integration** - Docker SDK, PostgreSQL, Groq LLM, Webhooks  
✅ **Error Handling** - Circuit breakers, retry logic, graceful degradation  
✅ **Testing** - Type safety, runtime validation, error scenarios  
✅ **Code Quality** - Modular design, separation of concerns, documentation

### For DevOps Engineers
✅ **Infrastructure as Code** - Docker Compose, health checks  
✅ **Observability** - Metrics, logs, audit trails  
✅ **Automation** - Auto-healing, event-driven workflows  
✅ **Resilience** - Circuit breakers, exponential backoff  
✅ **Monitoring** - Real-time dashboards, alerting

### For System Architects
✅ **Event-Driven Design** - Publisher/subscriber pattern  
✅ **Microservices** - Decoupled services, API boundaries  
✅ **Scalability** - Time-series data, circular buffers  
✅ **Performance** - Concurrent collection, zero-copy metrics  
✅ **Security** - Audit logging, input validation, safety checks

---

## 🤝 Contributing

This is a portfolio project, but feedback and suggestions are welcome!

**If you're a hiring manager:** I'd love to discuss how these patterns apply to your infrastructure challenges.

**If you're a developer:** Feel free to fork and experiment with the code.

---

## 📄 License

MIT License - See [LICENSE](./LICENSE)

---

## 👤 Author

**Olaosebikan Ajibola**

- **GitHub:** [@BiggestJib](https://github.com/BiggestJib)
- **Portfolio:** [ai-portfolio](https://github.com/BiggestJib/ai-portfolio)
- **Project:** OpsMind - AI SRE Assistant

Built with ❤️ to demonstrate full-stack engineering, DevOps automation, and AI integration skills.

---

## 🔗 Related Documentation

- [ARCHITECTURE.md](./ARCHITECTURE.md) - Detailed system design and patterns
- [CHANGELOG.md](./CHANGELOG.md) - Version history and feature additions
- [ui/README.md](./ui/README.md) - Streamlit UI setup guide

---

**⭐ If this project helped you understand production-grade infrastructure automation, please star the repository!**
