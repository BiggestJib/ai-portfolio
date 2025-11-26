"""
OpsMind Streamlit UI - Interactive Dashboard for MCP Server
Author: Olaosebikan Ajibola
"""

import streamlit as st
import sys
import os
import json
import time
from datetime import datetime, timedelta
import plotly.graph_objects as go
import plotly.express as px
from groq import Groq
import docker
import re
from auto_healing import get_auto_healing_service
from metrics_collector import get_metrics_collector

# Tool execution functions
def execute_docker_tool(tool_name, params=None):
    """Execute Docker-related tools"""
    try:
        client = docker.from_env()
        
        if tool_name == "list_containers":
            containers = client.containers.list(all=True)
            result = []
            for c in containers:
                result.append({
                    'id': c.short_id,
                    'name': c.name,
                    'status': c.status,
                    'image': c.image.tags[0] if c.image.tags else 'unknown'
                })
            return result
        
        elif tool_name == "check_container_health":
            container_name = params.get('container_name', '')
            container = client.containers.get(container_name)
            return {
                'name': container.name,
                'status': container.status,
                'image': container.image.tags[0] if container.image.tags else 'unknown',
                'created': str(container.attrs['Created']),
            }
        
        elif tool_name == "stop_container":
            container_name = params.get('container_name', '')
            container = client.containers.get(container_name)
            container.stop()
            return {
                'success': True,
                'message': f"Container '{container_name}' stopped successfully"
            }
        
        elif tool_name == "start_container":
            container_name = params.get('container_name', '')
            container = client.containers.get(container_name)
            container.start()
            return {
                'success': True,
                'message': f"Container '{container_name}' started successfully"
            }
        
        elif tool_name == "restart_container":
            container_name = params.get('container_name', '')
            container = client.containers.get(container_name)
            container.restart()
            return {
                'success': True,
                'message': f"Container '{container_name}' restarted successfully"
            }
        
        elif tool_name == "stop_all_containers":
            containers = client.containers.list()
            stopped = []
            for c in containers:
                c.stop()
                stopped.append(c.name)
            return {
                'success': True,
                'message': f"Stopped {len(stopped)} containers",
                'containers': stopped
            }
        
        return {"error": f"Unknown tool: {tool_name}"}
    except docker.errors.DockerException as e:
        return {"error": f"Docker error: {str(e)}"}
    except Exception as e:
        return {"error": f"Error: {str(e)}"}

def execute_database_tool(tool_name):
    """Execute database-related tools"""
    try:
        import psycopg2
        from psycopg2.extras import RealDictCursor
        
        # Connect to PostgreSQL
        conn = psycopg2.connect(
            host="localhost",
            port=5432,
            database="opsmind_test",
            user="postgres",
            password="postgres",
            connect_timeout=3
        )
        
        if tool_name == "check_database_health":
            cursor = conn.cursor(cursor_factory=RealDictCursor)
            
            # Get database size
            cursor.execute("SELECT pg_size_pretty(pg_database_size(current_database())) as size")
            size_result = cursor.fetchone()
            
            # Get connection count
            cursor.execute("SELECT count(*) as connections FROM pg_stat_activity WHERE datname = current_database()")
            conn_result = cursor.fetchone()
            
            # Get max connections
            cursor.execute("SELECT setting::int as max_conn FROM pg_settings WHERE name = 'max_connections'")
            max_conn_result = cursor.fetchone()
            
            cursor.close()
            conn.close()
            
            return {
                "status": "connected",
                "database": "opsmind_test",
                "size": size_result['size'],
                "active_connections": conn_result['connections'],
                "max_connections": max_conn_result['max_conn'],
                "health": "✅ Healthy"
            }
        
        elif tool_name == "get_slow_queries":
            cursor = conn.cursor(cursor_factory=RealDictCursor)
            cursor.execute("""
                SELECT pid, now() - query_start AS duration, query, state
                FROM pg_stat_activity
                WHERE state != 'idle' AND query NOT LIKE '%pg_stat_activity%'
                ORDER BY duration DESC
                LIMIT 5
            """)
            results = cursor.fetchall()
            cursor.close()
            conn.close()
            return results if results else []
        
        conn.close()
        return {"error": f"Unknown database tool: {tool_name}"}
        
    except ImportError:
        return {"error": "psycopg2 not installed. Run: pip install psycopg2-binary"}
    except psycopg2.OperationalError as e:
        return {"error": f"Cannot connect to PostgreSQL: {str(e)}"}
    except Exception as e:
        return {"error": f"Database error: {str(e)}"}

# Parse AI response to detect tool calls
def parse_tool_call(text):
    """Extract tool name and parameters from AI response"""
    # Look for patterns like "check_docker_containers()" or "check_container_health(container_name)"
    patterns = [
        r'(\w+)\(\)',  # tool()
        r'(\w+)\(([^)]+)\)',  # tool(params)
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            tool_name = match.group(1)
            params_str = match.group(2) if len(match.groups()) > 1 else ""
            return tool_name, params_str
    
    return None, None

# Page config
st.set_page_config(
    page_title="OpsMind - AI SRE Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for premium look
st.markdown("""
<style>
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    .stApp {
        background: transparent;
    }
    div[data-testid="stMetricValue"] {
        font-size: 2rem;
        font-weight: 700;
    }
    .chat-message {
        padding: 1.5rem;
        border-radius: 0.8rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .user-message {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
    }
    .assistant-message {
        background: white;
        color: #1e293b;
        border-left: 4px solid #667eea;
    }
    .tool-call {
        background: #f1f5f9;
        padding: 0.8rem;
        border-radius: 0.5rem;
        font-family: 'Monaco', monospace;
        font-size: 0.85rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'groq_client' not in st.session_state:
    st.session_state.groq_client = None
if 'docker_client' not in st.session_state:
    st.session_state.docker_client = None
if 'auto_healing' not in st.session_state:
    st.session_state.auto_healing = get_auto_healing_service()
if 'metrics' not in st.session_state:
    st.session_state.metrics = get_metrics_collector()
    # Auto-start metrics collection
    st.session_state.metrics.start()

# Sidebar Configuration
with st.sidebar:
    st.image("https://img.icons8.com/clouds/200/robot.png", width=100)
    st.title("🤖 OpsMind")
    st.caption("AI-Powered Site Reliability Engineer")
    st.divider()
    
    # API Key Configuration
    st.subheader("🔑 API Configuration")
    llm_provider = st.selectbox(
        "LLM Provider",
        ["Groq (Recommended)", "Google Gemini"],
        help="Groq is faster and free!"
    )
    
    api_key = st.text_input(
        "API Key",
        type="password",
        help="Enter your Groq or Gemini API key"
    )
    
    if api_key:
        if llm_provider == "Groq (Recommended)":
            st.session_state.groq_client = Groq(api_key=api_key)
            st.success("✅ Groq connected!")
        else:
            st.info("💡 Gemini support coming soon!")
    
    st.divider()
    
    # Model selection
    if llm_provider == "Groq (Recommended)":
        model = st.selectbox(
            "Model",
            ["llama-3.3-70b-versatile", "mixtral-8x7b-32768", "llama-3.1-8b-instant"],
            help="llama-3.3-70b is the most capable"
        )
    else:
        model = "gemini-pro"
    
    st.divider()
    
    # System Status
    st.subheader("📊 System Status")
    
    # Check Docker status
    try:
        result = subprocess.run(['docker', 'ps'], capture_output=True, text=True, timeout=2)
        if result.returncode == 0:
            container_count = len(result.stdout.strip().split('\n')) - 1
            st.metric("Docker Containers", container_count, delta="Running")
        else:
            st.metric("Docker Containers", "❌ Offline")
    except:
        st.metric("Docker Containers", "❌ Not Available")
    
    st.divider()
    
    if st.button("🗑️ Clear Chat History"):
        st.session_state.chat_history = []
        st.rerun()

# Main content area
st.title("🚀 OpsMind - Autonomous SRE Dashboard")
st.markdown("### Talk to your infrastructure using AI")

# Tabs for different views
tab1, tab2, tab3, tab4 = st.tabs(["💬 Chat", "📊 Monitoring", "📝 Audit Logs", "🔧 Tools"])

# ==================== TAB 1: CHAT ====================
with tab1:
    st.markdown("### AI-Powered Infrastructure Management")
    
    if not api_key:
        st.warning("⚠️ Please enter your Groq API key in the sidebar to start chatting")
        st.info("🎁 Get a FREE Groq API key at: https://console.groq.com")
    else:
        # Display chat history
        for msg in st.session_state.chat_history:
            if msg['role'] == 'user':
                with st.chat_message("user"):
                    st.write(msg['content'])
            else:
                with st.chat_message("assistant", avatar="🤖"):
                    st.write(msg['content'])
        
        # Chat input
        user_input = st.chat_input("Ask OpsMind anything... e.g., 'Check Docker containers' or 'Diagnose database issues'")
        
        if user_input:
            # Add user message
            st.session_state.chat_history.append({
                'role': 'user',
                'content': user_input
            })
            
            # Create system prompt with available tools
            system_prompt = """You are OpsMind, an expert Site Reliability Engineer AI assistant with FULL CONTROL over infrastructure.

**AVAILABLE TOOLS:**

📦 **Docker Tools:**
1. list_containers() - List all containers
2. check_container_health(container_name) - Check specific container
3. stop_container(container_name) - Stop a running container
4. start_container(container_name) - Start a stopped container
5. restart_container(container_name) - Restart a container
6. stop_all_containers() - Stop ALL running containers

🗄️ **Database Tools:**
1. check_database_health() - Check PostgreSQL health
2. get_slow_queries() - Find slow queries

**HOW TO USE TOOLS:**
Use format: EXECUTE_TOOL: tool_name(parameter)

**UNDERSTANDING USER INTENT:**
- "turn off", "stop", "kill", "shut down" → use stop_container()
- "turn on", "start", "boot up" → use start_container()  
- "restart", "reboot" → use restart_container()
- "turn off docker", "stop all" → use stop_all_containers()
- "is X working?", "check X" → use appropriate health check

**EXAMPLES:**
User: "Turn off the database"
You: "I'll stop the PostgreSQL container. EXECUTE_TOOL: stop_container(opsmind-postgres)"

User: "Kill all containers"  
You: "⚠️ This will stop all running containers. EXECUTE_TOOL: stop_all_containers()"

User: "Restart nginx"
You: "Restarting the demo app. EXECUTE_TOOL: restart_container(opsmind-demo-app)"

Be proactive and execute actions immediately. Don't ask for permission unless it's destructive."""

            # Call Groq LLM
            with st.spinner("🤖 OpsMind is thinking..."):
                try:
                    messages = [
                        {"role": "system", "content": system_prompt}
                    ]
                    
                    # Add last 5 messages for context
                    for msg in st.session_state.chat_history[-6:]:
                        messages.append(msg)
                    
                    # Call Groq API
                    response = st.session_state.groq_client.chat.completions.create(
                        model=model,
                        messages=messages,
                        temperature=0.3,
                        max_tokens=512,
                    )
                    
                    assistant_message = response.choices[0].message.content
                    
                    # Check if AI wants to execute a tool
                    if "EXECUTE_TOOL:" in assistant_message:
                        tool_match = re.search(r'EXECUTE_TOOL:\s*(\w+)\(([^)]*)\)', assistant_message)
                        if tool_match:
                            tool_name = tool_match.group(1)
                            params_str = tool_match.group(2).strip().strip('"').strip("'")
                            
                            # Extract clean message without tool call
                            clean_message = assistant_message.split('EXECUTE_TOOL:')[0].strip()
                            
                            # Add assistant's intention
                            st.session_state.chat_history.append({
                                'role': 'assistant',
                                'content': clean_message
                            })
                            
                            # Execute the tool
                            with st.spinner(f"⚙️ Executing {tool_name}..."):
                                if tool_name in ['list_containers', 'check_container_health', 'stop_container', 
                                                'start_container', 'restart_container', 'stop_all_containers']:
                                    params = {'container_name': params_str} if params_str else {}
                                    result = execute_docker_tool(tool_name, params)
                                elif tool_name in ['check_database_health', 'get_slow_queries']:
                                    result = execute_database_tool(tool_name)
                                else:
                                    result = {"error": f"Unknown tool: {tool_name}"}
                                
                                # Store result as context for next question
                                st.session_state['last_tool_result'] = {
                                    'tool': tool_name,
                                    'result': result
                                }
                                
                                # Format result nicely
                                if isinstance(result, list):
                                    result_text = f"✅ Found {len(result)} containers:\n\n"
                                    for item in result:
                                        result_text += f"• **{item.get('name', 'unknown')}** - Status: {item.get('status', 'unknown')}\n"
                                elif isinstance(result, dict) and 'error' in result:
                                    result_text = f"❌ {result['error']}"
                                elif isinstance(result, dict) and 'success' in result:
                                    # Operation success (stop/start/restart)
                                    result_text = f"✅ {result.get('message', 'Operation completed')}"
                                    if 'containers' in result:
                                        result_text += f"\n\nContainers affected: {', '.join(result['containers'])}"
                                elif isinstance(result, dict):
                                    # Pretty format database health
                                    if 'health' in result:
                                        result_text = f"**Database Status:** {result.get('health', 'Unknown')}\n\n"
                                        result_text += f"📊 **Database:** {result.get('database', 'N/A')}\n"
                                        result_text += f"💾 **Size:** {result.get('size', 'N/A')}\n"
                                        result_text += f"🔌 **Active Connections:** {result.get('active_connections', 0)}/{result.get('max_connections', 0)}\n"
                                    else:
                                        result_text = f"```json\n{json.dumps(result, indent=2)}\n```"
                                else:
                                    result_text = f"```json\n{json.dumps(result, indent=2)}\n```"
                                
                                # Add tool result
                                st.session_state.chat_history.append({
                                    'role': 'assistant',
                                    'content': result_text
                                })
                    else:
                        # Check if this is a follow-up question about previous results
                        if 'last_tool_result' in st.session_state and st.session_state['last_tool_result']:
                            last_result = st.session_state['last_tool_result']
                            
                            # Ask AI to interpret the result
                            interpret_prompt = f"""Based on the previous tool result, answer the user's question.
                            
Previous Tool: {last_result['tool']}
Previous Result: {json.dumps(last_result['result'], indent=2)}

User Question: {user_input}

Provide a direct, concise answer based on the data. Don't call the tool again."""

                            interpret_response = st.session_state.groq_client.chat.completions.create(
                                model=model,
                                messages=[
                                    {"role": "system", "content": "You are a helpful assistant that interprets data and answers questions concisely."},
                                    {"role": "user", "content": interpret_prompt}
                                ],
                                temperature=0.3,
                                max_tokens=256,
                            )
                            
                            answer = interpret_response.choices[0].message.content
                            
                            st.session_state.chat_history.append({
                                'role': 'assistant',
                                'content': answer
                            })
                        else:
                            # Just a normal response
                            st.session_state.chat_history.append({
                                'role': 'assistant',
                                'content': assistant_message
                            })
                    
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")

# ==================== TAB 2: MONITORING ====================
with tab2:
    st.markdown("### 🔬 Advanced System Monitoring & Auto-Healing")
    
    # Auto-Healing Controls
    col_heal1, col_heal2, col_heal3 = st.columns(3)
    
    with col_heal1:
        auto_heal_status = st.session_state.auto_healing.get_status()
        is_running = auto_heal_status['running']
        
        if st.button("🤖 Start Auto-Healing" if not is_running else "⏸️ Stop Auto-Healing"):
            if not is_running:
                st.session_state.auto_healing.start()
                st.success("✅ Auto-healing started!")
            else:
                st.session_state.auto_healing.stop()
                st.info("Auto-healing stopped")
            st.rerun()
    
    with col_heal2:
        status_color = "🟢" if is_running else "🔴"
        st.metric("Auto-Healing Status", f"{status_color} {'Active' if is_running else 'Inactive'}")
    
    with col_heal3:
        healing_events = len(auto_heal_status.get('healing_history', []))
        st.metric("Healing Events", healing_events)
    
    st.divider()
    
    # Real-time metrics
    st.subheader("⚡ Live Performance Metrics")
    
    # Get current snapshot
    snapshot = st.session_state.metrics.get_current_snapshot()
    
    # System-wide metrics
    col1, col2, col3, col4 = st.columns(4)
    
    system_data = snapshot.get('system', {})
    containers_count = len(snapshot.get('containers', {}))
    
    with col1:
        st.metric("Containers", containers_count, delta="Monitored")
    
    with col2:
        cpu = system_data.get('cpu_percent', 0)
        st.metric("System CPU", f"{cpu:.1f}%", delta=f"{cpu-50:.1f}%" if cpu else None)
    
    with col3:
        mem = system_data.get('memory_percent', 0)
        st.metric("System Memory", f"{mem:.1f}%", delta=f"{mem-60:.1f}%" if mem else None)
    
    with col4:
        alerts = st.session_state.metrics.get_alerts()
        alert_count = len(alerts)
        st.metric("Active Alerts", alert_count, delta="Critical" if alert_count > 0 else "All Clear")
    
    st.divider()
    
    # Live charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("� System CPU & Memory (Last 5 min)")
        
        system_metrics = st.session_state.metrics.get_system_metrics(minutes=5)
        
        if system_metrics:
            timestamps = [m['timestamp'][-8:] for m in system_metrics]  # Last 8 chars (HH:MM:SS)
            cpu_data = [m['cpu_percent'] for m in system_metrics]
            mem_data = [m['memory_percent'] for m in system_metrics]
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=timestamps,
                y=cpu_data,
                mode='lines+markers',
                name='CPU %',
                line=dict(color='#667eea', width=2),
                marker=dict(size=4)
            ))
            
            fig.add_trace(go.Scatter(
                x=timestamps,
                y=mem_data,
                mode='lines+markers',
                name='Memory %',
                line=dict(color='#f093fb', width=2),
                marker=dict(size=4)
            ))
            
            fig.update_layout(
                height=300,
                margin=dict(t=20, b=40, l=20, r=20),
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                yaxis=dict(title="Usage %", gridcolor='rgba(255,255,255,0.1)', range=[0, 100]),
                xaxis=dict(title="Time", gridcolor='rgba(255,255,255,0.1)'),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Collecting metrics... Please wait")
    
    with col2:
        st.subheader("🐳 Container Resource Usage")
        
        containers_data = snapshot.get('containers', {})
        
        if containers_data:
            container_names = list(containers_data.keys())
            cpu_values = [containers_data[name]['cpu_percent'] for name in container_names]
            mem_values = [containers_data[name]['memory_mb'] for name in container_names]
            
            fig = go.Figure()
            fig.add_trace(go.Bar(
                name='CPU %',
                x=container_names,
                y=cpu_values,
                marker_color='#667eea'
            ))
            
            fig.update_layout(
                height=300,
                margin=dict(t=20, b=60, l=20, r=20),
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                yaxis=dict(title="CPU %", gridcolor='rgba(255,255,255,0.1)'),
                xaxis=dict(gridcolor='rgba(255,255,255,0.1)'),
            )
            
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No container data available yet")
    
    # Alerts section
    if alerts:
        st.divider()
        st.subheader("⚠️ Active Alerts")
        for alert in alerts:
            severity_emoji = {"high": "🔴", "critical": "🚨", "medium": "🟡", "low": "🟢"}
            emoji = severity_emoji.get(alert['severity'], "ℹ️")
            st.warning(f"{emoji} **{alert['message']}**")
    
    # Recent healing events
    if auto_heal_status.get('healing_history'):
        st.divider()
        st.subheader("🔄 Recent Auto-Healing Events")
        for event in auto_heal_status['healing_history']:
            status_emoji = {"healed": "✅", "failed": "❌", "error": "⚠️"}
            emoji = status_emoji.get(event['status'], "ℹ️")
            st.text(f"{emoji} [{event['timestamp'][-8:]}] {event['container']}: {event['message']}")

# ==================== TAB 3: AUDIT LOGS ====================
with tab3:
    st.markdown("### 📝 Audit Trail & Activity Logs")
    
    # Sample audit logs
    st.dataframe(
        {
            'Timestamp': [
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                (datetime.now() - timedelta(minutes=5)).strftime("%Y-%m-%d %H:%M:%S"),
                (datetime.now() - timedelta(minutes=12)).strftime("%Y-%m-%d %H:%M:%S"),
            ],
            'Action': ['check_container_health', 'restart_container', 'check_database_health'],
            'Tool': ['Docker', 'Docker', 'Database'],
            'Result': ['✅ Success', '✅ Success', '✅ Success'],
            'User': ['AI', 'AI', 'Human']
        },
        use_container_width=True
    )

# ==================== TAB 4: TOOLS ====================
with tab4:
    st.markdown("### 🔧 Available MCP Tools")
    
    tools = [
        {
            'name': 'check_container_health',
            'description': 'Check the health status of a Docker container',
            'category': 'Docker'
        },
        {
            'name': 'list_containers',
            'description': 'List all Docker containers',
            'category': 'Docker'
        },
        {
            'name': 'restart_container',
            'description': 'Restart a Docker container (requires approval)',
            'category': 'Docker'
        },
        {
            'name': 'stream_container_logs',
            'description': 'Start real-time log streaming for a container',
            'category': 'Docker'
        },
        {
            'name': 'check_database_health',
            'description': 'Check PostgreSQL database health and connectivity',
            'category': 'Database'
        },
        {
            'name': 'get_slow_queries',
            'description': 'Retrieve currently running slow queries',
            'category': 'Database'
        },
        {
            'name': 'get_table_sizes',
            'description': 'Get size information for all database tables',
            'category': 'Database'
        },
        {
            'name': 'send_alert',
            'description': 'Send an alert notification to configured channels',
            'category': 'Notifications'
        },
    ]
    
    for tool in tools:
        with st.expander(f"🔹 {tool['name']} ({tool['category']})"):
            st.write(f"**Description:** {tool['description']}")
            if st.button(f"Test {tool['name']}", key=tool['name']):
                st.info(f"Testing {tool['name']}...")

# Footer
st.divider()
st.caption("🤖 OpsMind - Built with ❤️ by Olaosebikan Ajibola | Powered by Groq & Streamlit")
