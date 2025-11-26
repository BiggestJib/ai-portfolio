# graph/langgraph_builder.py
from langgraph.graph import StateGraph, END
from graph.state import ResearchState
from autogen import UserProxyAgent
import json

# === Import agents ===
from research_agents.search_agent import create_search_agent_direct
from research_agents.summarizer_agent import create_summarizer_agent
from research_agents.presenter_agent import create_presenter_agent
from research_agents.exporter_agent import create_exporter_agent_direct


def search_node_direct(state):
    """Node that performs web search using direct Groq API"""
    from research_agents.search_agent import run_search_with_tools
    
    query = state["query"]
    
    try:
        # Call the direct search function
        search_results = run_search_with_tools(query)
        
        state["search_results"] = search_results if search_results else []
        state["messages"].append({
            "role": "search_agent",
            "content": f"Found {len(search_results) if search_results else 0} results"
        })
        
    except Exception as e:
        print(f"Error in search_node: {e}")
        state["search_results"] = []
        state["messages"].append({
            "role": "search_agent",
            "content": f"Search failed: {str(e)}"
        })
    
    return state

def summarize_node(state: ResearchState) -> ResearchState:
    """Node that summarizes search results"""
    summarizer_agent = create_summarizer_agent()
    user_proxy = UserProxyAgent(
        name="user",
        human_input_mode="NEVER",
        code_execution_config=False
    )
    
    search_results = state["search_results"]
    
    if not search_results:
        state["summary"] = "No search results available to summarize."
        state["messages"].append({
            "role": "summarizer_agent",
            "content": "No results to summarize"
        })
        return state
    
    # Format search results for summarization
    formatted_results = json.dumps(search_results, indent=2)
    message = f"Please summarize these search results:\n\n{formatted_results}"
    
    try:
        # Execute summarization
        chat_result = user_proxy.initiate_chat(
            summarizer_agent,
            message=message,
            max_turns=1
        )
        
        summary = chat_result.chat_history[-1]["content"]
        
        state["summary"] = summary
        state["messages"].append({
            "role": "summarizer_agent",
            "content": "Summary created"
        })
    except Exception as e:
        print(f"Error in summarize_node: {e}")
        state["summary"] = "Error creating summary"
        state["messages"].append({
            "role": "summarizer_agent",
            "content": f"Error: {str(e)}"
        })
    
    return state


def present_node(state: ResearchState) -> ResearchState:
    """Node that formats the summary"""
    presenter_agent = create_presenter_agent()
    user_proxy = UserProxyAgent(
        name="user",
        human_input_mode="NEVER",
        code_execution_config=False
    )
    
    summary = state["summary"]
    
    if not summary or summary == "No search results available to summarize.":
        state["formatted_output"] = summary
        state["messages"].append({
            "role": "presenter_agent",
            "content": "No content to format"
        })
        return state
    
    message = f"Please format this summary:\n\n{summary}"
    
    try:
        # Execute formatting
        chat_result = user_proxy.initiate_chat(
            presenter_agent,
            message=message,
            max_turns=1
        )
        
        formatted_output = chat_result.chat_history[-1]["content"]
        
        state["formatted_output"] = formatted_output
        state["messages"].append({
            "role": "presenter_agent",
            "content": "Output formatted"
        })
    except Exception as e:
        print(f"Error in present_node: {e}")
        state["formatted_output"] = summary
        state["messages"].append({
            "role": "presenter_agent",
            "content": f"Error: {str(e)}"
        })
    
    return state


def export_node(state):
    """Node that exports to PDF using direct Groq API"""
    from research_agents.exporter_agent import run_export_with_tools
    formatted_output = state["formatted_output"]
    query = state["query"]
    
    if not formatted_output or formatted_output == "No search results available to summarize.":
        state["pdf_path"] = "No PDF generated - no content available"
        return state
    
    try:
        pdf_path = run_export_with_tools(formatted_output, query)
        state["pdf_path"] = pdf_path if pdf_path else "PDF generation failed"
        state["messages"].append({
            "role": "exporter_agent",
            "content": f"PDF saved: {pdf_path}"
        })
    except Exception as e:
        print(f"Error: {e}")
        state["pdf_path"] = f"Error: {str(e)}"
    
    return state

# === Define the LangGraph flow ===
def build_research_graph():
    """Build and compile the research workflow graph"""
    
    # Initialize the graph with state type
    builder = StateGraph(ResearchState)
    
    # Add nodes: each is a function that processes state
    builder.add_node("search", search_node_direct)
    builder.add_node("summarize", summarize_node)
    builder.add_node("present", present_node)
    builder.add_node("export", export_node)
    
    # Define flow: edges between nodes
    builder.set_entry_point("search")
    builder.add_edge("search", "summarize")
    builder.add_edge("summarize", "present")
    builder.add_edge("present", "export")
    builder.add_edge("export", END)
    
    # Compile the graph
    graph = builder.compile()
    
    return graph