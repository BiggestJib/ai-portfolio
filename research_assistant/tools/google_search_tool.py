# ====================
# tools/google_search_tool.py
# ====================
from tavily import TavilyClient
import os
from dotenv import load_dotenv

load_dotenv()

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
client = TavilyClient(api_key=TAVILY_API_KEY)


def google_search(query: str, num_results: int = 5) -> list:
    """
    Uses Tavily API to perform a web search and return top results.
    
    Args:
        query: The search query string
        num_results: Maximum number of results to return (default: 5)
    
    Returns:
        list: List of dictionaries with title, snippet, and url
    """
    results = client.search(query=query, search_depth="advanced", max_results=num_results)
    
    simplified = []
    for result in results.get("results", []):
        simplified.append({
            "title": result.get("title"),
            "snippet": result.get("content"),
            "url": result.get("url")
        })
    
    return simplified
