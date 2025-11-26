# agents/search_agent_direct.py
import os
from groq import Groq
from dotenv import load_dotenv
from tools.google_search_tool import google_search
import json

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
# Use the specialized tool-use model
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3-groq-70b-tool-use")  # ⭐ Best for function calling


def create_search_agent_direct():
    """Creates a search agent that directly calls Groq API with tools"""
    client = Groq(api_key=GROQ_API_KEY)
    
    # Define the tool schema for Groq
    tools = [{
        "type": "function",
        "function": {
            "name": "google_search",
            "description": "Search the web for information and return relevant results with titles, snippets, and URLs",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query"
                    },
                    "num_results": {
                        "type": "integer",
                        "description": "Number of results to return (default 5)",
                        "default": 5
                    }
                },
                "required": ["query"]
            }
        }
    }]
    
    return client, tools


def run_search_with_tools(query: str):
    """Execute search using direct Groq API with tool calling"""
    client, tools = create_search_agent_direct()
    
    messages = [
        {
            "role": "system",
            "content": "You are a web research agent. Use the google_search function to find relevant information."
        },
        {
            "role": "user",
            "content": f"Search for: {query}"
        }
    ]
    
    # First API call - let model decide to use tool
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages,
        tools=tools,
        tool_choice="auto",
        temperature=0.7
    )
    
    response_message = response.choices[0].message
    
    # Check if model wants to call a function
    if response_message.tool_calls:
        # Execute the function call
        for tool_call in response_message.tool_calls:
            function_name = tool_call.function.name
            function_args = json.loads(tool_call.function.arguments)
            
            if function_name == "google_search":
                # Call the actual function
                function_response = google_search(**function_args)
                
                # Return the results
                return function_response
    
    # If no tool call, return empty
    return []
