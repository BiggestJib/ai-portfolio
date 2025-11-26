from agents.summarizer_agent import create_summarizer_agent
from autogen import UserProxyAgent
import json

summarizer = create_summarizer_agent()
user_proxy = UserProxyAgent(
    name="user", 
    human_input_mode="NEVER",
    code_execution_config=False  # Disable code execution if not needed
)

# Simulated search results input
search_results = [
    {
        "title": "Mistral and LLaMA Lead Open-Source AI",
        "snippet": "In 2025, Mistral and Meta's LLaMA dominate the open-source LLM space...",
        "url": "https://example.com/ai-leaders"
    },
    {
        "title": "Open Source LLMs to Watch",
        "snippet": "Falcon 180B, LLaMA 3, and Mixtral are gaining traction in research and startups...",
        "url": "https://example.com/llm-watchlist"
    }
]

# Better formatting options:

# Option 1: JSON format (cleaner)
message = f"Please summarize the following search results:\n\n{json.dumps(search_results, indent=2)}"

# Option 2: Structured text format (most readable)
formatted_results = "\n\n".join([
    f"**{i+1}. {result['title']}**\n{result['snippet']}\nSource: {result['url']}"
    for i, result in enumerate(search_results)
])
message = f"Please summarize the following search results:\n\n{formatted_results}"

# Option 3: Your original (works fine too)
# message = f"Please summarize the following:\n{search_results}"

# Initiate the chat
user_proxy.initiate_chat(summarizer, message=message)