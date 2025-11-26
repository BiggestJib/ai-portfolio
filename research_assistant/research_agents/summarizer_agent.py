# agents/summarizer_agent.py

import os
from autogen import AssistantAgent
from dotenv import load_dotenv

load_dotenv()

MODEL_PROVIDER = os.getenv("MODEL_PROVIDER", "groq")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "mixtral-8x7b-32768")

def create_summarizer_agent() -> AssistantAgent:
    # Optional: Add validation
    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY not found in environment variables")
    
    llm_config = {
        "config_list": [{
            "api_key": GROQ_API_KEY,
            "base_url": "https://api.groq.com/openai/v1",
            "model": GROQ_MODEL,
        }],
        "temperature": 0.5,
        "timeout": 60,  # Optional: add timeout
    }

    agent = AssistantAgent(
        name="summarizer_agent",
        system_message=(
            "You are a Summarization Agent. Your task is to summarize a list of search results. "
            "Each result will contain a title, snippet, and URL. You must extract the most important "
            "information from the snippets and combine them into a single, clear, helpful response. "
            "Avoid repeating the same ideas. Do NOT hallucinate or add any content not present in the snippets.\n\n"
            "Return your response in Markdown format with either:\n"
            "- A bullet-point list of key findings, OR\n"
            "- A concise paragraph summary.\n"
        ),
        llm_config=llm_config,
        human_input_mode="NEVER",  # Optional: explicitly set
    )

    return agent
