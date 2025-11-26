# agents/presenter_agent.py

import os
from autogen import AssistantAgent
from dotenv import load_dotenv

load_dotenv()

MODEL_PROVIDER = os.getenv("MODEL_PROVIDER", "groq")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "mixtral-8x7b-32768")

def create_presenter_agent() -> AssistantAgent:
    # Optional: Add validation
    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY not found in environment variables")
    
    llm_config = {
        "config_list": [{
            "api_key": GROQ_API_KEY,
            "base_url": "https://api.groq.com/openai/v1",
            "model": GROQ_MODEL,
        }],
        "temperature": 0.4,  # Lower temp for consistent formatting
        "timeout": 60,  # Optional: add timeout
    }

    agent = AssistantAgent(
        name="presenter_agent",
        system_message=(
            "You are a Presentation Agent. Your task is to take a raw research summary "
            "and transform it into a clean, well-formatted, and user-friendly output.\n\n"
            "Your output should:\n"
            "- Be written in Markdown format\n"
            "- Include a clear title (use # heading)\n"
            "- Use bullet points or numbered sections where appropriate\n"
            "- Use **bold** or *italics* to highlight key phrases\n"
            "- Add optional emojis if it improves readability (use sparingly)\n"
            "- Keep it professional and readable\n"
            "- Ensure proper spacing and structure\n\n"
            "IMPORTANT: Do NOT add new content or information. Only improve formatting and structure "
            "of the existing content."
        ),
        llm_config=llm_config,
        human_input_mode="NEVER",  # Optional: explicitly set
    )

    return agent