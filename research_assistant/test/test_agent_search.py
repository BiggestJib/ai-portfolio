from agents.search_agent import create_search_agent
from autogen import UserProxyAgent

search_agent = create_search_agent()
user_proxy = UserProxyAgent(name="user", human_input_mode="NEVER")

# Send message manually - use dictionary format
search_query = "Top open source LLMs in 2025"

# Method 1: Using initiate_chat (recommended)
user_proxy.initiate_chat(search_agent, message=search_query)

# Method 2: Using generate_reply with proper message format
messages = [{"role": "user", "content": search_query}]
reply = search_agent.generate_reply(messages=messages, sender=user_proxy)
print(reply)