"""
Quick fix: Add user_name_hint to app.py for WhatsApp parsing

Just add this input field BEFORE the conversation text area in Full AI Mode section (around line 867):
"""

# Add this code snippet:

user_name_hint = st.text_input(
    "📱 WhatsApp: Your Name (for auto-parsing)", 
    value="",
    placeholder="e.g., Alex, biggestjib", 
    help="If pasting WhatsApp chat, enter your name to identify your messages",
    key="whatsapp_user_name"
)

# Then modify line 883 to use it:
# OLD: parse_result = parser.parse_chat(history, user_name_hint=None)
# NEW: parse_result = parser.parse_chat(history, user_name_hint=user_name_hint if user_name_hint else None)

print("""
✅ To implement:
1. Add the user_name_hint input field above 'their_msg' text_area
2. Pass it to parser.parse_chat() on line 883
3. Restart Streamlit
""")
