# ====================
# tools/export_tool.py
# ====================
import os
import tempfile
from fpdf import FPDF
from dotenv import load_dotenv
from autogen import AssistantAgent, ConversableAgent
import os
from groq import Groq
from dotenv import load_dotenv
import json
load_dotenv()

MODEL_PROVIDER = os.getenv("MODEL_PROVIDER", "groq")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
# GROQ_MODEL = os.getenv("GROQ_MODEL", "mixtral-8x7b-32768")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3-groq-70b-tool-use")  # ⭐ Best for function calling
# ====================
# tools/export_tool.py
# ====================
# ====================
# tools/export_tool.py
# ====================
import os
import tempfile
import datetime
from reportlab.lib.pagesizes import LETTER
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.enums import TA_CENTER
import markdown2
from dotenv import load_dotenv
from autogen import AssistantAgent, ConversableAgent

load_dotenv()

MODEL_PROVIDER = os.getenv("MODEL_PROVIDER", "groq")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "mixtral-8x7b-32768")


def clean_unicode(text: str) -> str:
    """
    Replace unsupported or visually broken Unicode characters with safe alternatives.
    Keeps emojis but fixes problematic spacing/punctuation.
    """
    return (
        text.replace("\u202f", " ")   # narrow no-break space → space
            .replace("\u2011", "-")   # non-breaking hyphen → normal hyphen
            .replace("\u2013", "-")   # en dash → hyphen
            .replace("\u2014", "--")  # em dash → double hyphen
            .replace("\u00a0", " ")   # no-break space → space
            .replace("\u25aa", "•")   # black small square → bullet
            .replace("\u25a0", "•")   # black square → bullet
            .replace("\u25cf", "•")   # black circle → bullet
    )


def export_to_pdf(text: str, title: str = "Research Summary") -> str:
    """
    Converts Markdown text into a beautiful PDF with full Unicode support.
    
    Args:
        text: The content to export (Markdown supported)
        title: Title for the PDF document
    
    Returns:
        str: Path to the generated PDF file
    """
    # Clean problematic Unicode but keep emojis
    text = clean_unicode(text)
    title = clean_unicode(title)
    
    # Convert markdown to HTML
    html_content = markdown2.markdown(text, extras=["tables", "fenced-code-blocks"])
    
    # Create temporary PDF file
    tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    
    # Setup PDF document
    doc = SimpleDocTemplate(
        tmp_file.name,
        pagesize=LETTER,
        rightMargin=40, leftMargin=40,
        topMargin=60, bottomMargin=40
    )
    
    # Get styles
    styles = getSampleStyleSheet()
    
    # Create custom title style
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=18,
        textColor='#2C3E50',
        spaceAfter=20,
        alignment=TA_CENTER,
        fontName='Helvetica-Bold'
    )
    
    # Build story (content)
    story = []
    
    # Add title
    story.append(Paragraph(f"<b>{title}</b>", title_style))
    story.append(Spacer(1, 0.3 * inch))
    
    # Add timestamp
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    story.append(Paragraph(f"<i>Generated on: {timestamp}</i>", styles['Normal']))
    story.append(Spacer(1, 0.4 * inch))
    
    # Add content (converted from markdown)
    story.append(Paragraph(html_content, styles['Normal']))
    
    # Build PDF
    doc.build(story)
    
    return tmp_file.name



def create_exporter_agent_direct():
    """Creates an exporter that directly calls Groq API with tools"""
    
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    
    tools = [{
        "type": "function",
        "function": {
            "name": "export_to_pdf",
            "description": "Exports text content to a PDF file and returns the file path",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "The text content to export"
                    },
                    "title": {
                        "type": "string",
                        "description": "Title for the PDF document",
                        "default": "Research Summary"
                    }
                },
                "required": ["text"]
            }
        }
    }]
    
    return client, tools, export_to_pdf


def run_export_with_tools(text: str, title: str):
    """Execute export using direct Groq API with tool calling"""
    client, tools, export_func = create_exporter_agent_direct()
    
    messages = [
        {
            "role": "system",
            "content": "You are an export agent. Use the export_to_pdf function to save content."
        },
        {
            "role": "user",
            "content": f"Export this content with title '{title}':\n\n{text}"
        }
    ]
    
    # API call
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages,
        tools=tools,
        tool_choice="auto",
        temperature=0.3
    )
    
    response_message = response.choices[0].message
    
    # Execute function if called
    if response_message.tool_calls:
        for tool_call in response_message.tool_calls:
            if tool_call.function.name == "export_to_pdf":
                function_args = json.loads(tool_call.function.arguments)
                pdf_path = export_func(**function_args)
                return pdf_path
    
    return None

