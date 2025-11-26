from reportlab.lib.pagesizes import LETTER
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
import markdown2
import tempfile
import datetime


# 🧹 Helper: Clean up problematic Unicode characters
def clean_unicode(text: str) -> str:
    """
    Replace unsupported or visually broken Unicode characters
    (e.g. non-breaking hyphens, narrow spaces, squares) with safe ASCII.
    """
    return (
        text.replace("\u202f", " ")   # narrow no-break space → space
            .replace("\u2011", "-")   # non-breaking hyphen → normal hyphen
            .replace("\u2013", "-")   # en dash → hyphen
            .replace("\u2014", "--")  # em dash → double hyphen
            .replace("\u00a0", " ")   # no-break space → space
            .replace("\u25aa", "-")   # black small square (■) → dash
            .replace("\u25a0", "-")   # black square (■) → dash
            .replace("\u25cf", "*")   # black circle → asterisk
            .replace("\u2022", "-")   # bullet (•) → dash
    )


# 🧾 Generate PDF with cleaned text and markdown support
def generate_pdf(resume_name: str, jd_name: str, feedback_md: str) -> str:
    """
    Generates a simple, Unicode-safe PDF report using ReportLab.
    Accepts Markdown feedback from the LLM and safely converts it to HTML.
    Returns the temporary PDF file path.
    """
    # Clean text to avoid rendering squares like 'decision■making'
    feedback_md = clean_unicode(feedback_md)

    # Convert markdown → safe limited HTML
    feedback_html = markdown2.markdown(feedback_md)

    # Create a temporary PDF file
    tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")

    # Setup PDF document
    doc = SimpleDocTemplate(
        tmp_file.name,
        pagesize=LETTER,
        rightMargin=40, leftMargin=40,
        topMargin=60, bottomMargin=40
    )

    styles = getSampleStyleSheet()
    story = []

    # 🏷️ Title
    story.append(Paragraph("<b>Resume & JD Match Report</b>", styles['Title']))
    story.append(Spacer(1, 0.3 * inch))

    # 📁 File info
    story.append(Paragraph(f"<b>Resume File:</b> {resume_name}", styles['Normal']))
    story.append(Paragraph(f"<b>Job Description File:</b> {jd_name}", styles['Normal']))
    story.append(Spacer(1, 0.2 * inch))

    # 🕒 Timestamp
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    story.append(Paragraph(f"<i>Generated on: {timestamp}</i>", styles['Normal']))
    story.append(Spacer(1, 0.3 * inch))

    # 💬 Feedback section
    story.append(Paragraph("<b>AI Feedback:</b>", styles['Heading2']))
    story.append(Spacer(1, 0.1 * inch))
    story.append(Paragraph(feedback_html, styles['Normal']))

    # Build and save PDF
    doc.build(story)
    return tmp_file.name