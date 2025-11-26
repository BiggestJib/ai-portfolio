import fitz  # PyMuPDF
import docx
import os

def extract_text(file_path, original_filename=""):
    """
    Extract text from a file (.pdf or .docx), using extension from original filename if needed.
    """
    # First try to get extension from original filename if provided
    ext = os.path.splitext(original_filename)[1].lower()
    
    # Fallback to the temp file name (just in case)
    if not ext:
        ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        return extract_text_from_pdf(file_path)
    elif ext == ".docx":
        return extract_text_from_docx(file_path)
    else:
        raise ValueError("Unsupported file type. Please upload a .pdf or .docx")

def extract_text_from_pdf(file_path):
    text = ""
    with fitz.open(file_path) as doc:
        for page in doc:
            text += page.get_text()
    return text.strip()

def extract_text_from_docx(file_path):
    doc = docx.Document(file_path)
    full_text = [para.text for para in doc.paragraphs]
    return "\n".join(full_text).strip()