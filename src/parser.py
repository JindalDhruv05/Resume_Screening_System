import io
from PyPDF2 import PdfReader
from docx import Document

def extract_text_from_pdf(file_obj):
    """
    Extracts text from a given PDF file object.
    
    Args:
        file_obj (io.BytesIO or str): File object or path to PDF file.
        
    Returns:
        str: Extracted text from PDF.
    """
    try:
        reader = PdfReader(file_obj)
        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        return text.strip()
    except Exception as e:
        print(f"Error reading PDF: {e}")
        return ""

def extract_text_from_docx(file_obj):
    """
    Extracts text from a given DOCX file object.
    
    Args:
        file_obj (io.BytesIO or str): File object or path to DOCX file.
        
    Returns:
        str: Extracted text from DOCX.
    """
    try:
        doc = Document(file_obj)
        text = "\n".join([para.text for para in doc.paragraphs])
        return text.strip()
    except Exception as e:
        print(f"Error reading DOCX: {e}")
        return ""

def extract_text(file_obj, filename):
    """
    Route extraction based on file extension.
    """
    if filename.lower().endswith('.pdf'):
        return extract_text_from_pdf(file_obj)
    elif filename.lower().endswith('.docx'):
        return extract_text_from_docx(file_obj)
    else:
        # Fallback to plain text read
        try:
            return file_obj.read().decode('utf-8')
        except:
            return ""
