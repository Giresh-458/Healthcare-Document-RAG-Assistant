import io
import logging

import pytesseract
from PIL import Image
from app.config import TESSERACT_CMD

logger = logging.getLogger("healthrag.ocr")

# Configure Tesseract path for Windows
pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD

def extract_text_from_image(image_bytes: bytes) -> str:
    """
    Extracts text from an image using Tesseract OCR.
    
    Args:
        image_bytes (bytes): The raw image data (e.g., PNG or JPEG).
        
    Returns:
        str: The extracted text, or empty string if OCR fails.
    """
    try:
        image = Image.open(io.BytesIO(image_bytes))
        text = pytesseract.image_to_string(image)
        return text.strip()
    except Exception as e:
        # Logged (not printed) so a missing Tesseract binary shows up in
        # deployment logs. The message names the failure, never page text.
        logger.warning("OCR failed (%s): %s", type(e).__name__, e)
        return ""
