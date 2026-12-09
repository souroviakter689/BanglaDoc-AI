
import fitz
import pytesseract
import pandas as pd
import re

from PIL import Image


def contains_bengali(text):
    return bool(re.search(r'[\u0980-\u09FF]', text))


def extract_text_from_pdf(pdf_path):

    extracted_pages = []

    pdf_document = fitz.open(pdf_path)

    for page_number, page in enumerate(pdf_document, start=1):

        # First attempt: PyMuPDF
        text = page.get_text("text").strip()

        extraction_method = "PyMuPDF"

        # Check whether Bengali text is present
        if len(text) < 50 or not contains_bengali(text):

            pix = page.get_pixmap(
                matrix=fitz.Matrix(300 / 72, 300 / 72)
            )

            image = Image.frombytes(
                "RGB",
                [pix.width, pix.height],
                pix.samples
            )

            ocr_text = pytesseract.image_to_string(
                image,
                lang="ben+eng"
            ).strip()

            # Use OCR if it successfully detects Bengali text
            if contains_bengali(ocr_text):
                text = ocr_text
                extraction_method = "Tesseract OCR"

        extracted_pages.append({

            "page_number": page_number,
            "text": text,
            "extraction_method": extraction_method

        })

    pdf_document.close()

    return extracted_pages


def process_pdf(pdf_path):

    pages = extract_text_from_pdf(pdf_path)

    records = []

    for page in pages:

        records.append({

            "document_id": pdf_path.split("/")[-1],
            "page_number": page["page_number"],
            "text": page["text"],
            "extraction_method": page["extraction_method"],
            "character_count": len(page["text"])

        })

    return pd.DataFrame(records)
