from pathlib import Path
from typing import List
import os
import hashlib

from dotenv import load_dotenv
import fitz  # PyMuPDF
import pytesseract
from PIL import Image
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


load_dotenv()

# If Tesseract is not available globally, set its path here.
# You can also put this in your .env:
# TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe

TESSERACT_CMD = os.getenv("TESSERACT_CMD")

if TESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD


MIN_TEXT_LENGTH_FOR_OCR = 50
OCR_DPI = 300


def calculate_file_hash(file_path: str | Path) -> str:
    """
    Create a unique hash for a PDF file.

    This is useful if you later want to skip unchanged PDFs.
    """
    file_path = Path(file_path)
    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(block)

    return sha256.hexdigest()


def get_pdf_files(pdf_directory: str | Path) -> List[Path]:
    """
    Find all PDF files inside the given folder.
    """
    pdf_dir = Path(pdf_directory)

    if not pdf_dir.exists():
        raise FileNotFoundError(f"PDF directory does not exist: {pdf_dir}")

    pdf_files = sorted(
        pdf_file
        for pdf_file in pdf_dir.rglob("*.pdf")
        if "vector_store" not in pdf_file.parts
    )

    return pdf_files


def render_page_to_image(page: fitz.Page, dpi: int = OCR_DPI) -> Image.Image:
    """
    Convert a PDF page into a PIL image for OCR.
    """
    pixmap = page.get_pixmap(dpi=dpi, alpha=False)

    image = Image.frombytes(
        "RGB",
        [pixmap.width, pixmap.height],
        pixmap.samples
    )

    return image


def extract_text_with_ocr(page: fitz.Page) -> str:
    """
    Extract text from a scanned/image-based PDF page using OCR.
    """
    image = render_page_to_image(page)
    text = pytesseract.image_to_string(image, lang="eng")

    return text.strip()


def extract_page_text(page: fitz.Page) -> tuple[str, str]:
    """
    Extract text from one PDF page.

    First tries normal PDF text extraction.
    If the extracted text is too small, OCR is used.
    """
    normal_text = page.get_text("text").strip()

    if len(normal_text) >= MIN_TEXT_LENGTH_FOR_OCR:
        return normal_text, "pymupdf_text"

    ocr_text = extract_text_with_ocr(page)

    if ocr_text:
        return ocr_text, "ocr"

    return normal_text, "pymupdf_text_low_confidence"


def process_pdf_file(
    pdf_file: str | Path,
    file_hash: str | None = None,
    source_id: str | None = None
) -> List[Document]:
    """
    Load one PDF file using PyMuPDF + OCR fallback.

    Works for:
    - normal text PDFs
    - scanned PDFs
    - image-only PDFs

    file_hash and source_id are optional so this function works with:
    - your new main.py
    - older calls like process_pdf_file(pdf_file)
    """
    pdf_path = Path(pdf_file)

    if file_hash is None:
        file_hash = calculate_file_hash(pdf_path)

    if source_id is None:
        source_id = pdf_path.name

    documents: List[Document] = []

    print(f"\nProcessing: {pdf_path.name}")

    try:
        pdf = fitz.open(pdf_path)

        total_pages = pdf.page_count
        print(f"Total pages found: {total_pages}")

        for page_index in range(total_pages):
            page = pdf[page_index]

            text, extraction_method = extract_page_text(page)

            if not text.strip():
                print(f"Page {page_index + 1}: no readable text found.")
                continue

            document = Document(
                page_content=text,
                metadata={
                    "source_file": pdf_path.name,
                    "source_path": str(pdf_path),
                    "source_id": source_id,
                    "file_hash": file_hash,
                    "file_type": "pdf",
                    "page": page_index,
                    "total_pages": total_pages,
                    "extraction_method": extraction_method
                }
            )

            documents.append(document)

            print(
                f"Page {page_index + 1}: "
                f"loaded using {extraction_method}, "
                f"{len(text)} characters"
            )

        pdf.close()

    except Exception as error:
        print(f"Error while loading {pdf_path.name}: {error}")

    print(f"Loaded {len(documents)} readable page(s) from {pdf_path.name}.")
    return documents


def process_pdfs(pdf_directory: str | Path) -> List[Document]:
    """
    Load all PDF files from the data folder.

    This function keeps the same name your main.py already uses.
    """
    pdf_files = get_pdf_files(pdf_directory)

    if not pdf_files:
        print(f"No PDF files found inside: {pdf_directory}")
        return []

    all_documents: List[Document] = []

    print(f"Found {len(pdf_files)} PDF file(s) to process.")

    for pdf_file in pdf_files:
        documents = process_pdf_file(pdf_file)
        all_documents.extend(documents)

    print(f"\nTotal readable pages loaded: {len(all_documents)}")
    return all_documents


def split_documents(
    documents: List[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200
) -> List[Document]:
    """
    Split loaded PDF pages into smaller overlapping chunks.
    """
    if not documents:
        print("No documents available for splitting.")
        return []

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = text_splitter.split_documents(documents)

    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = index

    print(f"Split {len(documents)} page(s) into {len(chunks)} chunk(s).")

    if chunks:
        print("\nExample chunk:")
        print(chunks[0].page_content[:300] + "...")
        print(f"Metadata: {chunks[0].metadata}")

    return chunks