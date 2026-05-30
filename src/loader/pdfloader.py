from pathlib import Path
from typing import List
import hashlib

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def calculate_file_hash(file_path: str | Path) -> str:
    """
    Create a hash for a PDF file.

    If the PDF content changes, the hash changes.
    This helps us know whether the PDF is already indexed.
    """
    pdf_path = Path(file_path)
    sha256 = hashlib.sha256()

    with pdf_path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(block)

    return sha256.hexdigest()


def get_pdf_files(pdf_directory: str | Path) -> List[Path]:
    """
    Find all PDF files inside the data folder.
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


def process_pdf_file(
    pdf_file: str | Path,
    file_hash: str,
    source_id: str
) -> List[Document]:
    """
    Load one PDF file and attach metadata to every page.
    """
    pdf_path = Path(pdf_file)

    print(f"\nProcessing: {pdf_path.name}")

    try:
        loader = PyPDFLoader(str(pdf_path))
        documents = loader.load()

        for document in documents:
            document.metadata["source_file"] = pdf_path.name
            document.metadata["source_path"] = str(pdf_path)
            document.metadata["source_id"] = source_id
            document.metadata["file_hash"] = file_hash
            document.metadata["file_type"] = "pdf"

        print(f"Loaded {len(documents)} page(s).")
        return documents

    except Exception as error:
        print(f"Error while loading {pdf_path.name}: {error}")
        return []


def process_pdfs(pdf_directory: str | Path) -> List[Document]:
    """
    Load all PDF files from the given directory.

    This function is still kept for full rebuild use.
    """
    pdf_dir = Path(pdf_directory)
    pdf_files = get_pdf_files(pdf_dir)

    if not pdf_files:
        print(f"No PDF files found inside: {pdf_dir}")
        return []

    all_documents: List[Document] = []

    print(f"Found {len(pdf_files)} PDF file(s) to process.")

    for pdf_file in pdf_files:
        file_hash = calculate_file_hash(pdf_file)
        source_id = str(pdf_file.relative_to(pdf_dir)).replace("\\", "/")

        documents = process_pdf_file(
            pdf_file=pdf_file,
            file_hash=file_hash,
            source_id=source_id
        )

        all_documents.extend(documents)

    print(f"\nTotal pages loaded: {len(all_documents)}")
    return all_documents


def split_documents(
    documents: List[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200
) -> List[Document]:
    """
    Split PDF pages into smaller overlapping text chunks.
    """
    if not documents:
        print("No documents available for splitting.")
        return []

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = text_splitter.split_documents(documents)

    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = index

    print(f"Split {len(documents)} page(s) into {len(chunks)} chunk(s).")

    if chunks:
        print("\nExample chunk:")
        print(chunks[0].page_content[:200] + "...")
        print(f"Metadata: {chunks[0].metadata}")

    return chunks