from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def process_pdfs(pdf_directory: str | Path) -> List[Document]:
    """
    Load all PDF files from the given directory.

    Args:
        pdf_directory: Folder containing PDF files.

    Returns:
        List of loaded PDF page documents.
    """
    pdf_dir = Path(pdf_directory)

    if not pdf_dir.exists():
        raise FileNotFoundError(f"PDF directory does not exist: {pdf_dir}")

    pdf_files = sorted(pdf_dir.rglob("*.pdf"))

    if not pdf_files:
        print(f"No PDF files found inside: {pdf_dir}")
        return []

    all_documents: List[Document] = []

    print(f"Found {len(pdf_files)} PDF file(s) to process.")

    for pdf_file in pdf_files:
        print(f"\nProcessing: {pdf_file.name}")

        try:
            loader = PyPDFLoader(str(pdf_file))
            documents = loader.load()

            for document in documents:
                document.metadata["source_file"] = pdf_file.name
                document.metadata["source_path"] = str(pdf_file)
                document.metadata["file_type"] = "pdf"

            all_documents.extend(documents)

            print(f"Loaded {len(documents)} page(s).")

        except Exception as error:
            print(f"Error while loading {pdf_file.name}: {error}")

    print(f"\nTotal pages loaded: {len(all_documents)}")
    return all_documents


def split_documents(
    documents: List[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200
) -> List[Document]:
    """
    Split PDF pages into smaller overlapping text chunks.

    Args:
        documents: Loaded PDF pages.
        chunk_size: Maximum characters in each chunk.
        chunk_overlap: Repeated characters between neighbouring chunks.

    Returns:
        List of smaller document chunks.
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