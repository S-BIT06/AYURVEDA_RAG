from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse, unquote

import requests
from bs4 import BeautifulSoup


MAX_PDFS_PER_RUN = 5
MAX_PDF_SIZE_MB = 25
REQUEST_TIMEOUT = 20
ALLOW_EXTERNAL_DOMAINS = False

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; AyurvedaRAGBot/1.0)"
}


def load_source_urls(source_file: Path) -> list[str]:
    """
    Read webpage URLs from data/web_sources.txt.
    Each line should contain one website/page URL.
    """
    if not source_file.exists():
        print(f"No web source file found: {source_file}")
        return []

    urls: list[str] = []

    with source_file.open("r", encoding="utf-8") as file:
        for line in file:
            url = line.strip()

            if not url:
                continue

            if url.startswith("#"):
                continue

            urls.append(url)

    return urls


def load_download_history(history_file: Path) -> dict[str, Any]:
    """
    Load already downloaded PDF URLs.
    This prevents downloading the same PDF again and again.
    """
    if not history_file.exists():
        return {"downloaded_urls": {}}

    try:
        with history_file.open("r", encoding="utf-8") as file:
            return json.load(file)
    except Exception:
        return {"downloaded_urls": {}}


def save_download_history(history_file: Path, history: dict[str, Any]) -> None:
    """
    Save downloaded PDF URL history.
    """
    history_file.parent.mkdir(parents=True, exist_ok=True)

    with history_file.open("w", encoding="utf-8") as file:
        json.dump(history, file, indent=4)


def is_pdf_url(url: str) -> bool:
    """
    Check whether a URL looks like a PDF link.
    """
    parsed_url = urlparse(url)
    path = parsed_url.path.lower()

    return path.endswith(".pdf")


def is_same_domain(base_url: str, target_url: str) -> bool:
    """
    Check whether target URL belongs to the same website/domain.
    """
    base_domain = urlparse(base_url).netloc.lower()
    target_domain = urlparse(target_url).netloc.lower()

    return base_domain == target_domain


def create_safe_filename_from_url(url: str) -> str:
    """
    Create a safe PDF filename from a URL.
    """
    parsed_url = urlparse(url)
    filename = Path(unquote(parsed_url.path)).name

    if not filename or not filename.lower().endswith(".pdf"):
        url_hash = hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]
        filename = f"downloaded_{url_hash}.pdf"

    filename = re.sub(r'[<>:"/\\|?*]', "_", filename)

    if len(filename) > 150:
        file_hash = hashlib.sha256(url.encode("utf-8")).hexdigest()[:10]
        filename = filename[:100] + f"_{file_hash}.pdf"

    return filename


def get_remote_file_size_mb(session: requests.Session, url: str) -> float | None:
    """
    Try to get PDF file size before downloading.
    Some servers may not provide Content-Length.
    """
    try:
        response = session.head(
            url,
            headers=HEADERS,
            timeout=REQUEST_TIMEOUT,
            allow_redirects=True
        )

        content_length = response.headers.get("Content-Length")

        if not content_length:
            return None

        size_bytes = int(content_length)
        return size_bytes / (1024 * 1024)

    except Exception:
        return None


def extract_pdf_links_from_page(
    session: requests.Session,
    page_url: str
) -> list[str]:
    """
    Open a webpage and collect all .pdf links from it.
    """
    print(f"Scanning webpage: {page_url}")

    try:
        response = session.get(
            page_url,
            headers=HEADERS,
            timeout=REQUEST_TIMEOUT
        )

        response.raise_for_status()

    except Exception as error:
        print(f"Failed to open webpage: {page_url}")
        print(f"Reason: {error}")
        return []

    soup = BeautifulSoup(response.text, "html.parser")

    pdf_links: list[str] = []

    for tag in soup.find_all("a", href=True):
        href = tag["href"].strip()
        full_url = urljoin(page_url, href)

        if not is_pdf_url(full_url):
            continue

        if not ALLOW_EXTERNAL_DOMAINS and not is_same_domain(page_url, full_url):
            continue

        pdf_links.append(full_url)

    unique_links = list(dict.fromkeys(pdf_links))

    print(f"Found {len(unique_links)} PDF link(s) on page.")
    return unique_links


def collect_pdf_urls(
    session: requests.Session,
    source_urls: list[str]
) -> list[str]:
    """
    Collect PDF URLs from direct PDF links or webpages.
    """
    collected_urls: list[str] = []

    for source_url in source_urls:
        if is_pdf_url(source_url):
            collected_urls.append(source_url)
            continue

        page_pdf_links = extract_pdf_links_from_page(
            session=session,
            page_url=source_url
        )

        collected_urls.extend(page_pdf_links)

    unique_urls = list(dict.fromkeys(collected_urls))

    print(f"Total unique PDF URL(s) collected: {len(unique_urls)}")
    return unique_urls


def download_pdf(
    session: requests.Session,
    pdf_url: str,
    save_directory: Path,
    history: dict[str, Any]
) -> bool:
    """
    Download one PDF file with size limit and duplicate checking.
    """
    downloaded_urls = history.setdefault("downloaded_urls", {})

    if pdf_url in downloaded_urls:
        print(f"Already downloaded, skipping: {pdf_url}")
        return False

    save_directory.mkdir(parents=True, exist_ok=True)

    filename = create_safe_filename_from_url(pdf_url)
    save_path = save_directory / filename

    if save_path.exists():
        print(f"File already exists, skipping: {filename}")

        downloaded_urls[pdf_url] = {
            "filename": filename,
            "saved_path": str(save_path),
            "downloaded_at": datetime.now().isoformat(),
            "note": "File already existed locally"
        }

        return False

    file_size_mb = get_remote_file_size_mb(session, pdf_url)

    if file_size_mb is not None and file_size_mb > MAX_PDF_SIZE_MB:
        print(
            f"Skipping large PDF: {filename} "
            f"({file_size_mb:.2f} MB > {MAX_PDF_SIZE_MB} MB)"
        )
        return False

    print(f"Downloading PDF: {pdf_url}")

    temp_path = save_path.with_suffix(save_path.suffix + ".part")

    try:
        response = session.get(
            pdf_url,
            headers=HEADERS,
            timeout=REQUEST_TIMEOUT,
            stream=True,
            allow_redirects=True
        )

        response.raise_for_status()

        content_type = response.headers.get("Content-Type", "").lower()

        if "pdf" not in content_type and not is_pdf_url(pdf_url):
            print(f"Skipped because response does not look like PDF: {pdf_url}")
            return False

        max_bytes = MAX_PDF_SIZE_MB * 1024 * 1024
        downloaded_bytes = 0

        with temp_path.open("wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue

                downloaded_bytes += len(chunk)

                if downloaded_bytes > max_bytes:
                    print(f"Download stopped. PDF too large: {filename}")
                    file.close()
                    temp_path.unlink(missing_ok=True)
                    return False

                file.write(chunk)

        with temp_path.open("rb") as file:
            first_bytes = file.read(20).strip()

        if not first_bytes.startswith(b"%PDF"):
            print(f"Downloaded file is not a valid PDF, deleting: {filename}")
            temp_path.unlink(missing_ok=True)
            return False

        temp_path.rename(save_path)

        downloaded_urls[pdf_url] = {
            "filename": filename,
            "saved_path": str(save_path),
            "size_mb": round(downloaded_bytes / (1024 * 1024), 2),
            "downloaded_at": datetime.now().isoformat()
        }

        print(f"Saved PDF: {save_path}")
        return True

    except Exception as error:
        print(f"Failed to download PDF: {pdf_url}")
        print(f"Reason: {error}")
        temp_path.unlink(missing_ok=True)
        return False


def download_pdfs_from_web_sources(
    source_file: Path,
    save_directory: Path,
    history_file: Path,
    max_pdfs_per_run: int = MAX_PDFS_PER_RUN
) -> int:
    """
    Main function used by main.py.

    It reads webpage URLs, extracts PDF links, downloads limited PDFs,
    and saves them into the data/web_pdfs folder.
    """
    source_urls = load_source_urls(source_file)

    if not source_urls:
        print("No web URLs provided for scraping.")
        return 0

    history = load_download_history(history_file)

    session = requests.Session()

    pdf_urls = collect_pdf_urls(
        session=session,
        source_urls=source_urls
    )

    if not pdf_urls:
        print("No PDF links found from web sources.")
        return 0

    downloaded_count = 0

    for pdf_url in pdf_urls:
        if downloaded_count >= max_pdfs_per_run:
            print(f"Download limit reached: {max_pdfs_per_run} PDF(s) per run.")
            break

        was_downloaded = download_pdf(
            session=session,
            pdf_url=pdf_url,
            save_directory=save_directory,
            history=history
        )

        if was_downloaded:
            downloaded_count += 1

    save_download_history(history_file, history)

    print(f"Web PDF download complete. New PDFs downloaded: {downloaded_count}")
    return downloaded_count