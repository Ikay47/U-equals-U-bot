import pdfplumber
import json
from typing import List, Dict
import re


def extract_text_from_pdf(pdf_path: str) -> List[Dict]:
    """Extract text from PDF with metadata"""
    chunks = []

    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, 1):
            text = page.extract_text()
            if text and len(text.strip()) > 50:  # Filter out empty/short pages
                # Clean text
                text = re.sub(r'\n+', '\n', text)
                text = re.sub(r'\s+', ' ', text)

                chunks.append({
                    'content': text.strip(),
                    'page': page_num,
                    'source': 'HIV Guidelines 2024'
                })

    return chunks


def chunk_text(chunks: List[Dict], chunk_size: int = 800, overlap: int = 100) -> List[Dict]:
    """Split text into smaller chunks"""
    final_chunks = []

    for chunk in chunks:
        text = chunk['content']
        words = text.split()

        for i in range(0, len(words), chunk_size - overlap):
            chunk_words = words[i:i + chunk_size]
            chunk_text = ' '.join(chunk_words)

            if len(chunk_text.strip()) > 100:  # Min chunk size
                final_chunks.append({
                    'content': chunk_text,
                    'page': chunk['page'],
                    'source': chunk['source'],
                    'chunk_id': len(final_chunks)
                })

    return final_chunks