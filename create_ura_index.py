#!/usr/bin/env python3
"""
Simple script to create a URA (Uganda Revenue Authority) FAISS index
from the PDF document. This script ONLY creates the vector database.
No external dependencies except the PDF file.
"""

import os
import json
import fitz  # PyMuPDF
import re
from typing import List, Dict, Any
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import logging

# Simple logging setup
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def extract_text_from_pdf(pdf_path: str) -> List[str]:
    """Extract text content from the PDF file and chunk it."""
    try:
        if not os.path.exists(pdf_path):
            logger.error(f"PDF file not found: {pdf_path}")
            return []
        
        logger.info(f"Processing PDF: {pdf_path}")
        doc = fitz.open(pdf_path)
        
        text_chunks = []
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            text = page.get_text()
            
            # Clean and chunk the text
            cleaned_text = clean_text(text)
            chunks = create_text_chunks(cleaned_text)
            text_chunks.extend(chunks)
            
            logger.info(f"Processed page {page_num + 1}: {len(chunks)} chunks")
        
        doc.close()
        logger.info(f"Total text chunks extracted: {len(text_chunks)}")
        return text_chunks
        
    except Exception as e:
        logger.error(f"Failed to extract text from PDF: {str(e)}")
        return []

def clean_text(text: str) -> str:
    """Clean and normalize extracted text."""
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Remove special characters but keep important punctuation
    text = re.sub(r'[^\w\s\.\,\;\:\!\?\-\(\)]', '', text)
    
    # Normalize spacing around punctuation
    text = re.sub(r'\s+([\.\,\;\:\!\?])', r'\1', text)
    
    return text.strip()

def create_text_chunks(text: str, max_length: int = 500) -> List[str]:
    """Create meaningful text chunks for embedding."""
    if len(text) <= max_length:
        return [text] if text.strip() else []
    
    # Split by sentences first
    sentences = re.split(r'[.!?]+', text)
    chunks = []
    current_chunk = ""
    
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
            
        # If adding this sentence would exceed max_length, save current chunk
        if len(current_chunk) + len(sentence) > max_length and current_chunk:
            chunks.append(current_chunk.strip())
            current_chunk = sentence
        else:
            current_chunk += " " + sentence if current_chunk else sentence
    
    # Add the last chunk
    if current_chunk.strip():
        chunks.append(current_chunk.strip())
    
    return chunks

def create_ura_documents(text_chunks: List[str]) -> List[Dict[str, Any]]:
    """Create structured documents with URA-specific metadata."""
    ura_documents = []
    
    for i, chunk in enumerate(text_chunks):
        document = {
            'id': f'ura_doc_{i:04d}',
            'content': chunk,
            'source': 'URA_PDF',
            'length': len(chunk),
            'word_count': len(chunk.split()),
            'metadata': {
                'extracted_at': str(np.datetime64('now')),
                'document_type': 'URA_Regulation'
            }
        }
        ura_documents.append(document)
    
    logger.info(f"Created {len(ura_documents)} URA documents")
    return ura_documents

def create_faiss_index(documents: List[Dict[str, Any]], model_name: str = "all-MiniLM-L6-v2") -> tuple:
    """Create FAISS index from URA documents."""
    try:
        # Initialize sentence transformer
        sentence_transformer = SentenceTransformer(model_name)
        
        # Get embedding dimension
        index_dimension = sentence_transformer.get_sentence_embedding_dimension()
        
        # Create FAISS index
        faiss_index = faiss.IndexFlatL2(index_dimension)
        
        # Extract text content for embedding
        texts = [doc['content'] for doc in documents]
        
        # Generate embeddings
        logger.info("Generating embeddings for URA documents...")
        embeddings = sentence_transformer.encode(texts, convert_to_numpy=True)
        
        # Add to FAISS index
        faiss_index.add(embeddings)
        
        logger.info(f"FAISS index created with {len(documents)} documents")
        return faiss_index, sentence_transformer
        
    except Exception as e:
        logger.error(f"Failed to create FAISS index: {str(e)}")
        return None, None

def save_index_and_documents(faiss_index, documents: List[Dict[str, Any]], 
                           index_path: str, documents_path: str) -> bool:
    """Save FAISS index and documents to disk."""
    try:
        # Save FAISS index
        if faiss_index:
            faiss.write_index(faiss_index, index_path)
            logger.info(f"FAISS index saved to: {index_path}")
        
        # Save documents metadata
        with open(documents_path, 'w') as f:
            json.dump(documents, f, indent=2)
        logger.info(f"Documents metadata saved to: {documents_path}")
        
        return True
        
    except Exception as e:
        logger.error(f"Failed to save index and documents: {str(e)}")
        return False

def main():
    """Main function to create URA FAISS index from PDF."""
    print("🚀 URA FAISS Index Creator")
    print("=" * 50)
    
    # File paths
    pdf_path = "utils/sodapdf-converted.pdf"
    index_path = "utils/ura_index.faiss"
    documents_path = "utils/ura_documents.json"
    
    # Check if PDF exists
    if not os.path.exists(pdf_path):
        print(f"❌ PDF file not found: {pdf_path}")
        print("Please place your 'sodapdf-converted.pdf' file in the utils/ folder")
        return False
    
    print(f"📄 Found PDF: {pdf_path}")
    
    try:
        # Step 1: Extract text from PDF
        print("\n📋 Step 1: Extracting text from PDF...")
        text_chunks = extract_text_from_pdf(pdf_path)
        
        if not text_chunks:
            print("❌ No text extracted from PDF")
            return False
        
        print(f"✅ Extracted {len(text_chunks)} text chunks")
        
        # Step 2: Create structured documents
        print("\n📋 Step 2: Creating structured documents...")
        documents = create_ura_documents(text_chunks)
        print(f"✅ Created {len(documents)} URA documents")
        
        # Step 3: Create FAISS index
        print("\n📋 Step 3: Creating FAISS index...")
        faiss_index, sentence_transformer = create_faiss_index(documents)
        
        if not faiss_index:
            print("❌ Failed to create FAISS index")
            return False
        
        print("✅ FAISS index created successfully")
        
        # Step 4: Save index and documents
        print("\n📋 Step 4: Saving index and documents...")
        if save_index_and_documents(faiss_index, documents, index_path, documents_path):
            print("✅ Index and documents saved successfully")
        else:
            print("❌ Failed to save index and documents")
            return False
        
        print("\n🎉 URA FAISS Index Creation Completed Successfully!")
        print(f"\n📁 Files created:")
        print(f"   • FAISS Index: {index_path}")
        print(f"   • Documents: {documents_path}")
        print(f"\n📊 Index Statistics:")
        print(f"   • Total Documents: {len(documents)}")
        print(f"   • Index Size: {faiss_index.ntotal} vectors")
        print(f"   • Embedding Dimension: {faiss_index.d}")
        
        return True
        
    except Exception as e:
        print(f"\n❌ URA index creation failed: {str(e)}")
        logger.error(f"URA index creation failed: {str(e)}")
        return False

if __name__ == "__main__":
    main()
