import os
import json
import numpy as np
from typing import List, Dict, Optional, Tuple
from sentence_transformers import SentenceTransformer
import faiss
from config import settings
from utils.logger import get_logger

logger = get_logger(__name__)

class RAGEngine:
    """Advanced RAG engine for document retrieval and processing."""
    
    def __init__(self):
        self.sentence_transformer = None
        self.faiss_index = None
        self.documents = []
        self.index_dimension = None
        self._initialize()
    
    def _initialize(self):
        """Initialize the RAG engine components."""
        try:
            logger.info("=== RAG ENGINE INITIALIZATION START ===")
            logger.info(f"Model name: {settings.model_name}")
            logger.info(f"HF token available: {bool(settings.hf_token)}")
            logger.info(f"FAISS index path: {settings.faiss_index_path}")
            logger.info(f"FAISS documents path: {settings.faiss_documents_path}")
            
            # Initialize sentence transformer
            logger.info("Initializing sentence transformer...")
            self.sentence_transformer = SentenceTransformer(
                settings.model_name,
                token=settings.hf_token
            )
            self.index_dimension = self.sentence_transformer.get_sentence_embedding_dimension()
            logger.info(f"Sentence transformer initialized with dimension: {self.index_dimension}")
            
            # Load FAISS index if exists
            logger.info("Loading FAISS index...")
            self._load_faiss_index()
            
            # Initialize with sample documents if no index exists
            if not self.faiss_index:
                logger.info("No FAISS index found, initializing with sample agriculture documents...")
                self._initialize_with_sample_documents()
            else:
                logger.info(f"FAISS index loaded with {len(self.documents)} documents")
                
            logger.info("=== RAG ENGINE INITIALIZATION COMPLETE ===")
            logger.info("RAG Engine initialized successfully")
            
        except Exception as e:
            logger.error(f"=== RAG ENGINE INITIALIZATION ERROR ===")
            logger.error(f"Failed to initialize RAG Engine: {str(e)}")
            logger.error(f"Exception type: {type(e)}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
            raise
    
    def _load_faiss_index(self):
        """Load existing FAISS index and documents."""
        try:
            if os.path.exists(settings.faiss_index_path):
                self.faiss_index = faiss.read_index(settings.faiss_index_path)
                
                if os.path.exists(settings.faiss_documents_path):
                    with open(settings.faiss_documents_path, "r") as f:
                        self.documents = json.load(f)
                        
                logger.info(f"Loaded FAISS index with {len(self.documents)} documents")
            else:
                logger.info("No existing FAISS index found, will create new one")
                
        except Exception as e:
            logger.error(f"Failed to load FAISS index: {str(e)}")
            self.faiss_index = None
            self.documents = []
    
    def _initialize_with_sample_documents(self):
        """Initialize with sample agriculture-related documents."""
        sample_documents = [
            "Crop rotation is essential for maintaining soil fertility and reducing pest and disease pressure.",
            "Soil testing helps determine nutrient levels and pH, enabling proper fertilizer application.",
            "Integrated Pest Management (IPM) combines biological, cultural, and chemical methods for effective pest control.",
            "Organic farming practices focus on soil health, biodiversity, and avoiding synthetic inputs.",
            "Proper irrigation management is crucial for crop yield and water conservation.",
            "Composting organic matter improves soil structure and provides essential nutrients to crops.",
            "Cover crops help prevent soil erosion and improve soil organic matter content.",
            "Crop diversification reduces risk and improves farm resilience to climate variability.",
            "Sustainable agriculture practices protect the environment while maintaining productivity.",
            "Extension services provide farmers with technical knowledge and support for improved agricultural practices."
        ]
        
        for doc in sample_documents:
            self.add_document(doc)
        
        self._save_index()
        logger.info("Initialized with agriculture sample documents")
    
    def add_document(self, document: str) -> bool:
        """Add a new document to the index."""
        try:
            if not document or not document.strip():
                return False
                
            # Create new FAISS index if none exists
            if self.faiss_index is None:
                self.faiss_index = faiss.IndexFlatL2(self.index_dimension)
            
            # Generate embedding
            embedding = self.sentence_transformer.encode([document], convert_to_numpy=True)
            
            # Add to index
            self.faiss_index.add(embedding)
            self.documents.append(document)
            
            logger.debug(f"Added document: {document[:100]}...")
            return True
            
        except Exception as e:
            logger.error(f"Failed to add document: {str(e)}")
            return False
    
    def retrieve_relevant_documents(
        self, 
        query: str, 
        top_k: int = None,
        similarity_threshold: float = 0.2  # Lower threshold for speed
    ) -> List[Tuple[str, float]]:
        """Retrieve relevant documents based on query similarity. Optimized for speed."""
        try:
            if not self.faiss_index or not query:
                return []
            
            top_k = min(top_k or 1, 1)  # Only 1 document for <1s response
            
            # Fast embedding generation
            query_embedding = self.sentence_transformer.encode([query], convert_to_numpy=True, show_progress_bar=False)
            
            # Fast search
            distances, indices = self.faiss_index.search(query_embedding, top_k)
            
            # Quick results processing
            results = []
            for distance, idx in zip(distances[0], indices[0]):
                if idx < len(self.documents):
                    similarity = 1 / (1 + distance)
                    if similarity >= similarity_threshold:
                        results.append((self.documents[idx], similarity))
            
            return results[:1]  # Return only top result
            
        except Exception as e:
            logger.error(f"RAG retrieval error: {str(e)}")
            return []
    
    def semantic_search(
        self, 
        query: str, 
        top_k: int = None,
        include_scores: bool = True
    ) -> List[Dict[str, any]]:
        """Perform semantic search with enhanced metadata."""
        try:
            results = self.retrieve_relevant_documents(query, top_k)
            
            if not include_scores:
                return [{"content": doc, "metadata": {}} for doc, _ in results]
            
            enhanced_results = []
            for doc, score in results:
                # Safely handle different document types
                if isinstance(doc, str):
                    doc_content = doc
                    doc_length = len(doc)
                    doc_word_count = len(doc.split())
                elif isinstance(doc, dict):
                    doc_content = doc.get('content', str(doc))
                    doc_length = len(str(doc_content))
                    doc_word_count = len(str(doc_content).split())
                else:
                    doc_content = str(doc)
                    doc_length = len(doc_content)
                    doc_word_count = len(doc_content.split())
                
                enhanced_results.append({
                    "content": doc_content,
                    "similarity_score": score,
                    "metadata": {
                        "length": doc_length,
                        "word_count": doc_word_count,
                        "retrieved_at": str(np.datetime64('now'))
                    }
                })
            
            return enhanced_results
            
        except Exception as e:
            logger.error(f"Semantic search failed: {str(e)}")
            return []
    
    def batch_add_documents(self, documents: List[str]) -> int:
        """Add multiple documents efficiently."""
        try:
            if not documents:
                return 0
            
            # Generate embeddings for all documents
            embeddings = self.sentence_transformer.encode(documents, convert_to_numpy=True)
            
            # Create new index if none exists
            if self.faiss_index is None:
                self.faiss_index = faiss.IndexFlatL2(self.index_dimension)
            
            # Add to index
            self.faiss_index.add(embeddings)
            self.documents.extend(documents)
            
            logger.info(f"Added {len(documents)} documents in batch")
            return len(documents)
            
        except Exception as e:
            logger.error(f"Batch document addition failed: {str(e)}")
            return 0
    
    def _save_index(self):
        """Save the current index and documents."""
        try:
            # Ensure vector_db directory exists (now inside BUAIR_BOT folder)
            index_dir = os.path.dirname(settings.faiss_index_path)
            if index_dir and not os.path.exists(index_dir):
                os.makedirs(index_dir, exist_ok=True)
                logger.info(f"Created vector_db directory: {index_dir}")
            
            if self.faiss_index:
                faiss.write_index(self.faiss_index, settings.faiss_index_path)
                
            with open(settings.faiss_documents_path, "w") as f:
                json.dump(self.documents, f, indent=2)
                
            logger.info("Index and documents saved successfully")
            
        except Exception as e:
            logger.error(f"Failed to save index: {str(e)}")
    
    def get_index_stats(self) -> Dict[str, any]:
        """Get statistics about the current index."""
        try:
            stats = {
                "total_documents": len(self.documents),
                "index_dimension": self.index_dimension,
                "index_type": str(type(self.faiss_index)) if self.faiss_index else None,
                "index_exists": self.faiss_index is not None
            }
            
            if self.faiss_index:
                stats["index_size"] = self.faiss_index.ntotal
                
            return stats
            
        except Exception as e:
            logger.error(f"Failed to get index stats: {str(e)}")
            return {}
    
    def clear_index(self):
        """Clear the current index and documents."""
        try:
            self.faiss_index = None
            self.documents = []
            
            # Remove index files
            if os.path.exists(settings.faiss_index_path):
                os.remove(settings.faiss_index_path)
            if os.path.exists(settings.faiss_documents_path):
                os.remove(settings.faiss_documents_path)
                
            logger.info("Index cleared successfully")
            
        except Exception as e:
            logger.error(f"Failed to clear index: {str(e)}")

# Global RAG engine instance
rag_engine = RAGEngine()
