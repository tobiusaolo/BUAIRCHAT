import os
import logging
from typing import List
from credentials import UPLOAD_ENDPOINT, VOCIFY_ENDPOINT, TRANSLATE_ENDPOINT, HF_TOKEN, FIREBASE_CREDS_PATH, FAISS_INDEX_PATH, FAISS_DOCUMENTS_PATH, MAX_RETRIEVAL_DOCS, SECRET_KEY, ACCESS_TOKEN_EXPIRE_MINUTES

class Settings:
    """Simple configuration class with direct credential loading."""
    
    def __init__(self):
        # App settings
        self.app_name = "BUAIR Agriculture Agent"
        self.app_version = "1.0.0"
        
        # Server settings
        self.host = "0.0.0.0"
        self.port = 8000
        self.debug = False
        self.log_level = "INFO"
        
        # CORS settings
        self.allowed_origins = ["*"]
        
        # External API endpoints - loaded directly from credentials
        self.upload_endpoint = UPLOAD_ENDPOINT
        self.vocify_endpoint = VOCIFY_ENDPOINT
        self.translate_endpoint = TRANSLATE_ENDPOINT
        
        # Hugging Face settings - loaded directly from credentials
        self.hf_token = HF_TOKEN
        self.model_name = "all-MiniLM-L6-v2"
        
        # Firebase settings - loaded directly from credentials
        self.firebase_creds_path = FIREBASE_CREDS_PATH
        
        # RAG paths - loaded directly from credentials
        self.faiss_index_path = FAISS_INDEX_PATH
        self.faiss_documents_path = FAISS_DOCUMENTS_PATH
        self.max_retrieval_docs = MAX_RETRIEVAL_DOCS
        
        # Model quantization settings (for faster inference like ChatGPT)
        self.enable_quantization = True  # Enable quantization for 2-4x speedup
        self.quantization_dtype = "qint8"  # 8-bit quantization (qint8 or float16)
        
        # Fast response settings (target: <2.5 seconds on CPU)
        self.max_response_tokens = 120  # Generate enough tokens for complete responses
        self.max_response_words = 500  # Maximum words in response
        self.max_context_docs = 1  # Only 1 document
        self.max_doc_length = 300  # Increased document length for better context
        self.max_history_messages = 0  # No history for speed
        self.max_message_length = 150  # Message length
        self.response_timeout = 2.5  # 2.5 second timeout for complete responses
        self.use_rag_only = False  # Always use LLM, never RAG-only mode
        self.enable_response_cache = True  # Cache common responses
        self.cache_size = 100  # Cache size
        
        # Quantized model path (now inside BUAIR_BOT directory)
        import os
        base_dir = os.path.dirname(os.path.abspath(__file__))  # BUAIR_BOT directory
        self.quantized_model_path = os.path.join(base_dir, "quantized_model")
        
        # Print endpoint information on initialization
        self._print_endpoint_info()
    
    def _print_endpoint_info(self):
        """Print external API endpoint information."""
        logger = logging.getLogger(__name__)
        logger.info("=" * 60)
        logger.info("BUAIR Agriculture Agent - External API Endpoints")
        logger.info("=" * 60)
        logger.info(f"Transcribe Endpoint (ASR): {self.upload_endpoint}")
        logger.info(f"Vocify Endpoint (TTS): {self.vocify_endpoint}")
        logger.info(f"Translate Endpoint: {self.translate_endpoint}")
        logger.info("=" * 60)
        
        # Security - loaded directly from credentials
        self.secret_key = SECRET_KEY
        self.access_token_expire_minutes = ACCESS_TOKEN_EXPIRE_MINUTES

# Create settings instance
settings = Settings()
