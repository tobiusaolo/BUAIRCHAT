# API Credentials
# This file contains credentials for external API services

# Other API credentials
UPLOAD_ENDPOINT = "https://phosai-main-api.onrender.com/upload/"
VOCIFY_ENDPOINT = "https://phosai-main-api.onrender.com/vocify"
TRANSLATE_ENDPOINT = "https://phosai-main-api.onrender.com/translate"
HF_TOKEN = ""

# Firebase credentials path
FIREBASE_CREDS_PATH = "./creds.json"

# RAG configuration - BUAIR Agriculture (now inside BUAIR_BOT folder)
FAISS_INDEX_PATH = "./vector_db/agriculture_index.faiss"
FAISS_DOCUMENTS_PATH = "./vector_db/agriculture_documents.json"
MAX_RETRIEVAL_DOCS = 5

# Security settings
SECRET_KEY = "your-secret-key-here"
ACCESS_TOKEN_EXPIRE_MINUTES = 30
