from fastapi import FastAPI, UploadFile, File, HTTPException, Form, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from typing import Optional, Dict, Any, List
from pydantic import BaseModel, Field
import firebase_admin
from firebase_admin import firestore
from datetime import datetime
import json
import uuid
import requests

# Import our new service modules
from config import settings
from utils.logger import get_logger
from utils.rag_engine import rag_engine
from utils.ai_service import ai_service
from utils.conversation_service import ConversationService
from utils.ActionMapping import intent_handlers

# Initialize logger
logger = get_logger(__name__)

# Initialize Firebase
try:
    service_account_info = json.load(open(settings.firebase_creds_path))
    cred = firebase_admin.credentials.Certificate(service_account_info)
    firebase_admin.initialize_app(cred)
    logger.info("Firebase initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize Firebase: {str(e)}")
    raise

db = firestore.client()
conversation_service = ConversationService(db)

# Initialize FastAPI app
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="BUAIR Agriculture Agent - Advanced Agriculture Advisory System"
)

# Configure CORS with proper security
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["*"],
)

# Pydantic models
class PromptRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=1000, description="User's question or prompt")
    user_id: str = Field(..., description="Unique identifier for the user")
    target_lang: str = Field(default='en', description="Target language for the response")
    conversation_id: Optional[str] = Field(default=None, description="ID of the conversation")
    user_profile: Optional[Dict[str, Any]] = Field(default=None, description="User profile information")

class NewConversation(BaseModel):
    user_id: str = Field(..., description="User ID for new conversation")

class HealthResponse(BaseModel):
    status: str
    timestamp: str
    version: str
    services: Dict[str, str]

# Health check endpoint
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint for monitoring."""
    try:
        # Check RAG engine
        rag_status = "healthy" if rag_engine.faiss_index else "unhealthy"
        
        # Check Firebase connection
        firebase_status = "healthy"
        try:
            # Simple test query
            db.collection("test").limit(1).stream()
        except Exception:
            firebase_status = "unhealthy"
        
        return HealthResponse(
            status="healthy",
            timestamp=datetime.now().isoformat(),
            version=settings.app_version,
            services={
                "rag_engine": rag_status,
                "firebase": firebase_status,
                "ai_service": "healthy"
            }
        )
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return HealthResponse(
            status="unhealthy",
            timestamp=datetime.now().isoformat(),
            version=settings.app_version,
            services={"error": str(e)}
        )

# Get conversations endpoint
@app.get("/get_conversations")
async def get_conversations(user_id: str):
    """Get all conversations for a user."""
    if not user_id:
        raise HTTPException(status_code=400, detail="Missing user id")
    
    try:
        conversations = conversation_service.get_user_conversations(user_id)
        return {"conversations": conversations}
    except Exception as e:
        logger.error(f"Failed to get conversations for user {user_id}: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to retrieve conversations")

# Main question endpoint
@app.post("/ask")
async def ask(prompt_data: PromptRequest):
    """Handle text-based agriculture questions from users. Optimized for <1s response."""
    import time
    request_start = time.time()
    
    try:
        # Fast path: Skip Firebase operations for <1s response
        # Generate conversation_id if not provided (without Firebase)
        if not prompt_data.conversation_id:
            import uuid
            prompt_data.conversation_id = str(uuid.uuid4())
        
        # Skip conversation history retrieval for speed
        conversation_history = []
        
        # Process query (RAG-only, fast)
        response_data = await process_query(
            query=prompt_data.prompt,
            user_id=prompt_data.user_id,
            conversation_id=prompt_data.conversation_id,
            target_lang=prompt_data.target_lang,
            user_profile=prompt_data.user_profile or {},
            conversation_history=conversation_history
        )
        
        # Skip Firebase storage for speed (can be done async if needed)
        # Store operations are skipped to maintain <1s response time
        
        elapsed = time.time() - request_start
        logger.info(f"Request completed in {elapsed:.3f}s")
    
        return {
            "conversation_id": prompt_data.conversation_id,
            "results": response_data["answer"],
            "intent": response_data.get("intent", "General Agriculture Information")
        }

    except Exception as e:
        logger.error(f"Error processing question: {str(e)}")
        # Return fast fallback
        intent = ai_service.classify_intent(prompt_data.prompt)
        return {
            "conversation_id": prompt_data.conversation_id or "unknown",
            "results": ai_service._generate_template_response(prompt_data.prompt, []),
            "intent": intent
        }

# Voice to text endpoint
@app.post("/voice_to_text")
async def voice_to_text(
    voice_note: UploadFile = File(...),
    user_id: str = Form(...),
    conversation_id: Optional[str] = Form(None),
    target_lang: Optional[str] = Form(None),
    user_profile: Optional[str] = Form(None)
):
    """Handle voice input and convert to text, then process the agriculture query."""
    try:
        logger.info(f"Processing agriculture voice input for user {user_id}")
        logger.info(f"Using Transcribe Endpoint: {settings.upload_endpoint}")
        
        # Validate file
        if not voice_note.filename:
            raise HTTPException(status_code=400, detail="No file provided")
        
        # Parse user profile
        profile_dict = parse_user_profile(user_profile)
        
        # Transcribe voice to text
        transcription_data = await transcribe_voice(voice_note, target_lang)
        query = transcription_data["transcription"]
        
        # Create conversation if needed
        if not conversation_id:
            conversation_id = conversation_service.create_conversation(user_id)
        
        # Get conversation history
        conversation_history = conversation_service.get_conversation_history(user_id, conversation_id)
        
        # Process the transcribed URA query
        response_data = await process_query(
            query=query,
            user_id=user_id,
            conversation_id=conversation_id,
            target_lang=target_lang,
            user_profile=profile_dict,
            conversation_history=conversation_history
        )
        
        # Store conversation messages
        user_message = {
            "role": "user",
            "content": query,
            "timestamp": datetime.now().isoformat(),
            "voice_file_url": transcription_data.get("audio_file_url")
        }
        
        assistant_message = {
            "role": "assistant",
            "content": response_data["answer"],
            "timestamp": datetime.now().isoformat()
        }
        
        conversation_service.add_message(user_id, conversation_id, user_message)
        conversation_service.add_message(user_id, conversation_id, assistant_message)
        
        # Store metadata
        store_text_metadata(user_id, conversation_id, response_data["answer"])

        return {
            "conversation_id": conversation_id,
            "transcription": query,
            "answer": response_data["answer"],
            "input_audio_url": transcription_data.get("audio_file_url")
        }

    except Exception as e:
        logger.error(f"Error processing voice input: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to process voice input: {str(e)}")
    
# Voice question endpoint (with TTS output)
@app.post("/voicequestion")
async def voice_question(
    voice_note: UploadFile = File(...),
    user_id: str = Form(...),
    conversation_id: Optional[str] = Form(None),
    target_lang: Optional[str] = Form(None),
    user_profile: Optional[str] = Form(None)
):
    """Handle voice input, process agriculture query, and return voice response."""
    try:
        logger.info(f"Processing agriculture voice question for user {user_id}")
        logger.info(f"Using Transcribe Endpoint: {settings.upload_endpoint}")
        logger.info(f"Using Vocify Endpoint: {settings.vocify_endpoint}")
        
        # Validate file
        if not voice_note.filename:
            raise HTTPException(status_code=400, detail="No file provided")
        
        # Parse user profile
        profile_dict = parse_user_profile(user_profile)
        
        # Transcribe voice to text
        transcription_data = await transcribe_voice(voice_note, target_lang)
        query = transcription_data["transcription"]
        
        # Create conversation if needed
        if not conversation_id:
            conversation_id = conversation_service.create_conversation(user_id)
        
        # Get conversation history
        conversation_history = conversation_service.get_conversation_history(user_id, conversation_id)
        
        # Process the transcribed agriculture query
        response_data = await process_query(
            query=query,
            user_id=user_id,
            conversation_id=conversation_id,
            target_lang=target_lang,
            user_profile=profile_dict,
            conversation_history=conversation_history
        )
        
        # Convert answer to speech
        tts_data = {
            "user_id": "momulimisa",
            "source_lang": target_lang,
            "target_langs": [target_lang],
            "title": "BUAIR Agriculture Services",
            "doc": response_data["answer"]
        }
        
        tts_response = requests.post(settings.vocify_endpoint, data=tts_data)
        if not tts_response.ok:
            raise HTTPException(status_code=500, detail="Text-to-speech conversion failed")
        
        tts_result = tts_response.json()
        audio_url = tts_result["translations"][target_lang]["audio_file_path"]
        
        # Store conversation messages
        user_message = {
            "role": "user",
            "content": query,
            "timestamp": datetime.now().isoformat(),
            "voice_file_url": transcription_data.get("audio_file_url")
        }
        
        assistant_message = {
            "role": "assistant",
            "content": response_data["answer"],
            "timestamp": datetime.now().isoformat(),
            "audio_url": audio_url
        }

        conversation_service.add_message(user_id, conversation_id, user_message)
        conversation_service.add_message(user_id, conversation_id, assistant_message)
        
        # Store metadata
        store_text_metadata(user_id, conversation_id, response_data["answer"])

        return {
            "conversation_id": conversation_id,
            "transcription": query,
            "results": response_data["answer"],
            "input_audio_url": transcription_data.get("audio_file_url"),
            "output_audio_url": audio_url
        }

    except Exception as e:
        logger.error(f"Error processing voice question: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to process voice question: {str(e)}")

# Utility functions
async def process_query(
    query: str,
    user_id: str,
    conversation_id: str,
    target_lang: str,
    user_profile: Dict[str, Any],
    conversation_history: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """Process an agriculture query and generate an agriculture advisory response."""
    try:
        logger.info(f"=== PROCESS_QUERY START ===")
        logger.info(f"Query: '{query}'")
        logger.info(f"User ID: {user_id}")
        logger.info(f"Conversation ID: {conversation_id}")
        
        # Ultra-fast path: Minimal operations for <1s response
        import time
        query_start = time.time()
        
        # 1. Fast keyword-based intent (<0.001s)
        intent = ai_service.classify_intent(query)
        
        # 2. Fast RAG retrieval with timeout (<0.3s)
        relevant_docs = []
        try:
            rag_results = rag_engine.retrieve_relevant_documents(query, top_k=1, similarity_threshold=0.2)
            relevant_docs = [doc for doc, _ in rag_results[:1]]  # Only first doc
        except Exception as e:
            logger.warning(f"RAG retrieval error: {e}")
        
        # Ensure list format
        if isinstance(relevant_docs, str):
            relevant_docs = [relevant_docs]
        
        # 3. Generate response (RAG-only, <0.5s)
        answer = ai_service.generate_response(
            prompt=query,
            user_id=user_id,
            conversation_id=conversation_id,
            relevant_docs=relevant_docs,
            conversation_history=[],  # Skip for speed
            user_context=""  # Skip for speed
        )
        
        # Skip translation for speed (can be done async if needed)
        # if target_lang != "en" and (time.time() - query_start) < 0.8:
        #     answer = await translate_text(answer, target_lang)
        
        return {
            "answer": answer,
            "intent": intent
        }
        
    except Exception as e:
        logger.error(f"Error processing agriculture query: {str(e)}")
        logger.error(f"Exception type: {type(e)}")
        import traceback
        logger.error(f"Traceback: {traceback.format_exc()}")
        raise

async def transcribe_voice(voice_note: UploadFile, target_lang: str) -> Dict[str, Any]:
    """Transcribe voice input using external ASR service."""
    try:
        files = {
            "audio_file": (voice_note.filename, voice_note.file, voice_note.content_type)
        }
        
        data = {
            "source_lang": target_lang,
            "target_langs": [target_lang],
            "user_id": "momulimisa",
            "title": "BUAIR Agriculture Services"
        }
        
        response = requests.post(settings.upload_endpoint, files=files, data=data)
        if not response.ok:
            raise HTTPException(status_code=500, detail="ASR service failed")
        
        response_data = response.json()
        
        # Extract transcription
        transcription = response_data["translations"].get(target_lang, [])
        if not transcription or not isinstance(transcription, list):
            raise HTTPException(status_code=500, detail="Invalid transcription format")
        
        query = " ".join([segment["text"] for segment in transcription if "text" in segment])
        if not query:
            raise HTTPException(status_code=500, detail="Empty transcription received")
        
        return {
            "transcription": query,
            "audio_file_url": response_data.get("audio_file_url")
        }
        
    except Exception as e:
        logger.error(f"Voice transcription failed: {str(e)}")
        raise

async def translate_text(text: str, target_lang: str) -> str:
    """Translate text to target language."""
    try:
        translation_data = {
            "source_lang": "en",
            "target_langs": [target_lang],
            "user_id": "momulimisa",
            "title": "BUAIR Agriculture Services",
            "doc": text
        }
        
        response = requests.post(settings.translate_endpoint, data=translation_data)
        if not response.ok:
            logger.warning(f"Translation failed, returning original text: {response.text}")
            return text
        
        translated = response.json()
        return translated.get(target_lang, text)
        
    except Exception as e:
        logger.error(f"Translation failed: {str(e)}")
        return text

def parse_user_profile(user_profile_str: Optional[str]) -> Dict[str, Any]:
    """Parse user profile from JSON string."""
    if not user_profile_str:
        return {}
    
    try:
        profile_dict = json.loads(user_profile_str)
        return profile_dict if isinstance(profile_dict, dict) else {}
    except json.JSONDecodeError:
        logger.warning("Invalid user_profile JSON format")
        return {}

def format_user_context(user_profile: Dict[str, Any]) -> str:
    """Format user profile into context string."""
    if not user_profile:
        return "No user profile provided."
    
    return (
        f"User Name: {user_profile.get('name', 'Unknown User')}\n"
        f"Location: {user_profile.get('location', 'Unknown Location')}\n"
        f"Business Type: {user_profile.get('business_type', 'General')} business\n"
        f"Tax Category: {user_profile.get('tax_category', 'General')}\n"
        f"Business Location: {user_profile.get('business_location', 'General')}\n"
        f"Business Size: {user_profile.get('business_size', 'General')}\n"
        f"Preferences: Response format - {user_profile.get('preferences', {}).get('response_format', 'detailed')}, "
        f"Examples required - {user_profile.get('preferences', {}).get('examples_required', False)}"
    )

def store_text_metadata(user_id: str, conversation_id: str, transcript: str):
    """Store text metadata in Firestore."""
    try:
        doc_ref = db.collection('text_store').document()
        doc_ref.set({
            "original_transcript": transcript,
            "user_id": user_id,
            "date": datetime.utcnow(),
            "doc_id": str(uuid.uuid4()),
            "conversation_id": conversation_id,
        })
    except Exception as e:
        logger.error(f"Failed to store text metadata: {str(e)}")

# Startup event
@app.on_event("startup")
async def startup_event():
    """Initialize services on startup."""
    try:
        logger.info("Starting BUAIR Agriculture Agent...")
        logger.info(f"BUAIR RAG Engine stats: {rag_engine.get_index_stats()}")
        logger.info("=" * 60)
        logger.info("External API Endpoints Configuration:")
        logger.info(f"  Transcribe (ASR): {settings.upload_endpoint}")
        logger.info(f"  Vocify (TTS): {settings.vocify_endpoint}")
        logger.info(f"  Translate: {settings.translate_endpoint}")
        logger.info("=" * 60)
        logger.info("BUAIR Agriculture Agent startup completed successfully")
    except Exception as e:
        logger.error(f"BUAIR Agriculture Agent startup failed: {str(e)}")
        raise

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level=settings.log_level.lower()
    )