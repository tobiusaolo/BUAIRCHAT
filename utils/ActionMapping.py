from utils.rag_engine import rag_engine
from utils.ai_service import ai_service

def handle_tax_registration(user_query, user_profile=None):
    """
    Handles user queries related to tax registration and TIN using RAG and AI.

    Parameters:
    - user_query (str): The user's input query.
    - user_profile (dict): Dictionary containing user's profile information.

    Returns:
    - response (str): AI-generated URA tax registration information.
    """
    # Ensure user_profile is a dictionary
    user_profile = user_profile if isinstance(user_profile, dict) else {}
    
    # Retrieve relevant documents using RAG engine
    relevant_docs = [doc for doc, _ in rag_engine.retrieve_relevant_documents(user_query)]
    
    # Generate AI response using RAG context
    response = ai_service.generate_response(
        prompt=user_query,
        user_id=user_profile.get("user_id", "unknown"),
        conversation_id=user_profile.get("conversation_id", "unknown"),
        relevant_docs=relevant_docs,
        conversation_history=[],
        user_context=format_user_context(user_profile)
    )
    
    return response

def handle_income_tax(user_query, user_profile=None):
    """
    Handles user queries related to income tax and PAYE using RAG and AI.

    Parameters:
    - user_query (str): The user's input query.
    - user_profile (dict): Dictionary containing user's profile information.

    Returns:
    - response (str): AI-generated URA income tax information.
    """
    # Ensure user_profile is a dictionary
    user_profile = user_profile if isinstance(user_profile, dict) else {}
    
    # Retrieve relevant documents using RAG engine
    relevant_docs = [doc for doc, _ in rag_engine.retrieve_relevant_documents(user_query)]
    
    # Generate AI response using RAG context
    response = ai_service.generate_response(
        prompt=user_query,
        user_id=user_profile.get("user_id", "unknown"),
        conversation_id=user_profile.get("conversation_id", "unknown"),
        relevant_docs=relevant_docs,
        conversation_history=[],
        user_context=format_user_context(user_profile)
    )
    
    return response

def handle_corporate_tax(user_query, user_profile=None):
    """
    Handles user queries related to corporate tax and business compliance using RAG and AI.

    Parameters:
    - user_query (str): The user's input query.
    - user_profile (dict): Dictionary containing user's profile information.

    Returns:
    - response (str): AI-generated URA corporate tax information.
    """
    # Ensure user_profile is a dictionary
    user_profile = user_profile if isinstance(user_profile, dict) else {}
    
    # Retrieve relevant documents using RAG engine
    relevant_docs = [doc for doc, _ in rag_engine.retrieve_relevant_documents(user_query)]
    
    # Generate AI response using RAG context
    response = ai_service.generate_response(
        prompt=user_query,
        user_id=user_profile.get("user_id", "unknown"),
        conversation_id=user_profile.get("conversation_id", "unknown"),
        relevant_docs=relevant_docs,
        conversation_history=[],
        user_context=format_user_context(user_profile)
    )
    
    return response

def handle_vat(user_query, user_profile=None):
    """
    Handles user queries related to VAT (Value Added Tax) using RAG and AI.

    Parameters:
    - user_query (str): The user's input query.
    - user_profile (dict): Dictionary containing user's profile information.

    Returns:
    - response (str): AI-generated URA VAT information.
    """
    # Ensure user_profile is a dictionary
    user_profile = user_profile if isinstance(user_profile, dict) else {}
    
    # Retrieve relevant documents using RAG engine
    relevant_docs = [doc for doc, _ in rag_engine.retrieve_relevant_documents(user_query)]
    
    # Generate AI response using RAG context
    response = ai_service.generate_response(
            prompt=user_query,
        user_id=user_profile.get("user_id", "unknown"),
        conversation_id=user_profile.get("conversation_id", "unknown"),
            relevant_docs=relevant_docs,
        conversation_history=[],
        user_context=format_user_context(user_profile)
        )
    
    return response

def handle_tax_returns(user_query, user_profile=None):
    """
    Handles user queries related to tax returns and filing using RAG and AI.

    Parameters:
    - user_query (str): The user's input query.
    - user_profile (dict): Dictionary containing user's profile information.

    Returns:
    - response (str): AI-generated URA tax returns information.
    """
    # Ensure user_profile is a dictionary
    user_profile = user_profile if isinstance(user_profile, dict) else {}
    
    # Retrieve relevant documents using RAG engine
    relevant_docs = [doc for doc, _ in rag_engine.retrieve_relevant_documents(user_query)]
    
    # Generate AI response using RAG context
    response = ai_service.generate_response(
        prompt=user_query,
        user_id=user_profile.get("user_id", "unknown"),
        conversation_id=user_profile.get("conversation_id", "unknown"),
        relevant_docs=relevant_docs,
        conversation_history=[],
        user_context=format_user_context(user_profile)
    )
    
    return response

def handle_ura_qa(user_query, user_profile=None):
    """
    Handles general URA questions and answers using RAG and AI.

    Parameters:
    - user_query (str): The user's input query.
    - user_profile (dict): Dictionary containing user's profile information.

    Returns:
    - response (str): AI-generated URA information based on available knowledge.
    """
    # Ensure user_profile is a dictionary
    user_profile = user_profile if isinstance(user_profile, dict) else {}
    
    # Retrieve relevant documents using RAG engine
    relevant_docs = [doc for doc, _ in rag_engine.retrieve_relevant_documents(user_query)]
    
    # Generate AI response using RAG context
    response = ai_service.generate_response(
        prompt=user_query,
        user_id=user_profile.get("user_id", "unknown"),
        conversation_id=user_profile.get("conversation_id", "unknown"),
        relevant_docs=relevant_docs,
        conversation_history=[],
        user_context=format_user_context(user_profile)
    )
    
    return response

def handle_general_queries(user_query, user_profile=None):
    """
    Handles general user queries that don't fit specific intents using RAG and AI.

    Parameters:
    - user_query (str): The user's input query.
    - user_profile (dict): Dictionary containing user's profile information.

    Returns:
    - response (str): AI-generated URA information or guidance.
    """
    import logging
    logger = logging.getLogger(__name__)
    
    logger.info(f"=== HANDLE_GENERAL_QUERIES START ===")
    logger.info(f"Query: '{user_query}'")
    logger.info(f"User profile: {user_profile}")
    
    # Ensure user_profile is a dictionary
    user_profile = user_profile if isinstance(user_profile, dict) else {}
    
    # Retrieve relevant documents using RAG engine
    logger.info("Step 1: Retrieving documents from RAG engine...")
    try:
        relevant_docs = [doc for doc, _ in rag_engine.retrieve_relevant_documents(user_query)]
        logger.info(f"RAG engine returned {len(relevant_docs)} documents")
        if relevant_docs:
            # Safely handle document preview
            doc = relevant_docs[0]
            if isinstance(doc, str):
                doc_preview = doc[:100] + "..." if len(doc) > 100 else doc
            else:
                doc_preview = str(doc)[:100] + "..." if len(str(doc)) > 100 else str(doc)
            logger.info(f"Sample document: {doc_preview}")
        else:
            logger.info("No documents retrieved from RAG engine")
    except Exception as e:
        logger.error(f"RAG engine error: {str(e)}")
        relevant_docs = []
    
    # Generate AI response using RAG context
    logger.info("Step 2: Generating AI response...")
    try:
        response = ai_service.generate_response(
            prompt=user_query,
            user_id=user_profile.get("user_id", "unknown"),
            conversation_id=user_profile.get("conversation_id", "unknown"),
            relevant_docs=relevant_docs,
            conversation_history=[],
            user_context=format_user_context(user_profile)
        )
        # Safely handle response preview
        if isinstance(response, str):
            response_preview = response[:100] + "..." if len(response) > 100 else response
        else:
            response_preview = str(response)[:100] + "..." if len(str(response)) > 100 else str(response)
        logger.info(f"AI response generated: {response_preview}")
    except Exception as e:
        logger.error(f"AI response generation error: {str(e)}")
        response = "I apologize, but I'm experiencing technical difficulties. Please contact URA directly for assistance with your tax query."
    
    logger.info("=== HANDLE_GENERAL_QUERIES COMPLETE ===")
    return response

def format_user_context(user_profile: dict) -> str:
    """Format user profile into context string for AI responses."""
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

# Mapping intents to handler functions
intent_handlers = {
    "Tax Registration": handle_tax_registration,
    "Income Tax": handle_income_tax,
    "Corporate Tax": handle_corporate_tax,
    "VAT (Value Added Tax)": handle_vat,
    "Tax Returns": handle_tax_returns,
    "URA Q&A": handle_ura_qa,
    "General URA Information": handle_general_queries
}