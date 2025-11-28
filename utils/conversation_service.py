import uuid
from datetime import datetime
from typing import List, Dict, Optional, Any
from firebase_admin import firestore
from config import settings
from utils.logger import get_logger

logger = get_logger(__name__)

class ConversationService:
    """Service for managing conversations and chat history."""
    
    def __init__(self, db: firestore.Client):
        self.db = db
        self.collection_name = "Omulimisa"
    
    def create_conversation(self, user_id: str) -> str:
        """Create a new conversation for a user."""
        try:
            conversation_id = str(uuid.uuid4())
            
            # Create conversation document
            doc_ref = self.db.collection(self.collection_name).document(user_id).collection("conversations").document(conversation_id)
            doc_ref.set({
                "created_at": firestore.SERVER_TIMESTAMP,
                "updated_at": firestore.SERVER_TIMESTAMP,
                "messages": [],
                "metadata": {
                    "total_messages": 0,
                    "last_activity": firestore.SERVER_TIMESTAMP,
                    "status": "active"
                }
            })
            
            logger.info(f"Created new conversation {conversation_id} for user {user_id}")
            return conversation_id
            
        except Exception as e:
            logger.error(f"Failed to create conversation for user {user_id}: {str(e)}")
            raise
    
    def add_message(
        self, 
        user_id: str, 
        conversation_id: str, 
        message: Dict[str, Any]
    ) -> bool:
        """Add a message to an existing conversation."""
        try:
            # Validate message structure
            if not self._validate_message(message):
                logger.warning(f"Invalid message structure: {message}")
                return False
            
            # Add timestamp if not present
            if "timestamp" not in message:
                message["timestamp"] = firestore.SERVER_TIMESTAMP
            
            # Update conversation
            doc_ref = self.db.collection(self.collection_name).document(user_id).collection("conversations").document(conversation_id)
            
            # Get current conversation to update metadata
            conv_doc = doc_ref.get()
            if conv_doc.exists:
                current_data = conv_doc.to_dict()
                total_messages = current_data.get("metadata", {}).get("total_messages", 0) + 1
                
                doc_ref.update({
                    "messages": firestore.ArrayUnion([message]),
                    "updated_at": firestore.SERVER_TIMESTAMP,
                    "metadata.total_messages": total_messages,
                    "metadata.last_activity": firestore.SERVER_TIMESTAMP
                })
                
                logger.debug(f"Added message to conversation {conversation_id} for user {user_id}")
                return True
            else:
                logger.warning(f"Conversation {conversation_id} not found for user {user_id}")
                return False
                
        except Exception as e:
            logger.error(f"Failed to add message to conversation {conversation_id}: {str(e)}")
            return False
    
    def get_conversation_history(
        self, 
        user_id: str, 
        conversation_id: str,
        limit: int = 50
    ) -> List[Dict[str, Any]]:
        """Get conversation history for a specific conversation."""
        try:
            doc_ref = self.db.collection(self.collection_name).document(user_id).collection("conversations").document(conversation_id)
            doc = doc_ref.get()
            
            if doc.exists:
                data = doc.to_dict()
                messages = data.get("messages", [])
                
                # Limit messages if specified
                if limit and len(messages) > limit:
                    messages = messages[-limit:]
                
                logger.debug(f"Retrieved {len(messages)} messages from conversation {conversation_id}")
                return messages
            else:
                logger.warning(f"Conversation {conversation_id} not found for user {user_id}")
                return []
                
        except Exception as e:
            logger.error(f"Failed to get conversation history: {str(e)}")
            return []
    
    def get_user_conversations(
        self, 
        user_id: str,
        limit: int = 20
    ) -> List[Dict[str, Any]]:
        """Get all conversations for a user."""
        try:
            conversations_ref = self.db.collection(self.collection_name).document(user_id).collection("conversations")
            
            # Query conversations ordered by last update
            query = conversations_ref.order_by("updated_at", direction=firestore.Query.DESCENDING).limit(limit)
            conversations = query.stream()
            
            result = []
            for conv in conversations:
                conv_data = conv.to_dict()
                result.append({
                    "id": conv.id,
                    "created_at": conv_data.get("created_at"),
                    "updated_at": conv_data.get("updated_at"),
                    "metadata": conv_data.get("metadata", {}),
                    "message_count": len(conv_data.get("messages", []))
                })
            
            logger.debug(f"Retrieved {len(result)} conversations for user {user_id}")
            return result
            
        except Exception as e:
            logger.error(f"Failed to get user conversations: {str(e)}")
            return []
    
    def update_conversation_metadata(
        self, 
        user_id: str, 
        conversation_id: str, 
        metadata: Dict[str, Any]
    ) -> bool:
        """Update conversation metadata."""
        try:
            doc_ref = self.db.collection(self.collection_name).document(user_id).collection("conversations").document(conversation_id)
            
            # Update metadata fields
            update_data = {"updated_at": firestore.SERVER_TIMESTAMP}
            for key, value in metadata.items():
                update_data[f"metadata.{key}"] = value
            
            doc_ref.update(update_data)
            
            logger.debug(f"Updated metadata for conversation {conversation_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to update conversation metadata: {str(e)}")
            return False
    
    def archive_conversation(self, user_id: str, conversation_id: str) -> bool:
        """Archive a conversation (mark as inactive)."""
        try:
            doc_ref = self.db.collection(self.collection_name).document(user_id).collection("conversations").document(conversation_id)
            
            doc_ref.update({
                "metadata.status": "archived",
                "updated_at": firestore.SERVER_TIMESTAMP
            })
            
            logger.info(f"Archived conversation {conversation_id} for user {user_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to archive conversation: {str(e)}")
            return False
    
    def delete_conversation(self, user_id: str, conversation_id: str) -> bool:
        """Delete a conversation completely."""
        try:
            doc_ref = self.db.collection(self.collection_name).document(user_id).collection("conversations").document(conversation_id)
            doc_ref.delete()
            
            logger.info(f"Deleted conversation {conversation_id} for user {user_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to delete conversation: {str(e)}")
            return False
    
    def cleanup_old_conversations(self, user_id: str, days_old: int = 30) -> int:
        """Clean up old conversations for a user."""
        try:
            from datetime import timedelta
            
            cutoff_date = datetime.now() - timedelta(days=days_old)
            
            conversations_ref = self.db.collection(self.collection_name).document(user_id).collection("conversations")
            query = conversations_ref.where("updated_at", "<", cutoff_date)
            
            deleted_count = 0
            for conv in query.stream():
                conv.delete()
                deleted_count += 1
            
            logger.info(f"Cleaned up {deleted_count} old conversations for user {user_id}")
            return deleted_count
            
        except Exception as e:
            logger.error(f"Failed to cleanup old conversations: {str(e)}")
            return 0
    
    def _validate_message(self, message: Dict[str, Any]) -> bool:
        """Validate message structure."""
        required_fields = ["role", "content"]
        
        # Check required fields
        for field in required_fields:
            if field not in message:
                return False
        
        # Validate role
        valid_roles = ["user", "assistant", "system"]
        if message["role"] not in valid_roles:
            return False
        
        # Validate content
        if not message["content"] or not isinstance(message["content"], str):
            return False
        
        return True
    
    def get_conversation_stats(self, user_id: str) -> Dict[str, Any]:
        """Get conversation statistics for a user."""
        try:
            conversations = self.get_user_conversations(user_id, limit=1000)
            
            if not conversations:
                return {
                    "total_conversations": 0,
                    "total_messages": 0,
                    "active_conversations": 0,
                    "average_messages_per_conversation": 0
                }
            
            total_conversations = len(conversations)
            total_messages = sum(conv.get("message_count", 0) for conv in conversations)
            active_conversations = sum(1 for conv in conversations if conv.get("metadata", {}).get("status") == "active")
            
            avg_messages = total_messages / total_conversations if total_conversations > 0 else 0
            
            stats = {
                "total_conversations": total_conversations,
                "total_messages": total_messages,
                "active_conversations": active_conversations,
                "average_messages_per_conversation": round(avg_messages, 2)
            }
            
            logger.debug(f"Retrieved conversation stats for user {user_id}: {stats}")
            return stats
            
        except Exception as e:
            logger.error(f"Failed to get conversation stats: {str(e)}")
            return {}
