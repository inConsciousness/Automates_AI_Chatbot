"""
WhatsApp Business API integration for the chatbot
"""

import json
import logging
import requests
from typing import Dict, List, Optional
from dataclasses import dataclass
from datetime import datetime

from config import config
from .models import ChatbotModel, ChatResponse

logger = logging.getLogger(__name__)

@dataclass
class WhatsAppMessage:
    """WhatsApp message structure"""
    from_number: str
    to_number: str
    message_type: str
    text: Optional[str] = None
    media_url: Optional[str] = None
    timestamp: Optional[str] = None
    message_id: Optional[str] = None

@dataclass
class WhatsAppResponse:
    """WhatsApp response structure"""
    message_id: str
    status: str
    timestamp: str

class WhatsAppClient:
    """WhatsApp Business API client"""
    
    def __init__(self):
        self.api_token = config.whatsapp_api_token
        self.phone_number_id = config.whatsapp_phone_number_id
        self.verify_token = config.whatsapp_verify_token
        self.base_url = "https://graph.facebook.com/v18.0"
        
        if not self.api_token or not self.phone_number_id:
            raise ValueError("WhatsApp API token and phone number ID are required")
    
    def send_text_message(self, to_number: str, text: str) -> WhatsAppResponse:
        """Send text message via WhatsApp"""
        try:
            url = f"{self.base_url}/{self.phone_number_id}/messages"
            
            headers = {
                "Authorization": f"Bearer {self.api_token}",
                "Content-Type": "application/json"
            }
            
            payload = {
                "messaging_product": "whatsapp",
                "to": to_number,
                "type": "text",
                "text": {"body": text}
            }
            
            response = requests.post(url, headers=headers, json=payload)
            response.raise_for_status()
            
            result = response.json()
            return WhatsAppResponse(
                message_id=result["messages"][0]["id"],
                status="sent",
                timestamp=datetime.now().isoformat()
            )
            
        except Exception as e:
            logger.error(f"Error sending WhatsApp message: {e}")
            raise
    
    def send_interactive_message(self, to_number: str, text: str, buttons: List[str]) -> WhatsAppResponse:
        """Send interactive message with buttons"""
        try:
            url = f"{self.base_url}/{self.phone_number_id}/messages"
            
            headers = {
                "Authorization": f"Bearer {self.api_token}",
                "Content-Type": "application/json"
            }
            
            # Create button components
            button_components = []
            for i, button_text in enumerate(buttons[:3]):  # WhatsApp allows max 3 buttons
                button_components.append({
                    "type": "reply",
                    "reply": {
                        "id": f"btn_{i}",
                        "title": button_text
                    }
                })
            
            payload = {
                "messaging_product": "whatsapp",
                "to": to_number,
                "type": "interactive",
                "interactive": {
                    "type": "button",
                    "body": {"text": text},
                    "action": {
                        "buttons": button_components
                    }
                }
            }
            
            response = requests.post(url, headers=headers, json=payload)
            response.raise_for_status()
            
            result = response.json()
            return WhatsAppResponse(
                message_id=result["messages"][0]["id"],
                status="sent",
                timestamp=datetime.now().isoformat()
            )
            
        except Exception as e:
            logger.error(f"Error sending interactive WhatsApp message: {e}")
            raise
    
    def send_template_message(self, to_number: str, template_name: str, parameters: Dict[str, str]) -> WhatsAppResponse:
        """Send template message"""
        try:
            url = f"{self.base_url}/{self.phone_number_id}/messages"
            
            headers = {
                "Authorization": f"Bearer {self.api_token}",
                "Content-Type": "application/json"
            }
            
            # Convert parameters to WhatsApp format
            template_parameters = []
            for key, value in parameters.items():
                template_parameters.append({
                    "type": "text",
                    "text": value
                })
            
            payload = {
                "messaging_product": "whatsapp",
                "to": to_number,
                "type": "template",
                "template": {
                    "name": template_name,
                    "language": {"code": "en"},
                    "components": [
                        {
                            "type": "body",
                            "parameters": template_parameters
                        }
                    ]
                }
            }
            
            response = requests.post(url, headers=headers, json=payload)
            response.raise_for_status()
            
            result = response.json()
            return WhatsAppResponse(
                message_id=result["messages"][0]["id"],
                status="sent",
                timestamp=datetime.now().isoformat()
            )
            
        except Exception as e:
            logger.error(f"Error sending template WhatsApp message: {e}")
            raise

class WhatsAppChatbot:
    """Main WhatsApp chatbot handler"""
    
    def __init__(self):
        self.whatsapp_client = WhatsAppClient()
        self.chatbot_model = ChatbotModel()
        self.session_store = {}  # In production, use Redis or database
    
    def process_webhook(self, webhook_data: Dict) -> Dict:
        """Process incoming webhook from WhatsApp"""
        try:
            # Verify webhook
            if webhook_data.get("object") != "whatsapp_business_account":
                return {"status": "error", "message": "Invalid webhook object"}
            
            # Process messages
            for entry in webhook_data.get("entry", []):
                for change in entry.get("changes", []):
                    if change.get("value", {}).get("messages"):
                        for message in change["value"]["messages"]:
                            self._process_message(message)
            
            return {"status": "success"}
            
        except Exception as e:
            logger.error(f"Error processing webhook: {e}")
            return {"status": "error", "message": str(e)}
    
    def _process_message(self, message_data: Dict):
        """Process individual message"""
        try:
            # Extract message details
            message = WhatsAppMessage(
                from_number=message_data["from"],
                to_number=message_data["to"],
                message_type=message_data["type"],
                text=message_data.get("text", {}).get("body"),
                timestamp=message_data.get("timestamp"),
                message_id=message_data.get("id")
            )
            
            # Only process text messages for now
            if message.message_type != "text" or not message.text:
                return
            
            # Get user session
            session = self._get_user_session(message.from_number)
            
            # Generate chatbot response
            chat_response = self.chatbot_model.generate_response(message.text, session.get("context", []))
            
            # Update session
            session["context"] = session.get("context", []) + [message.text, chat_response.message]
            session["last_interaction"] = datetime.now().isoformat()
            self._update_user_session(message.from_number, session)
            
            # Send response
            if chat_response.suggested_actions:
                self.whatsapp_client.send_interactive_message(
                    message.from_number,
                    chat_response.message,
                    chat_response.suggested_actions
                )
            else:
                self.whatsapp_client.send_text_message(
                    message.from_number,
                    chat_response.message
                )
            
            # Log interaction
            self._log_interaction(message, chat_response)
            
        except Exception as e:
            logger.error(f"Error processing message: {e}")
            # Send error message to user
            try:
                self.whatsapp_client.send_text_message(
                    message_data["from"],
                    "I'm sorry, I'm having trouble processing your message right now. Please try again later."
                )
            except:
                pass
    
    def _get_user_session(self, phone_number: str) -> Dict:
        """Get user session data"""
        return self.session_store.get(phone_number, {
            "phone_number": phone_number,
            "context": [],
            "created_at": datetime.now().isoformat(),
            "last_interaction": datetime.now().isoformat()
        })
    
    def _update_user_session(self, phone_number: str, session: Dict):
        """Update user session data"""
        self.session_store[phone_number] = session
    
    def _log_interaction(self, message: WhatsAppMessage, response: ChatResponse):
        """Log user interaction for analytics"""
        interaction_log = {
            "timestamp": datetime.now().isoformat(),
            "user_phone": message.from_number,
            "user_message": message.text,
            "bot_response": response.message,
            "intent": response.intent,
            "confidence": response.confidence,
            "entities": response.entities
        }
        
        logger.info(f"Interaction logged: {interaction_log}")
        
        # In production, save to database or analytics service
        # self._save_to_analytics(interaction_log)
    
    def send_welcome_message(self, phone_number: str):
        """Send welcome message to new users"""
        welcome_text = """🍕 Welcome to GTA Cloud Kitchen! 

I'm your AI assistant, ready to help you with:
• Viewing our delicious menu
• Placing orders
• Checking delivery times
• Getting contact information

Just send me a message to get started!"""
        
        buttons = ["View Menu", "Place Order", "Contact Us"]
        
        try:
            self.whatsapp_client.send_interactive_message(phone_number, welcome_text, buttons)
        except Exception as e:
            logger.error(f"Error sending welcome message: {e}")
    
    def send_order_confirmation(self, phone_number: str, order_details: Dict):
        """Send order confirmation message"""
        confirmation_text = f"""✅ Order Confirmed!

Order ID: {order_details.get('order_id', 'N/A')}
Items: {order_details.get('items', [])}
Total: ${order_details.get('total', 0):.2f}
Delivery Time: {order_details.get('delivery_time', '30-45 minutes')}

Thank you for choosing GTA Cloud Kitchen! 🍕"""
        
        try:
            self.whatsapp_client.send_text_message(phone_number, confirmation_text)
        except Exception as e:
            logger.error(f"Error sending order confirmation: {e}")
    
    def verify_webhook(self, mode: str, token: str, challenge: str) -> Optional[str]:
        """Verify webhook for WhatsApp API setup"""
        if mode == "subscribe" and token == self.verify_token:
            return challenge
        return None
