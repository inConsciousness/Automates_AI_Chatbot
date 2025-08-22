"""
Core chatbot model implementation using transformers
"""

import os
import json
import logging
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

import torch
import numpy as np
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM,
    pipeline,
    GenerationConfig
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import config

logger = logging.getLogger(__name__)

@dataclass
class ChatResponse:
    """Response structure for chatbot interactions"""
    message: str
    confidence: float
    intent: str
    entities: Dict[str, str]
    suggested_actions: List[str]

class ChatbotModel:
    """Main chatbot model using transformer-based NLP"""
    
    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or config.model_name
        self.model_path = config.model_path
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Initialize components
        self.tokenizer = None
        self.model = None
        self.qa_pipeline = None
        self.intent_classifier = None
        self.entity_extractor = None
        
        # Load model
        self._load_model()
        
        # Initialize knowledge base
        self.knowledge_base = self._initialize_knowledge_base()
        
    def _load_model(self):
        """Load the transformer model and tokenizer"""
        try:
            logger.info(f"Loading model: {self.model_name}")
            
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                use_auth_token=config.huggingface_api_token
            )
            
            # Add padding token if not present
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Load model
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                use_auth_token=config.huggingface_api_token
            )
            
            # Move to device
            self.model.to(self.device)
            self.model.eval()
            
            # Initialize QA pipeline
            self.qa_pipeline = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                device=0 if self.device == "cuda" else -1
            )
            
            logger.info(f"Model loaded successfully on {self.device}")
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def _initialize_knowledge_base(self) -> Dict[str, Dict]:
        """Initialize knowledge base for GTA Cloud Kitchen"""
        return {
            "menu": {
                "pizza": ["Margherita", "Pepperoni", "BBQ Chicken", "Veggie Supreme"],
                "pasta": ["Spaghetti Carbonara", "Fettuccine Alfredo", "Penne Arrabbiata"],
                "salads": ["Caesar Salad", "Greek Salad", "Caprese Salad"],
                "drinks": ["Soft Drinks", "Fresh Juices", "Coffee", "Tea"],
                "desserts": ["Tiramisu", "Chocolate Cake", "Ice Cream"]
            },
            "hours": {
                "monday": "11:00 AM - 10:00 PM",
                "tuesday": "11:00 AM - 10:00 PM", 
                "wednesday": "11:00 AM - 10:00 PM",
                "thursday": "11:00 AM - 10:00 PM",
                "friday": "11:00 AM - 11:00 PM",
                "saturday": "11:00 AM - 11:00 PM",
                "sunday": "12:00 PM - 9:00 PM"
            },
            "delivery": {
                "areas": ["Downtown", "Midtown", "Uptown", "Suburbs"],
                "time": "30-45 minutes",
                "fee": "$5.99",
                "minimum": "$25.00"
            },
            "contact": {
                "phone": "+1-555-123-4567",
                "email": "orders@gtacloudkitchen.com",
                "address": "123 Cloud Street, Tech City, TC 12345"
            }
        }
    
    def classify_intent(self, message: str) -> Tuple[str, float]:
        """Classify user intent from message"""
        message_lower = message.lower()
        
        # Simple keyword-based intent classification
        intent_keywords = {
            "order": ["order", "buy", "purchase", "get", "want", "need"],
            "menu": ["menu", "food", "dish", "pizza", "pasta", "salad", "drink"],
            "delivery": ["delivery", "deliver", "time", "when", "how long"],
            "hours": ["hours", "open", "close", "time", "when"],
            "contact": ["contact", "phone", "email", "address", "location"],
            "complaint": ["complaint", "problem", "issue", "wrong", "bad"],
            "greeting": ["hello", "hi", "hey", "good morning", "good afternoon"],
            "goodbye": ["bye", "goodbye", "see you", "thanks", "thank you"]
        }
        
        max_score = 0
        detected_intent = "unknown"
        
        for intent, keywords in intent_keywords.items():
            score = sum(1 for keyword in keywords if keyword in message_lower)
            if score > max_score:
                max_score = score
                detected_intent = intent
        
        confidence = min(max_score / len(message.split()), 1.0)
        return detected_intent, confidence
    
    def extract_entities(self, message: str) -> Dict[str, str]:
        """Extract entities from user message"""
        entities = {}
        message_lower = message.lower()
        
        # Extract food items
        for category, items in self.knowledge_base["menu"].items():
            for item in items:
                if item.lower() in message_lower:
                    entities["food_item"] = item
                    entities["category"] = category
                    break
        
        # Extract time-related entities
        time_keywords = ["now", "today", "tomorrow", "tonight", "lunch", "dinner"]
        for keyword in time_keywords:
            if keyword in message_lower:
                entities["time"] = keyword
                break
        
        # Extract quantity
        import re
        quantity_match = re.search(r'(\d+)\s*(pizza|pasta|salad|drink)', message_lower)
        if quantity_match:
            entities["quantity"] = quantity_match.group(1)
            entities["item_type"] = quantity_match.group(2)
        
        return entities
    
    def generate_response(self, message: str, context: Optional[List[str]] = None) -> ChatResponse:
        """Generate chatbot response"""
        try:
            # Classify intent
            intent, intent_confidence = self.classify_intent(message)
            
            # Extract entities
            entities = self.extract_entities(message)
            
            # Generate response based on intent
            if intent == "greeting":
                response_text = "Hello! Welcome to GTA Cloud Kitchen! 🍕 How can I help you today? You can ask about our menu, place an order, or check delivery times."
                suggested_actions = ["View Menu", "Place Order", "Check Delivery"]
                
            elif intent == "menu":
                menu_items = []
                for category, items in self.knowledge_base["menu"].items():
                    menu_items.extend([f"{item} ({category})" for item in items])
                
                response_text = f"Here's our delicious menu! 🍽️\n\n" + "\n".join(menu_items[:10]) + "\n\nWould you like to place an order?"
                suggested_actions = ["Place Order", "View Full Menu", "Check Prices"]
                
            elif intent == "order":
                if "food_item" in entities:
                    response_text = f"Great choice! I'll help you order {entities['food_item']}. How many would you like?"
                    suggested_actions = ["Confirm Order", "Add More Items", "Check Price"]
                else:
                    response_text = "I'd be happy to help you place an order! What would you like to order from our menu?"
                    suggested_actions = ["View Menu", "Popular Items", "Specials"]
                    
            elif intent == "delivery":
                response_text = f"Delivery takes {self.knowledge_base['delivery']['time']} and costs {self.knowledge_base['delivery']['fee']}. Minimum order is {self.knowledge_base['delivery']['minimum']}."
                suggested_actions = ["Place Order", "Check Areas", "Track Order"]
                
            elif intent == "hours":
                response_text = "Our hours are:\n" + "\n".join([
                    f"{day.title()}: {hours}" 
                    for day, hours in self.knowledge_base["hours"].items()
                ])
                suggested_actions = ["Place Order", "Contact Us", "View Menu"]
                
            elif intent == "contact":
                contact_info = self.knowledge_base["contact"]
                response_text = f"You can reach us at:\n📞 {contact_info['phone']}\n📧 {contact_info['email']}\n📍 {contact_info['address']}"
                suggested_actions = ["Place Order", "View Menu", "Check Hours"]
                
            elif intent == "complaint":
                response_text = "I'm sorry to hear that! Please contact our customer service at +1-555-123-4567 or email us at support@gtacloudkitchen.com. We'll make it right!"
                suggested_actions = ["Contact Support", "Place New Order", "View Menu"]
                
            elif intent == "goodbye":
                response_text = "Thank you for choosing GTA Cloud Kitchen! 🍕 Have a great day and enjoy your meal!"
                suggested_actions = ["Place Order", "View Menu", "Contact Us"]
                
            else:
                # Use transformer model for unknown intents
                prompt = f"User: {message}\nAssistant:"
                response = self.qa_pipeline(
                    prompt,
                    max_length=100,
                    num_return_sequences=1,
                    temperature=0.7,
                    do_sample=True
                )
                
                response_text = response[0]['generated_text'].split("Assistant:")[-1].strip()
                if not response_text:
                    response_text = "I'm not sure I understand. Could you please rephrase that or ask about our menu, delivery, or hours?"
                suggested_actions = ["View Menu", "Contact Us", "Check Hours"]
            
            return ChatResponse(
                message=response_text,
                confidence=intent_confidence,
                intent=intent,
                entities=entities,
                suggested_actions=suggested_actions
            )
            
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return ChatResponse(
                message="I'm having trouble processing your request right now. Please try again or contact our support team.",
                confidence=0.0,
                intent="error",
                entities={},
                suggested_actions=["Contact Support", "Try Again"]
            )
    
    def save_model(self, path: Optional[str] = None):
        """Save the model to disk"""
        save_path = path or os.path.join(self.model_path, f"{self.model_name}_chatbot")
        os.makedirs(save_path, exist_ok=True)
        
        # Save model and tokenizer
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
        
        # Save knowledge base
        with open(os.path.join(save_path, "knowledge_base.json"), "w") as f:
            json.dump(self.knowledge_base, f, indent=2)
        
        logger.info(f"Model saved to {save_path}")
    
    def load_model(self, path: str):
        """Load model from disk"""
        try:
            self.model = AutoModelForCausalLM.from_pretrained(path)
            self.tokenizer = AutoTokenizer.from_pretrained(path)
            
            # Load knowledge base
            kb_path = os.path.join(path, "knowledge_base.json")
            if os.path.exists(kb_path):
                with open(kb_path, "r") as f:
                    self.knowledge_base = json.load(f)
            
            logger.info(f"Model loaded from {path}")
            
        except Exception as e:
            logger.error(f"Error loading model from {path}: {e}")
            raise
