"""
Basic tests for WhatsApp Chatbot MVP
"""

import pytest
import json
import os
import sys
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import ChatbotModel, ChatResponse
from src.whatsapp import WhatsAppClient, WhatsAppChatbot, WhatsAppMessage
from config import config

class TestChatbotModel:
    """Test cases for ChatbotModel"""
    
    @pytest.fixture
    def chatbot_model(self):
        """Create a chatbot model instance for testing"""
        with patch('src.models.AutoTokenizer.from_pretrained'), \
             patch('src.models.AutoModelForCausalLM.from_pretrained'), \
             patch('src.models.pipeline'):
            return ChatbotModel()
    
    def test_model_initialization(self, chatbot_model):
        """Test model initialization"""
        assert chatbot_model.model_name == "gpt2"
        assert chatbot_model.model_path == "models/"
        assert chatbot_model.knowledge_base is not None
        assert "menu" in chatbot_model.knowledge_base
        assert "hours" in chatbot_model.knowledge_base
    
    def test_intent_classification(self, chatbot_model):
        """Test intent classification"""
        # Test menu intent
        intent, confidence = chatbot_model.classify_intent("What's on your menu?")
        assert intent == "menu"
        assert confidence > 0
        
        # Test order intent
        intent, confidence = chatbot_model.classify_intent("I want to order a pizza")
        assert intent == "order"
        assert confidence > 0
        
        # Test delivery intent
        intent, confidence = chatbot_model.classify_intent("How long does delivery take?")
        assert intent == "delivery"
        assert confidence > 0
    
    def test_entity_extraction(self, chatbot_model):
        """Test entity extraction"""
        # Test food item extraction
        entities = chatbot_model.extract_entities("I want to order a Margherita pizza")
        assert "food_item" in entities
        assert entities["food_item"] == "Margherita"
        assert entities["category"] == "pizza"
        
        # Test quantity extraction
        entities = chatbot_model.extract_entities("I need 2 pizzas")
        assert "quantity" in entities
        assert entities["quantity"] == "2"
        assert entities["item_type"] == "pizza"
    
    def test_response_generation(self, chatbot_model):
        """Test response generation"""
        # Test greeting response
        response = chatbot_model.generate_response("Hello")
        assert isinstance(response, ChatResponse)
        assert "Welcome to GTA Cloud Kitchen" in response.message
        assert response.intent == "greeting"
        assert response.confidence > 0
        assert len(response.suggested_actions) > 0
        
        # Test menu response
        response = chatbot_model.generate_response("What's on your menu?")
        assert "delicious menu" in response.message
        assert response.intent == "menu"
        
        # Test order response
        response = chatbot_model.generate_response("I want to order a pizza")
        assert "Great choice" in response.message
        assert response.intent == "order"

class TestWhatsAppClient:
    """Test cases for WhatsAppClient"""
    
    @pytest.fixture
    def whatsapp_client(self):
        """Create a WhatsApp client instance for testing"""
        with patch.dict(os.environ, {
            'WHATSAPP_API_TOKEN': 'test_token',
            'WHATSAPP_PHONE_NUMBER_ID': 'test_phone_id',
            'WHATSAPP_VERIFY_TOKEN': 'test_verify_token'
        }):
            return WhatsAppClient()
    
    def test_client_initialization(self, whatsapp_client):
        """Test client initialization"""
        assert whatsapp_client.api_token == 'test_token'
        assert whatsapp_client.phone_number_id == 'test_phone_id'
        assert whatsapp_client.verify_token == 'test_verify_token'
        assert whatsapp_client.base_url == "https://graph.facebook.com/v18.0"
    
    @patch('src.whatsapp.requests.post')
    def test_send_text_message(self, mock_post, whatsapp_client):
        """Test sending text message"""
        # Mock successful response
        mock_response = Mock()
        mock_response.json.return_value = {"messages": [{"id": "test_message_id"}]}
        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response
        
        response = whatsapp_client.send_text_message("+1234567890", "Hello")
        
        assert response.message_id == "test_message_id"
        assert response.status == "sent"
        assert response.timestamp is not None
        
        # Verify request was made correctly
        mock_post.assert_called_once()
        call_args = mock_post.call_args
        assert call_args[1]['json']['to'] == "+1234567890"
        assert call_args[1]['json']['text']['body'] == "Hello"
    
    @patch('src.whatsapp.requests.post')
    def test_send_interactive_message(self, mock_post, whatsapp_client):
        """Test sending interactive message"""
        # Mock successful response
        mock_response = Mock()
        mock_response.json.return_value = {"messages": [{"id": "test_message_id"}]}
        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response
        
        buttons = ["Option 1", "Option 2", "Option 3"]
        response = whatsapp_client.send_interactive_message("+1234567890", "Choose an option", buttons)
        
        assert response.message_id == "test_message_id"
        assert response.status == "sent"
        
        # Verify request was made correctly
        mock_post.assert_called_once()
        call_args = mock_post.call_args
        assert call_args[1]['json']['interactive']['type'] == "button"
        assert len(call_args[1]['json']['interactive']['action']['buttons']) == 3

class TestWhatsAppChatbot:
    """Test cases for WhatsAppChatbot"""
    
    @pytest.fixture
    def whatsapp_chatbot(self):
        """Create a WhatsApp chatbot instance for testing"""
        with patch('src.whatsapp.WhatsAppClient'), \
             patch('src.whatsapp.ChatbotModel'):
            return WhatsAppChatbot()
    
    def test_chatbot_initialization(self, whatsapp_chatbot):
        """Test chatbot initialization"""
        assert whatsapp_chatbot.whatsapp_client is not None
        assert whatsapp_chatbot.chatbot_model is not None
        assert isinstance(whatsapp_chatbot.session_store, dict)
    
    def test_webhook_processing(self, whatsapp_chatbot):
        """Test webhook processing"""
        # Valid webhook data
        webhook_data = {
            "object": "whatsapp_business_account",
            "entry": [{
                "changes": [{
                    "value": {
                        "messages": [{
                            "from": "+1234567890",
                            "to": "+0987654321",
                            "type": "text",
                            "text": {"body": "Hello"},
                            "timestamp": "1234567890",
                            "id": "test_message_id"
                        }]
                    }
                }]
            }]
        }
        
        with patch.object(whatsapp_chatbot, '_process_message'):
            result = whatsapp_chatbot.process_webhook(webhook_data)
            assert result["status"] == "success"
    
    def test_invalid_webhook(self, whatsapp_chatbot):
        """Test invalid webhook processing"""
        # Invalid webhook data
        webhook_data = {
            "object": "invalid_object",
            "entry": []
        }
        
        result = whatsapp_chatbot.process_webhook(webhook_data)
        assert result["status"] == "error"
        assert "Invalid webhook object" in result["message"]
    
    def test_user_session_management(self, whatsapp_chatbot):
        """Test user session management"""
        phone_number = "+1234567890"
        
        # Get new session
        session = whatsapp_chatbot._get_user_session(phone_number)
        assert session["phone_number"] == phone_number
        assert "context" in session
        assert "created_at" in session
        assert "last_interaction" in session
        
        # Update session
        session["context"] = ["Hello", "Hi there"]
        whatsapp_chatbot._update_user_session(phone_number, session)
        
        # Get updated session
        updated_session = whatsapp_chatbot._get_user_session(phone_number)
        assert updated_session["context"] == ["Hello", "Hi there"]
    
    def test_welcome_message(self, whatsapp_chatbot):
        """Test welcome message sending"""
        with patch.object(whatsapp_chatbot.whatsapp_client, 'send_interactive_message') as mock_send:
            whatsapp_chatbot.send_welcome_message("+1234567890")
            
            mock_send.assert_called_once()
            call_args = mock_send.call_args
            assert call_args[0][0] == "+1234567890"  # phone number
            assert "Welcome to GTA Cloud Kitchen" in call_args[0][1]  # message
            assert "View Menu" in call_args[0][2]  # buttons

class TestConfiguration:
    """Test cases for configuration"""
    
    def test_config_loading(self):
        """Test configuration loading"""
        assert hasattr(config, 'db_host')
        assert hasattr(config, 'db_port')
        assert hasattr(config, 'whatsapp_api_token')
        assert hasattr(config, 'model_name')
        assert hasattr(config, 'log_level')
    
    def test_config_defaults(self):
        """Test configuration defaults"""
        assert config.model_name == "gpt2"
        assert config.log_level == "INFO"
        assert config.api_port == 8080
        assert config.environment == "development"

class TestAPIEndpoints:
    """Test cases for API endpoints"""
    
    @pytest.fixture
    def client(self):
        """Create a test client"""
        from fastapi.testclient import TestClient
        from serving.api import app
        return TestClient(app)
    
    def test_health_endpoint(self, client):
        """Test health check endpoint"""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "timestamp" in data
        assert data["version"] == "1.0.0"
    
    def test_root_endpoint(self, client):
        """Test root endpoint"""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
    
    def test_chat_endpoint(self, client):
        """Test chat endpoint"""
        chat_data = {
            "message": "Hello",
            "phone_number": "+1234567890",
            "context": []
        }
        
        with patch('serving.api.whatsapp_chatbot'):
            response = client.post("/chat", json=chat_data)
            assert response.status_code == 200
            data = response.json()
            assert "message" in data
            assert "confidence" in data
            assert "intent" in data
    
    def test_config_endpoint(self, client):
        """Test config endpoint"""
        response = client.get("/config")
        assert response.status_code == 200
        data = response.json()
        assert "model_name" in data
        assert "environment" in data
        assert "log_level" in data
        assert "api_port" in data

class TestDataProcessing:
    """Test cases for data processing"""
    
    def test_training_data_generation(self):
        """Test training data generation"""
        # This would test the training data generation in the training pipeline
        # For now, we'll just verify the structure
        training_data = [
            {
                "text": "User: What's on your menu?\nAssistant: Here's our delicious menu!",
                "user_message": "What's on your menu?",
                "bot_response": "Here's our delicious menu!"
            }
        ]
        
        assert len(training_data) > 0
        assert "text" in training_data[0]
        assert "user_message" in training_data[0]
        assert "bot_response" in training_data[0]

if __name__ == "__main__":
    pytest.main([__file__])
