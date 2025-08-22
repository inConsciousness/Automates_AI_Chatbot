"""
FastAPI webhook server for WhatsApp chatbot
"""

import logging
import os
from typing import Dict, Any
from datetime import datetime

from fastapi import FastAPI, Request, HTTPException, Depends
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import config
from src.whatsapp import WhatsAppChatbot

# Configure logging
logging.basicConfig(
    level=getattr(logging, config.log_level),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="WhatsApp Chatbot MVP for GTA Cloud Kitchen",
    description="AI-powered customer interaction system via WhatsApp",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize WhatsApp chatbot
whatsapp_chatbot = WhatsAppChatbot()

# Pydantic models
class WebhookRequest(BaseModel):
    object: str
    entry: list

class ChatRequest(BaseModel):
    message: str
    phone_number: str
    context: list = []

class HealthResponse(BaseModel):
    status: str
    timestamp: str
    version: str

@app.get("/", response_model=HealthResponse)
async def root():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        timestamp=datetime.now().isoformat(),
        version="1.0.0"
    )

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        timestamp=datetime.now().isoformat(),
        version="1.0.0"
    )

@app.post("/webhook")
async def webhook_handler(request: Request):
    """Handle WhatsApp webhook"""
    try:
        # Get request body
        body = await request.json()
        logger.info(f"Received webhook: {body}")
        
        # Process webhook
        result = whatsapp_chatbot.process_webhook(body)
        
        if result["status"] == "success":
            return JSONResponse(content={"status": "ok"}, status_code=200)
        else:
            return JSONResponse(content=result, status_code=400)
            
    except Exception as e:
        logger.error(f"Error processing webhook: {e}")
        return JSONResponse(
            content={"status": "error", "message": str(e)},
            status_code=500
        )

@app.get("/webhook")
async def webhook_verification(
    hub_mode: str = None,
    hub_verify_token: str = None,
    hub_challenge: str = None
):
    """Verify webhook for WhatsApp API setup"""
    try:
        if hub_mode and hub_verify_token and hub_challenge:
            challenge = whatsapp_chatbot.verify_webhook(
                hub_mode, hub_verify_token, hub_challenge
            )
            if challenge:
                return PlainTextResponse(content=challenge)
            else:
                raise HTTPException(status_code=403, detail="Verification failed")
        else:
            raise HTTPException(status_code=400, detail="Missing verification parameters")
            
    except Exception as e:
        logger.error(f"Error in webhook verification: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    """Direct chat endpoint for testing"""
    try:
        # Generate response
        response = whatsapp_chatbot.chatbot_model.generate_response(
            request.message, request.context
        )
        
        return JSONResponse(content={
            "message": response.message,
            "confidence": response.confidence,
            "intent": response.intent,
            "entities": response.entities,
            "suggested_actions": response.suggested_actions,
            "timestamp": datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Error in chat endpoint: {e}")
        return JSONResponse(
            content={"error": str(e)},
            status_code=500
        )

@app.post("/send-message")
async def send_message(phone_number: str, message: str):
    """Send message to WhatsApp user"""
    try:
        response = whatsapp_chatbot.whatsapp_client.send_text_message(
            phone_number, message
        )
        
        return JSONResponse(content={
            "message_id": response.message_id,
            "status": response.status,
            "timestamp": response.timestamp
        })
        
    except Exception as e:
        logger.error(f"Error sending message: {e}")
        return JSONResponse(
            content={"error": str(e)},
            status_code=500
        )

@app.post("/send-welcome")
async def send_welcome_message(phone_number: str):
    """Send welcome message to new user"""
    try:
        whatsapp_chatbot.send_welcome_message(phone_number)
        
        return JSONResponse(content={
            "status": "success",
            "message": "Welcome message sent",
            "timestamp": datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Error sending welcome message: {e}")
        return JSONResponse(
            content={"error": str(e)},
            status_code=500
        )

@app.get("/metrics")
async def get_metrics():
    """Get basic metrics"""
    try:
        # In production, get from monitoring system
        metrics = {
            "total_sessions": len(whatsapp_chatbot.session_store),
            "active_sessions": len([
                s for s in whatsapp_chatbot.session_store.values()
                if (datetime.now() - datetime.fromisoformat(s["last_interaction"])).seconds < 3600
            ]),
            "timestamp": datetime.now().isoformat()
        }
        
        return JSONResponse(content=metrics)
        
    except Exception as e:
        logger.error(f"Error getting metrics: {e}")
        return JSONResponse(
            content={"error": str(e)},
            status_code=500
        )

@app.get("/config")
async def get_config():
    """Get current configuration (without sensitive data)"""
    return JSONResponse(content={
        "model_name": config.model_name,
        "environment": config.environment,
        "log_level": config.log_level,
        "api_port": config.api_port,
        "debug": config.debug,
        "timestamp": datetime.now().isoformat()
    })

# Error handlers
@app.exception_handler(404)
async def not_found_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        content={"error": "Endpoint not found"},
        status_code=404
    )

@app.exception_handler(500)
async def internal_error_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        content={"error": "Internal server error"},
        status_code=500
    )

if __name__ == "__main__":
    import uvicorn
    
    logger.info(f"Starting WhatsApp Chatbot API server on port {config.api_port}")
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=config.api_port,
        reload=config.debug,
        log_level=config.log_level.lower()
    )
