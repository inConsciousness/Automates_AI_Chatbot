"""
Training pipeline for WhatsApp Chatbot MVP
"""

import os
import json
import logging
import argparse
from typing import Dict, List, Tuple
from datetime import datetime

import torch
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import mlflow
import mlflow.pytorch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from datasets import Dataset

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import config
from src.models import ChatbotModel

# Configure logging
logging.basicConfig(
    level=getattr(logging, config.log_level),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class ChatbotTrainer:
    """Training pipeline for the chatbot model"""
    
    def __init__(self, model_name: str = None, experiment_name: str = None):
        self.model_name = model_name or config.model_name
        self.experiment_name = experiment_name or config.mlflow_experiment_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Setup MLflow
        mlflow.set_tracking_uri(config.mlflow_tracking_uri)
        mlflow.set_experiment(self.experiment_name)
        
        # Initialize components
        self.tokenizer = None
        self.model = None
        self.trainer = None
        
    def prepare_training_data(self) -> Tuple[Dataset, Dataset]:
        """Prepare training and validation datasets"""
        logger.info("Preparing training data...")
        
        # Load or generate training data
        training_data = self._load_training_data()
        
        # Split into train and validation
        train_data, val_data = train_test_split(
            training_data, test_size=0.2, random_state=42
        )
        
        # Convert to HuggingFace datasets
        train_dataset = Dataset.from_list(train_data)
        val_dataset = Dataset.from_list(val_data)
        
        logger.info(f"Training samples: {len(train_dataset)}")
        logger.info(f"Validation samples: {len(val_dataset)}")
        
        return train_dataset, val_dataset
    
    def _load_training_data(self) -> List[Dict]:
        """Load or generate training data for GTA Cloud Kitchen"""
        # Check if training data exists
        data_path = os.path.join("data", "processed", "training_data.json")
        
        if os.path.exists(data_path):
            with open(data_path, "r") as f:
                return json.load(f)
        
        # Generate synthetic training data
        logger.info("Generating synthetic training data...")
        
        training_data = []
        
        # Menu-related conversations
        menu_conversations = [
            ("What's on your menu?", "Here's our delicious menu! 🍽️\n\nPizza: Margherita, Pepperoni, BBQ Chicken, Veggie Supreme\nPasta: Spaghetti Carbonara, Fettuccine Alfredo, Penne Arrabbiata\nSalads: Caesar Salad, Greek Salad, Caprese Salad\nDrinks: Soft Drinks, Fresh Juices, Coffee, Tea\nDesserts: Tiramisu, Chocolate Cake, Ice Cream\n\nWould you like to place an order?"),
            ("Show me the menu", "Here's our delicious menu! 🍽️\n\nPizza: Margherita, Pepperoni, BBQ Chicken, Veggie Supreme\nPasta: Spaghetti Carbonara, Fettuccine Alfredo, Penne Arrabbiata\nSalads: Caesar Salad, Greek Salad, Caprese Salad\nDrinks: Soft Drinks, Fresh Juices, Coffee, Tea\nDesserts: Tiramisu, Chocolate Cake, Ice Cream\n\nWould you like to place an order?"),
            ("What food do you have?", "Here's our delicious menu! 🍽️\n\nPizza: Margherita, Pepperoni, BBQ Chicken, Veggie Supreme\nPasta: Spaghetti Carbonara, Fettuccine Alfredo, Penne Arrabbiata\nSalads: Caesar Salad, Greek Salad, Caprese Salad\nDrinks: Soft Drinks, Fresh Juices, Coffee, Tea\nDesserts: Tiramisu, Chocolate Cake, Ice Cream\n\nWould you like to place an order?"),
        ]
        
        # Order-related conversations
        order_conversations = [
            ("I want to order a pizza", "Great choice! I'll help you order a pizza. What type would you like? We have Margherita, Pepperoni, BBQ Chicken, and Veggie Supreme."),
            ("Can I order food?", "I'd be happy to help you place an order! What would you like to order from our menu?"),
            ("I need to buy some food", "I'd be happy to help you place an order! What would you like to order from our menu?"),
            ("Order me a Margherita pizza", "Great choice! I'll help you order Margherita pizza. How many would you like?"),
        ]
        
        # Delivery-related conversations
        delivery_conversations = [
            ("How long does delivery take?", "Delivery takes 30-45 minutes and costs $5.99. Minimum order is $25.00."),
            ("What's the delivery time?", "Delivery takes 30-45 minutes and costs $5.99. Minimum order is $25.00."),
            ("When will my food arrive?", "Delivery takes 30-45 minutes and costs $5.99. Minimum order is $25.00."),
        ]
        
        # Hours-related conversations
        hours_conversations = [
            ("What are your hours?", "Our hours are:\nMonday: 11:00 AM - 10:00 PM\nTuesday: 11:00 AM - 10:00 PM\nWednesday: 11:00 AM - 10:00 PM\nThursday: 11:00 AM - 10:00 PM\nFriday: 11:00 AM - 11:00 PM\nSaturday: 11:00 AM - 11:00 PM\nSunday: 12:00 PM - 9:00 PM"),
            ("When are you open?", "Our hours are:\nMonday: 11:00 AM - 10:00 PM\nTuesday: 11:00 AM - 10:00 PM\nWednesday: 11:00 AM - 10:00 PM\nThursday: 11:00 AM - 10:00 PM\nFriday: 11:00 AM - 11:00 PM\nSaturday: 11:00 AM - 11:00 PM\nSunday: 12:00 PM - 9:00 PM"),
        ]
        
        # Contact-related conversations
        contact_conversations = [
            ("How can I contact you?", "You can reach us at:\n📞 +1-555-123-4567\n📧 orders@gtacloudkitchen.com\n📍 123 Cloud Street, Tech City, TC 12345"),
            ("What's your phone number?", "You can reach us at:\n📞 +1-555-123-4567\n📧 orders@gtacloudkitchen.com\n📍 123 Cloud Street, Tech City, TC 12345"),
        ]
        
        # Greeting conversations
        greeting_conversations = [
            ("Hello", "Hello! Welcome to GTA Cloud Kitchen! 🍕 How can I help you today? You can ask about our menu, place an order, or check delivery times."),
            ("Hi", "Hello! Welcome to GTA Cloud Kitchen! 🍕 How can I help you today? You can ask about our menu, place an order, or check delivery times."),
            ("Hey", "Hello! Welcome to GTA Cloud Kitchen! 🍕 How can I help you today? You can ask about our menu, place an order, or check delivery times."),
        ]
        
        # Goodbye conversations
        goodbye_conversations = [
            ("Thank you", "Thank you for choosing GTA Cloud Kitchen! 🍕 Have a great day and enjoy your meal!"),
            ("Bye", "Thank you for choosing GTA Cloud Kitchen! 🍕 Have a great day and enjoy your meal!"),
            ("Goodbye", "Thank you for choosing GTA Cloud Kitchen! 🍕 Have a great day and enjoy your meal!"),
        ]
        
        # Combine all conversations
        all_conversations = (
            menu_conversations + order_conversations + delivery_conversations +
            hours_conversations + contact_conversations + greeting_conversations +
            goodbye_conversations
        )
        
        # Convert to training format
        for user_msg, bot_response in all_conversations:
            training_data.append({
                "text": f"User: {user_msg}\nAssistant: {bot_response}",
                "user_message": user_msg,
                "bot_response": bot_response
            })
        
        # Save training data
        os.makedirs(os.path.dirname(data_path), exist_ok=True)
        with open(data_path, "w") as f:
            json.dump(training_data, f, indent=2)
        
        logger.info(f"Generated {len(training_data)} training samples")
        return training_data
    
    def setup_model_and_tokenizer(self):
        """Setup model and tokenizer for training"""
        logger.info(f"Setting up model: {self.model_name}")
        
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
        
        # Resize embeddings if needed
        self.model.resize_token_embeddings(len(self.tokenizer))
        
        logger.info("Model and tokenizer setup complete")
    
    def tokenize_function(self, examples):
        """Tokenize the examples"""
        return self.tokenizer(
            examples["text"],
            truncation=True,
            padding="max_length",
            max_length=512,
            return_tensors="pt"
        )
    
    def train(self, train_dataset: Dataset, val_dataset: Dataset, 
              epochs: int = 3, learning_rate: float = 3e-5, 
              batch_size: int = 4, save_steps: int = 500):
        """Train the model"""
        logger.info("Starting training...")
        
        # Setup MLflow run
        with mlflow.start_run():
            # Log parameters
            mlflow.log_params({
                "model_name": self.model_name,
                "epochs": epochs,
                "learning_rate": learning_rate,
                "batch_size": batch_size,
                "save_steps": save_steps,
                "device": self.device
            })
            
            # Tokenize datasets
            tokenized_train = train_dataset.map(
                self.tokenize_function, 
                batched=True, 
                remove_columns=train_dataset.column_names
            )
            tokenized_val = val_dataset.map(
                self.tokenize_function, 
                batched=True, 
                remove_columns=val_dataset.column_names
            )
            
            # Setup training arguments
            training_args = TrainingArguments(
                output_dir="./results",
                num_train_epochs=epochs,
                per_device_train_batch_size=batch_size,
                per_device_eval_batch_size=batch_size,
                warmup_steps=500,
                weight_decay=0.01,
                logging_dir="./logs",
                logging_steps=100,
                save_steps=save_steps,
                eval_steps=save_steps,
                evaluation_strategy="steps",
                load_best_model_at_end=True,
                metric_for_best_model="eval_loss",
                greater_is_better=False,
                report_to=None,  # Disable wandb
            )
            
            # Setup data collator
            data_collator = DataCollatorForLanguageModeling(
                tokenizer=self.tokenizer,
                mlm=False
            )
            
            # Initialize trainer
            self.trainer = Trainer(
                model=self.model,
                args=training_args,
                train_dataset=tokenized_train,
                eval_dataset=tokenized_val,
                data_collator=data_collator,
            )
            
            # Train the model
            logger.info("Training started...")
            train_result = self.trainer.train()
            
            # Log metrics
            mlflow.log_metrics({
                "train_loss": train_result.training_loss,
                "train_runtime": train_result.metrics.get("train_runtime", 0),
                "train_samples_per_second": train_result.metrics.get("train_samples_per_second", 0),
            })
            
            # Evaluate
            logger.info("Evaluating model...")
            eval_result = self.trainer.evaluate()
            
            mlflow.log_metrics({
                "eval_loss": eval_result["eval_loss"],
                "eval_runtime": eval_result.get("eval_runtime", 0),
            })
            
            # Save model
            model_path = os.path.join(config.model_path, f"{self.model_name}_trained")
            self.trainer.save_model(model_path)
            self.tokenizer.save_pretrained(model_path)
            
            # Log model
            mlflow.pytorch.log_model(self.model, "model")
            
            logger.info(f"Training completed. Model saved to {model_path}")
            
            return train_result, eval_result
    
    def evaluate_model(self, test_dataset: Dataset = None) -> Dict:
        """Evaluate the trained model"""
        logger.info("Evaluating model...")
        
        if test_dataset is None:
            # Use validation dataset for evaluation
            _, test_dataset = self.prepare_training_data()
        
        # Tokenize test dataset
        tokenized_test = test_dataset.map(
            self.tokenize_function, 
            batched=True, 
            remove_columns=test_dataset.column_names
        )
        
        # Evaluate
        eval_result = self.trainer.evaluate(tokenized_test)
        
        logger.info(f"Evaluation results: {eval_result}")
        return eval_result
    
    def save_model(self, path: str = None):
        """Save the trained model"""
        save_path = path or os.path.join(config.model_path, f"{self.model_name}_trained")
        
        if self.trainer:
            self.trainer.save_model(save_path)
            self.tokenizer.save_pretrained(save_path)
            
            # Save training info
            training_info = {
                "model_name": self.model_name,
                "training_date": datetime.now().isoformat(),
                "device": self.device,
                "tokenizer_vocab_size": len(self.tokenizer),
                "model_config": self.model.config.to_dict()
            }
            
            with open(os.path.join(save_path, "training_info.json"), "w") as f:
                json.dump(training_info, f, indent=2)
            
            logger.info(f"Model saved to {save_path}")
        else:
            logger.warning("No trained model to save")

def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description="Train WhatsApp Chatbot Model")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=3e-5, help="Learning rate")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size")
    parser.add_argument("--model-name", type=str, default=None, help="Model name")
    parser.add_argument("--save-steps", type=int, default=500, help="Save steps")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate model after training")
    
    args = parser.parse_args()
    
    # Initialize trainer
    trainer = ChatbotTrainer(model_name=args.model_name)
    
    try:
        # Prepare data
        train_dataset, val_dataset = trainer.prepare_training_data()
        
        # Setup model
        trainer.setup_model_and_tokenizer()
        
        # Train model
        train_result, eval_result = trainer.train(
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            epochs=args.epochs,
            learning_rate=args.lr,
            batch_size=args.batch_size,
            save_steps=args.save_steps
        )
        
        # Evaluate if requested
        if args.evaluate:
            trainer.evaluate_model()
        
        # Save model
        trainer.save_model()
        
        logger.info("Training completed successfully!")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise

if __name__ == "__main__":
    main()
