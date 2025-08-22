"""
Airflow DAG for data ingestion pipeline
"""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator
from airflow.providers.postgres.operators.postgres import PostgresOperator
from airflow.providers.amazon.aws.hooks.s3 import S3Hook
from airflow.providers.google.cloud.hooks.gcs import GCSHook

import os
import json
import logging
import pandas as pd
from typing import Dict, List

# Configure logging
logger = logging.getLogger(__name__)

# Default arguments
default_args = {
    'owner': 'gta-cloud-kitchen',
    'depends_on_past': False,
    'start_date': datetime(2024, 1, 1),
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

def extract_whatsapp_data(**context):
    """Extract WhatsApp conversation data"""
    logger.info("Extracting WhatsApp conversation data...")
    
    # In production, this would connect to WhatsApp Business API
    # For now, we'll simulate data extraction
    
    # Simulate conversation data
    conversations = [
        {
            "timestamp": "2024-01-15T10:30:00Z",
            "user_phone": "+1234567890",
            "user_message": "What's on your menu?",
            "bot_response": "Here's our delicious menu! 🍽️",
            "intent": "menu",
            "confidence": 0.95
        },
        {
            "timestamp": "2024-01-15T10:35:00Z", 
            "user_phone": "+1234567890",
            "user_message": "I want to order a pizza",
            "bot_response": "Great choice! What type would you like?",
            "intent": "order",
            "confidence": 0.88
        },
        {
            "timestamp": "2024-01-15T11:00:00Z",
            "user_phone": "+1987654321", 
            "user_message": "How long does delivery take?",
            "bot_response": "Delivery takes 30-45 minutes",
            "intent": "delivery",
            "confidence": 0.92
        }
    ]
    
    # Save to temporary file
    temp_file = "/tmp/whatsapp_conversations.json"
    with open(temp_file, "w") as f:
        json.dump(conversations, f, indent=2)
    
    context['task_instance'].xcom_push(key='conversations_file', value=temp_file)
    logger.info(f"Extracted {len(conversations)} conversations")

def transform_conversation_data(**context):
    """Transform conversation data for analysis"""
    logger.info("Transforming conversation data...")
    
    # Get file path from previous task
    conversations_file = context['task_instance'].xcom_pull(
        task_ids='extract_whatsapp_data', 
        key='conversations_file'
    )
    
    # Load data
    with open(conversations_file, "r") as f:
        conversations = json.load(f)
    
    # Transform to DataFrame
    df = pd.DataFrame(conversations)
    
    # Add derived features
    df['date'] = pd.to_datetime(df['timestamp']).dt.date
    df['hour'] = pd.to_datetime(df['timestamp']).dt.hour
    df['message_length'] = df['user_message'].str.len()
    df['response_length'] = df['bot_response'].str.len()
    
    # Save transformed data
    transformed_file = "/tmp/transformed_conversations.csv"
    df.to_csv(transformed_file, index=False)
    
    context['task_instance'].xcom_push(key='transformed_file', value=transformed_file)
    logger.info(f"Transformed {len(df)} conversations")

def load_to_database(**context):
    """Load transformed data to database"""
    logger.info("Loading data to database...")
    
    # Get file path from previous task
    transformed_file = context['task_instance'].xcom_pull(
        task_ids='transform_conversation_data',
        key='transformed_file'
    )
    
    # Load data
    df = pd.read_csv(transformed_file)
    
    # In production, this would use proper database connection
    # For now, we'll just log the data
    logger.info(f"Loaded {len(df)} records to database")
    logger.info(f"Data columns: {list(df.columns)}")
    
    # Save to processed data directory
    processed_file = "data/processed/conversations.csv"
    os.makedirs(os.path.dirname(processed_file), exist_ok=True)
    df.to_csv(processed_file, index=False)
    
    logger.info(f"Data saved to {processed_file}")

def upload_to_s3(**context):
    """Upload processed data to S3"""
    logger.info("Uploading data to S3...")
    
    # Get file path from previous task
    transformed_file = context['task_instance'].xcom_pull(
        task_ids='transform_conversation_data',
        key='transformed_file'
    )
    
    # Upload to S3
    s3_hook = S3Hook(aws_conn_id='aws_default')
    bucket_name = 'whatsapp-chatbot-data'
    key = f"conversations/{datetime.now().strftime('%Y/%m/%d')}/conversations.csv"
    
    s3_hook.load_file(
        filename=transformed_file,
        key=key,
        bucket_name=bucket_name,
        replace=True
    )
    
    logger.info(f"Data uploaded to s3://{bucket_name}/{key}")

def upload_to_gcs(**context):
    """Upload processed data to Google Cloud Storage"""
    logger.info("Uploading data to GCS...")
    
    # Get file path from previous task
    transformed_file = context['task_instance'].xcom_pull(
        task_ids='transform_conversation_data',
        key='transformed_file'
    )
    
    # Upload to GCS
    gcs_hook = GCSHook(gcp_conn_id='google_cloud_default')
    bucket_name = 'whatsapp-chatbot-gcs-bucket'
    key = f"conversations/{datetime.now().strftime('%Y/%m/%d')}/conversations.csv"
    
    gcs_hook.upload(
        bucket_name=bucket_name,
        object_name=key,
        filename=transformed_file,
        mime_type='text/csv'
    )
    
    logger.info(f"Data uploaded to gs://{bucket_name}/{key}")

def generate_analytics(**context):
    """Generate analytics from conversation data"""
    logger.info("Generating analytics...")
    
    # Get file path from previous task
    transformed_file = context['task_instance'].xcom_pull(
        task_ids='transform_conversation_data',
        key='transformed_file'
    )
    
    # Load data
    df = pd.read_csv(transformed_file)
    
    # Generate analytics
    analytics = {
        "total_conversations": len(df),
        "unique_users": df['user_phone'].nunique(),
        "intent_distribution": df['intent'].value_counts().to_dict(),
        "avg_confidence": df['confidence'].mean(),
        "avg_message_length": df['message_length'].mean(),
        "hourly_distribution": df['hour'].value_counts().sort_index().to_dict(),
        "date_range": {
            "start": df['date'].min(),
            "end": df['date'].max()
        }
    }
    
    # Save analytics
    analytics_file = "data/processed/analytics.json"
    os.makedirs(os.path.dirname(analytics_file), exist_ok=True)
    
    with open(analytics_file, "w") as f:
        json.dump(analytics, f, indent=2)
    
    logger.info(f"Analytics saved to {analytics_file}")
    logger.info(f"Analytics: {analytics}")

# Create DAG
dag = DAG(
    'whatsapp_data_ingestion',
    default_args=default_args,
    description='Data ingestion pipeline for WhatsApp chatbot',
    schedule_interval=timedelta(hours=1),
    catchup=False,
    tags=['whatsapp', 'chatbot', 'data-ingestion']
)

# Define tasks
extract_task = PythonOperator(
    task_id='extract_whatsapp_data',
    python_callable=extract_whatsapp_data,
    dag=dag
)

transform_task = PythonOperator(
    task_id='transform_conversation_data',
    python_callable=transform_conversation_data,
    dag=dag
)

load_task = PythonOperator(
    task_id='load_to_database',
    python_callable=load_to_database,
    dag=dag
)

upload_s3_task = PythonOperator(
    task_id='upload_to_s3',
    python_callable=upload_to_s3,
    dag=dag
)

upload_gcs_task = PythonOperator(
    task_id='upload_to_gcs',
    python_callable=upload_to_gcs,
    dag=dag
)

analytics_task = PythonOperator(
    task_id='generate_analytics',
    python_callable=generate_analytics,
    dag=dag
)

# Define task dependencies
extract_task >> transform_task
transform_task >> [load_task, upload_s3_task, upload_gcs_task]
[load_task, upload_s3_task, upload_gcs_task] >> analytics_task
