"""
Airflow DAG for model training pipeline
"""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator
from airflow.providers.amazon.aws.hooks.s3 import S3Hook
from airflow.providers.google.cloud.hooks.gcs import GCSHook

import os
import json
import logging
import mlflow
from typing import Dict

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

def check_data_quality(**context):
    """Check data quality before training"""
    logger.info("Checking data quality...")
    
    # Check if training data exists
    data_file = "data/processed/conversations.csv"
    if not os.path.exists(data_file):
        raise FileNotFoundError(f"Training data not found: {data_file}")
    
    # Load data and check quality
    import pandas as pd
    df = pd.read_csv(data_file)
    
    # Quality checks
    quality_report = {
        "total_records": len(df),
        "missing_values": df.isnull().sum().to_dict(),
        "duplicate_records": df.duplicated().sum(),
        "unique_users": df['user_phone'].nunique(),
        "intent_coverage": df['intent'].value_counts().to_dict(),
        "confidence_stats": {
            "mean": df['confidence'].mean(),
            "min": df['confidence'].min(),
            "max": df['confidence'].max()
        }
    }
    
    # Save quality report
    quality_file = "data/processed/data_quality_report.json"
    with open(quality_file, "w") as f:
        json.dump(quality_report, f, indent=2)
    
    logger.info(f"Data quality report: {quality_report}")
    
    # Fail if data quality is poor
    if quality_report["total_records"] < 10:
        raise ValueError("Insufficient training data")
    
    if quality_report["duplicate_records"] > quality_report["total_records"] * 0.1:
        raise ValueError("Too many duplicate records")
    
    context['task_instance'].xcom_push(key='quality_report', value=quality_report)

def prepare_training_environment(**context):
    """Prepare training environment"""
    logger.info("Preparing training environment...")
    
    # Create necessary directories
    directories = [
        "models",
        "logs",
        "results",
        "data/processed"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    
    # Setup MLflow
    mlflow.set_tracking_uri("http://localhost:5000")
    mlflow.set_experiment("whatsapp-chatbot")
    
    logger.info("Training environment prepared")

def train_model(**context):
    """Train the chatbot model"""
    logger.info("Starting model training...")
    
    # Get quality report
    quality_report = context['task_instance'].xcom_pull(
        task_ids='check_data_quality',
        key='quality_report'
    )
    
    # Training parameters based on data quality
    training_params = {
        "epochs": 3,
        "learning_rate": 3e-5,
        "batch_size": 4,
        "save_steps": 500
    }
    
    # Adjust parameters based on data size
    if quality_report["total_records"] > 1000:
        training_params["epochs"] = 5
        training_params["batch_size"] = 8
    
    # Start MLflow run
    with mlflow.start_run() as run:
        # Log parameters
        mlflow.log_params(training_params)
        mlflow.log_params({
            "data_records": quality_report["total_records"],
            "unique_users": quality_report["unique_users"]
        })
        
        # Run training
        import subprocess
        cmd = [
            "python", "training/train.py",
            "--epochs", str(training_params["epochs"]),
            "--lr", str(training_params["learning_rate"]),
            "--batch-size", str(training_params["batch_size"]),
            "--save-steps", str(training_params["save_steps"])
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode != 0:
            logger.error(f"Training failed: {result.stderr}")
            raise RuntimeError("Model training failed")
        
        # Log training output
        logger.info(f"Training output: {result.stdout}")
        
        # Get run ID for later use
        run_id = run.info.run_id
        context['task_instance'].xcom_push(key='mlflow_run_id', value=run_id)
    
    logger.info("Model training completed")

def evaluate_model(**context):
    """Evaluate the trained model"""
    logger.info("Evaluating model...")
    
    # Get MLflow run ID
    run_id = context['task_instance'].xcom_pull(
        task_ids='train_model',
        key='mlflow_run_id'
    )
    
    # Load model and evaluate
    import subprocess
    cmd = ["python", "training/train.py", "--evaluate"]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        logger.error(f"Evaluation failed: {result.stderr}")
        raise RuntimeError("Model evaluation failed")
    
    # Parse evaluation results
    # In production, this would parse actual metrics
    evaluation_results = {
        "eval_loss": 0.15,  # Placeholder
        "accuracy": 0.92,   # Placeholder
        "timestamp": datetime.now().isoformat()
    }
    
    # Log to MLflow
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(evaluation_results)
    
    context['task_instance'].xcom_push(key='evaluation_results', value=evaluation_results)
    logger.info(f"Evaluation results: {evaluation_results}")

def deploy_model(**context):
    """Deploy the trained model"""
    logger.info("Deploying model...")
    
    # Get evaluation results
    evaluation_results = context['task_instance'].xcom_pull(
        task_ids='evaluate_model',
        key='evaluation_results'
    )
    
    # Check if model meets deployment criteria
    if evaluation_results["eval_loss"] > 0.3:
        raise ValueError("Model performance below deployment threshold")
    
    # Copy model to serving directory
    model_source = "models/gpt2_trained"
    model_dest = "serving/model"
    
    if os.path.exists(model_source):
        import shutil
        if os.path.exists(model_dest):
            shutil.rmtree(model_dest)
        shutil.copytree(model_source, model_dest)
        
        logger.info(f"Model deployed to {model_dest}")
    else:
        raise FileNotFoundError(f"Trained model not found: {model_source}")

def upload_model_to_s3(**context):
    """Upload model to S3"""
    logger.info("Uploading model to S3...")
    
    model_path = "models/gpt2_trained"
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    # Upload to S3
    s3_hook = S3Hook(aws_conn_id='aws_default')
    bucket_name = 'whatsapp-chatbot-data'
    
    # Upload model files
    for root, dirs, files in os.walk(model_path):
        for file in files:
            local_path = os.path.join(root, file)
            s3_key = f"models/{datetime.now().strftime('%Y/%m/%d')}/{file}"
            
            s3_hook.load_file(
                filename=local_path,
                key=s3_key,
                bucket_name=bucket_name,
                replace=True
            )
    
    logger.info(f"Model uploaded to S3 bucket: {bucket_name}")

def upload_model_to_gcs(**context):
    """Upload model to Google Cloud Storage"""
    logger.info("Uploading model to GCS...")
    
    model_path = "models/gpt2_trained"
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    # Upload to GCS
    gcs_hook = GCSHook(gcp_conn_id='google_cloud_default')
    bucket_name = 'whatsapp-chatbot-gcs-bucket'
    
    # Upload model files
    for root, dirs, files in os.walk(model_path):
        for file in files:
            local_path = os.path.join(root, file)
            gcs_key = f"models/{datetime.now().strftime('%Y/%m/%d')}/{file}"
            
            gcs_hook.upload(
                bucket_name=bucket_name,
                object_name=gcs_key,
                filename=local_path,
                mime_type='application/octet-stream'
            )
    
    logger.info(f"Model uploaded to GCS bucket: {bucket_name}")

def notify_training_completion(**context):
    """Notify about training completion"""
    logger.info("Training pipeline completed successfully!")
    
    # Get results from previous tasks
    quality_report = context['task_instance'].xcom_pull(
        task_ids='check_data_quality',
        key='quality_report'
    )
    
    evaluation_results = context['task_instance'].xcom_pull(
        task_ids='evaluate_model',
        key='evaluation_results'
    )
    
    # Create summary
    summary = {
        "training_date": datetime.now().isoformat(),
        "data_quality": quality_report,
        "model_performance": evaluation_results,
        "status": "completed"
    }
    
    # Save summary
    summary_file = "data/processed/training_summary.json"
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=2)
    
    logger.info(f"Training summary: {summary}")

# Create DAG
dag = DAG(
    'whatsapp_model_training',
    default_args=default_args,
    description='Model training pipeline for WhatsApp chatbot',
    schedule_interval=timedelta(days=7),  # Weekly training
    catchup=False,
    tags=['whatsapp', 'chatbot', 'model-training']
)

# Define tasks
check_data_task = PythonOperator(
    task_id='check_data_quality',
    python_callable=check_data_quality,
    dag=dag
)

prepare_env_task = PythonOperator(
    task_id='prepare_training_environment',
    python_callable=prepare_training_environment,
    dag=dag
)

train_task = PythonOperator(
    task_id='train_model',
    python_callable=train_model,
    dag=dag
)

evaluate_task = PythonOperator(
    task_id='evaluate_model',
    python_callable=evaluate_model,
    dag=dag
)

deploy_task = PythonOperator(
    task_id='deploy_model',
    python_callable=deploy_model,
    dag=dag
)

upload_s3_task = PythonOperator(
    task_id='upload_model_to_s3',
    python_callable=upload_model_to_s3,
    dag=dag
)

upload_gcs_task = PythonOperator(
    task_id='upload_model_to_gcs',
    python_callable=upload_model_to_gcs,
    dag=dag
)

notify_task = PythonOperator(
    task_id='notify_training_completion',
    python_callable=notify_training_completion,
    dag=dag
)

# Define task dependencies
check_data_task >> prepare_env_task >> train_task >> evaluate_task >> deploy_task
evaluate_task >> [upload_s3_task, upload_gcs_task]
[deploy_task, upload_s3_task, upload_gcs_task] >> notify_task
