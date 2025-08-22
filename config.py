import os
from typing import Optional

class Config:
    def __init__(self):
        # Database Configuration
        self.db_host = os.getenv("DB_HOST", "localhost")
        self.db_port = int(os.getenv("DB_PORT", "5432"))
        self.db_name = os.getenv("DB_NAME", "whatsapp_chatbot_db")
        self.db_user = os.getenv("DB_USER", "chatbot_user")
        self.db_password = os.getenv("DB_PASSWORD", "secure_password")
        
        # OpenAI Configuration
        self.openai_api_key = os.getenv("OPENAI_API_KEY")
        
        # AWS Configuration
        self.aws_access_key = os.getenv("AWS_ACCESS_KEY_ID")
        self.aws_secret_key = os.getenv("AWS_SECRET_ACCESS_KEY")
        self.aws_region = os.getenv("AWS_REGION", "us-east-1")
        self.s3_bucket = os.getenv("S3_BUCKET", "whatsapp-chatbot-data")
        
        # Google Cloud Configuration
        self.gcs_bucket = os.getenv("GCS_BUCKET", "whatsapp-chatbot-gcs-bucket")
        self.google_credentials = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
        
        # WhatsApp Business API Configuration
        self.whatsapp_api_token = os.getenv("WHATSAPP_API_TOKEN")
        self.whatsapp_phone_number_id = os.getenv("WHATSAPP_PHONE_NUMBER_ID")
        self.whatsapp_verify_token = os.getenv("WHATSAPP_VERIFY_TOKEN")
        self.whatsapp_webhook_url = os.getenv("WHATSAPP_WEBHOOK_URL")
        
        # Model Configuration
        self.huggingface_api_token = os.getenv("HUGGINGFACE_API_TOKEN")
        self.model_name = os.getenv("MODEL_NAME", "gpt2")
        self.model_path = os.getenv("MODEL_PATH", "models/")
        self.model_version = os.getenv("MODEL_VERSION", "v1.0")
        
        # MLflow Configuration
        self.mlflow_tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
        self.mlflow_experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "whatsapp-chatbot")
        
        # Monitoring Configuration
        self.prometheus_endpoint = os.getenv("PROMETHEUS_ENDPOINT", "http://localhost:9090")
        self.grafana_url = os.getenv("GRAFANA_URL", "http://localhost:3000")
        self.sagemaker_endpoint_name = os.getenv("SAGEMAKER_ENDPOINT_NAME", "whatsapp-chatbot-endpoint")
        
        # Application Configuration
        self.log_level = os.getenv("LOG_LEVEL", "INFO")
        self.environment = os.getenv("ENVIRONMENT", "development")
        self.api_port = int(os.getenv("API_PORT", "8080"))
        self.debug = os.getenv("DEBUG", "True").lower() == "true"
        
        # Airflow Configuration
        self.airflow_home = os.getenv("AIRFLOW_HOME", "/opt/airflow")
        self.airflow_db_conn = os.getenv("AIRFLOW_DB_CONN")
        
        # Kubernetes Configuration
        self.k8s_namespace = os.getenv("K8S_NAMESPACE", "whatsapp-chatbot")
        self.docker_registry = os.getenv("DOCKER_REGISTRY", "your-registry.com")
        self.image_tag = os.getenv("IMAGE_TAG", "latest")

config = Config()
