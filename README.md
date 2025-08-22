# WhatsApp Chatbot MVP for GTA Cloud Kitchen

A production-ready AI-powered WhatsApp chatbot system with full MLOps pipeline for automated customer interaction and order management.

## 🍕 Overview

This chatbot leverages state-of-the-art transformer models to handle customer inquiries automatically via WhatsApp Business API, with continuous learning capabilities and comprehensive monitoring. Perfect for restaurants and food delivery businesses.

## 🏗️ Architecture

- **WhatsApp Integration**: WhatsApp Business API for customer communication
- **AI Model**: Transformers + TensorFlow for intelligent responses
- **Data Pipeline**: Apache Airflow for scheduled data ingestion and processing
- **Training**: Automated model training with MLflow experiment tracking
- **Serving**: Kubernetes-based API deployment with auto-scaling
- **Monitoring**: Prometheus/Grafana for infrastructure, MLflow for experiments
- **Storage**: PostgreSQL for data, Redis for sessions, S3/GCS for models

## 🛠️ Tech Stack

### Core Technologies
- **AI/ML**: Transformers, TensorFlow, PyTorch, Scikit-learn
- **API**: FastAPI, Uvicorn, Pydantic
- **WhatsApp**: WhatsApp Business API v18.0
- **Database**: PostgreSQL, Redis
- **Cloud**: AWS S3, Google Cloud Storage, SageMaker

### MLOps & DevOps
- **Orchestration**: Apache Airflow
- **Containerization**: Docker, Docker Compose
- **Orchestration**: Kubernetes
- **Monitoring**: Prometheus, Grafana, MLflow
- **CI/CD**: GitHub Actions (configurable)

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- Docker & Docker Compose
- WhatsApp Business API account
- OpenAI API key (optional)
- AWS/GCP credentials (optional)

### 1. Environment Setup
```bash
# Clone the repository
git clone <repository-url>
cd whatsapp-chatbot-mvp

# Run initial setup (includes virtual environment)
make setup

# OR set up step by step:
# 1. Create virtual environment
make setup-venv

# 2. Activate virtual environment
# On Linux/Mac:
source venv/bin/activate
# On Windows:
venv\Scripts\activate

# 3. Install dependencies
make install-venv

# 4. Copy and edit environment variables
cp env.example .env
# Edit .env with your API keys and configuration
```

### 2. Build & Run
```bash
# Build the application
make build

# Start all services
make run

# Check status
make monitor
```

### 3. Test the System
```bash
# Run tests
make test

# Test API endpoints
curl http://localhost:8080/health
curl http://localhost:8080/config
```

## 📋 Configuration

### Environment Variables
Key environment variables in `.env`:

```bash
# WhatsApp Business API
WHATSAPP_API_TOKEN=your-whatsapp-api-token
WHATSAPP_PHONE_NUMBER_ID=your-phone-number-id
WHATSAPP_VERIFY_TOKEN=your-verify-token

# Database
DB_HOST=localhost
DB_PORT=5432
DB_NAME=whatsapp_chatbot_db
DB_USER=chatbot_user
DB_PASSWORD=secure_password

# AI Model
HUGGINGFACE_API_TOKEN=your-huggingface-token
MODEL_NAME=gpt2
MODEL_PATH=models/

# Cloud Storage
AWS_ACCESS_KEY_ID=your-aws-key
AWS_SECRET_ACCESS_KEY=your-aws-secret
S3_BUCKET=whatsapp-chatbot-data

# Monitoring
MLFLOW_TRACKING_URI=http://localhost:5000
PROMETHEUS_ENDPOINT=http://localhost:9090
```

## 🍽️ Features

### Customer Interaction
- **Menu Inquiry**: Automatic menu display with categories
- **Order Processing**: Intelligent order taking and confirmation
- **Delivery Tracking**: Real-time delivery status updates
- **Hours & Contact**: Instant business information
- **Complaint Handling**: Automated issue escalation

### AI Capabilities
- **Intent Classification**: Understands customer intent
- **Entity Extraction**: Extracts order details, quantities, preferences
- **Context Awareness**: Maintains conversation context
- **Multi-language Support**: Ready for internationalization
- **Fallback Handling**: Graceful error recovery

### Business Intelligence
- **Conversation Analytics**: Track interaction patterns
- **Order Analytics**: Monitor popular items and trends
- **Performance Metrics**: Response time and accuracy tracking
- **Customer Insights**: User behavior analysis

## 📊 Monitoring & Analytics

### Available Dashboards
- **API Performance**: Response times, error rates, throughput
- **Model Performance**: Accuracy, confidence scores, drift detection
- **Business Metrics**: Orders, revenue, customer satisfaction
- **Infrastructure**: CPU, memory, disk usage

### Access Points
- **Grafana**: http://localhost:3000 (admin/admin)
- **MLflow**: http://localhost:5000
- **Prometheus**: http://localhost:9090
- **Airflow**: http://localhost:8081

## 🔄 MLOps Pipeline

### Data Pipeline (Airflow)
```bash
# View DAGs
make logs

# Manual trigger
curl -X POST http://localhost:8081/api/v1/dags/whatsapp_data_ingestion/dagRuns \
  -H "Content-Type: application/json" \
  -d '{"conf": {}}'
```

### Training Pipeline
```bash
# Train model
make train

# Monitor training
make monitor
```

### Deployment
```bash
# Deploy to Kubernetes
make deploy

# Deploy to development
make deploy-dev
```

## 🧪 Testing

### Run All Tests
```bash
make test
```

### Test Categories
- **Unit Tests**: Core functionality testing
- **Integration Tests**: API and database integration
- **Performance Tests**: Load and stress testing
- **Security Tests**: Vulnerability scanning

### Test Coverage
```bash
# Generate coverage report
pytest --cov=src --cov-report=html
open htmlcov/index.html
```

## 🚀 Deployment

### Local Development
```bash
# Development environment
make run-dev

# View logs
make logs

# Access shell
make shell
```

### Production Deployment
```bash
# Build production image
make build

# Deploy to Kubernetes
make deploy

# Monitor deployment
kubectl get pods -n whatsapp-chatbot
```

### Cloud Deployment
```bash
# AWS EKS
eksctl create cluster --name whatsapp-chatbot --region us-east-1
make deploy

# Google GKE
gcloud container clusters create whatsapp-chatbot
make deploy
```

## 📈 Scaling

### Horizontal Scaling
- **Auto-scaling**: Kubernetes HPA based on CPU/memory
- **Load Balancing**: Multiple replicas with health checks
- **Database Scaling**: Read replicas and connection pooling

### Performance Optimization
- **Model Optimization**: Quantization and pruning
- **Caching**: Redis for session and response caching
- **CDN**: Static content delivery optimization

## 🔒 Security

### Security Features
- **API Authentication**: JWT tokens and API keys
- **Data Encryption**: TLS/SSL for data in transit
- **Secrets Management**: Kubernetes secrets for sensitive data
- **Input Validation**: Comprehensive input sanitization
- **Rate Limiting**: Protection against abuse

### Security Scanning
```bash
# Run security checks
make security-check
```

## 📚 API Documentation

### Core Endpoints
- `GET /health` - Health check
- `GET /config` - Configuration info
- `POST /webhook` - WhatsApp webhook handler
- `POST /chat` - Direct chat endpoint
- `POST /send-message` - Send WhatsApp message
- `GET /metrics` - System metrics

### Example Usage
```bash
# Test chat endpoint
curl -X POST http://localhost:8080/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "What is on your menu?",
    "phone_number": "+1234567890",
    "context": []
  }'

# Send welcome message
curl -X POST "http://localhost:8080/send-welcome?phone_number=+1234567890"
```

## 🤝 Contributing

### Development Setup
```bash
# Install development dependencies
pip install -r requirements-dev.txt

# Setup pre-commit hooks
pre-commit install

# Run linting
make lint

# Format code
make format
```

### Code Standards
- **Python**: PEP 8, type hints, docstrings
- **Testing**: 90%+ coverage requirement
- **Documentation**: Comprehensive docstrings and README
- **Security**: Regular security audits

## 📄 License

MIT License - see [LICENSE](LICENSE) file for details.

## 🆘 Support

### Troubleshooting
```bash
# Check service status
docker-compose ps

# View logs
make logs

# Restart services
make stop && make run

# Reset database
make db-reset
```

### Common Issues
1. **WhatsApp API Errors**: Verify API token and phone number ID
2. **Model Loading Issues**: Check HuggingFace token and model path
3. **Database Connection**: Verify PostgreSQL credentials and connectivity
4. **Memory Issues**: Adjust resource limits in docker-compose.yml

### Getting Help
- **Documentation**: Check this README and inline code comments
- **Issues**: Create GitHub issues for bugs and feature requests
- **Discussions**: Use GitHub Discussions for questions and ideas

## 🎯 Roadmap

### Phase 1 (Current)
- ✅ WhatsApp Business API integration
- ✅ Basic AI model implementation
- ✅ MLOps pipeline setup
- ✅ Kubernetes deployment

### Phase 2 (Next)
- 🔄 Multi-language support
- 🔄 Advanced analytics dashboard
- 🔄 A/B testing framework
- 🔄 Voice message support

### Phase 3 (Future)
- 📋 Integration with POS systems
- 📋 Advanced NLP with custom training
- 📋 Predictive analytics
- 📋 Mobile app companion

---

**Built with ❤️ for GTA Cloud Kitchen**
