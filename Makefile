# WhatsApp Chatbot MVP for GTA Cloud Kitchen
# Makefile for development and deployment

.PHONY: help install test build run clean deploy setup

# Default target
help:
	@echo "WhatsApp Chatbot MVP - Available commands:"
	@echo ""
	@echo "Development:"
	@echo "  install     - Install dependencies"
	@echo "  test        - Run tests"
	@echo "  lint        - Run linting"
	@echo "  format      - Format code"
	@echo ""
	@echo "Building:"
	@echo "  build       - Build Docker image"
	@echo "  build-dev   - Build development Docker image"
	@echo ""
	@echo "Running:"
	@echo "  run         - Run with Docker Compose"
	@echo "  run-dev     - Run development environment"
	@echo "  stop        - Stop all services"
	@echo ""
	@echo "Deployment:"
	@echo "  deploy      - Deploy to Kubernetes"
	@echo "  deploy-dev  - Deploy to development environment"
	@echo ""
	@echo "Data & Training:"
	@echo "  train       - Train the model"
	@echo "  data-setup  - Setup data directories"
	@echo ""
	@echo "Utilities:"
	@echo "  clean       - Clean up generated files"
	@echo "  setup       - Initial project setup"
	@echo "  logs        - View logs"
	@echo "  shell       - Open shell in container"

# Development
install:
	@echo "Installing dependencies..."
	pip install -r requirements.txt
	@echo "Dependencies installed successfully!"

test:
	@echo "Running tests..."
	pytest tests/ -v --cov=src --cov-report=html
	@echo "Tests completed!"

lint:
	@echo "Running linting..."
	flake8 src/ tests/ --max-line-length=120 --ignore=E203,W503
	black --check src/ tests/
	mypy src/

format:
	@echo "Formatting code..."
	black src/ tests/
	isort src/ tests/
	@echo "Code formatted!"

# Building
build:
	@echo "Building production Docker image..."
	docker build -t whatsapp-chatbot:latest .
	@echo "Production image built successfully!"

build-dev:
	@echo "Building development Docker image..."
	docker build -t whatsapp-chatbot:dev --target development .
	@echo "Development image built successfully!"

# Running
run:
	@echo "Starting production environment..."
	docker-compose up -d
	@echo "Production environment started!"
	@echo "API available at: http://localhost:8080"
	@echo "MLflow available at: http://localhost:5000"
	@echo "Grafana available at: http://localhost:3000"
	@echo "Airflow available at: http://localhost:8081"

run-dev:
	@echo "Starting development environment..."
	docker-compose -f docker-compose.dev.yml up -d
	@echo "Development environment started!"

stop:
	@echo "Stopping all services..."
	docker-compose down
	@echo "All services stopped!"

# Deployment
deploy:
	@echo "Deploying to Kubernetes..."
	kubectl create namespace whatsapp-chatbot --dry-run=client -o yaml | kubectl apply -f -
	kubectl apply -f k8s/deployment.yaml
	@echo "Deployment completed!"

deploy-dev:
	@echo "Deploying to development environment..."
	kubectl create namespace whatsapp-chatbot-dev --dry-run=client -o yaml | kubectl apply -f -
	kubectl apply -f k8s/deployment-dev.yaml
	@echo "Development deployment completed!"

# Data & Training
train:
	@echo "Training the model..."
	python training/train.py --epochs 3 --lr 3e-5 --batch-size 4
	@echo "Training completed!"

data-setup:
	@echo "Setting up data directories..."
	mkdir -p data/raw data/processed models logs
	@echo "Data directories created!"

# Utilities
clean:
	@echo "Cleaning up..."
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	rm -rf .pytest_cache/
	rm -rf htmlcov/
	rm -rf .coverage
	@echo "Cleanup completed!"

setup:
	@echo "Setting up WhatsApp Chatbot MVP..."
	@echo "1. Creating virtual environment..."
	python -m venv venv
	@echo "2. Creating directories..."
	mkdir -p data/raw data/processed models logs configs
	@echo "3. Copying environment file..."
	cp env.example .env
	@echo "4. Installing dependencies..."
	venv/bin/pip install -r requirements.txt
	@echo "5. Setting up pre-commit hooks..."
	venv/bin/pre-commit install
	@echo "Setup completed!"
	@echo ""
	@echo "Next steps:"
	@echo "1. Activate virtual environment: source venv/bin/activate (Linux/Mac) or venv\\Scripts\\activate (Windows)"
	@echo "2. Edit .env file with your configuration"
	@echo "3. Run 'make run' to start the environment"
	@echo "4. Run 'make train' to train the model"

setup-venv:
	@echo "Setting up virtual environment..."
	python -m venv venv
	@echo "Virtual environment created!"
	@echo "Activate it with: source venv/bin/activate (Linux/Mac) or venv\\Scripts\\activate (Windows)"

install-venv:
	@echo "Installing dependencies in virtual environment..."
	venv/bin/pip install -r requirements.txt
	@echo "Dependencies installed successfully!"

activate-venv:
	@echo "To activate virtual environment:"
	@echo "Linux/Mac: source venv/bin/activate"
	@echo "Windows: venv\\Scripts\\activate"

logs:
	@echo "Viewing logs..."
	docker-compose logs -f whatsapp-chatbot

shell:
	@echo "Opening shell in container..."
	docker-compose exec whatsapp-chatbot /bin/bash

# Monitoring
monitor:
	@echo "Opening monitoring dashboards..."
	@echo "Prometheus: http://localhost:9090"
	@echo "Grafana: http://localhost:3000 (admin/admin)"
	@echo "MLflow: http://localhost:5000"

# Database
db-migrate:
	@echo "Running database migrations..."
	alembic upgrade head

db-reset:
	@echo "Resetting database..."
	docker-compose down -v
	docker-compose up -d postgres
	sleep 10
	make db-migrate

# Backup and restore
backup:
	@echo "Creating backup..."
	timestamp=$$(date +%Y%m%d_%H%M%S)
	docker-compose exec postgres pg_dump -U chatbot_user whatsapp_chatbot_db > backup_$$timestamp.sql
	@echo "Backup created: backup_$$timestamp.sql"

restore:
	@echo "Restoring from backup..."
	@read -p "Enter backup file name: " backup_file; \
	docker-compose exec -T postgres psql -U chatbot_user whatsapp_chatbot_db < $$backup_file
	@echo "Restore completed!"

# Security
security-check:
	@echo "Running security checks..."
	bandit -r src/
	safety check
	@echo "Security checks completed!"

# Performance
benchmark:
	@echo "Running performance benchmarks..."
	python -m pytest tests/test_performance.py -v
	@echo "Benchmarks completed!"

# Documentation
docs:
	@echo "Generating documentation..."
	pdoc --html src/ --output-dir docs/
	@echo "Documentation generated in docs/"

# Release
release:
	@echo "Creating release..."
	@read -p "Enter version number: " version; \
	git tag -a v$$version -m "Release v$$version"; \
	git push origin v$$version
	@echo "Release v$$version created!"
