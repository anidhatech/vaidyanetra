.PHONY: help dev dev-infra test lint format build deploy-local down clean logs migrate shell health

help: ## Show this help message
	@echo "VaidyaNetra - Healthcare Regulatory AI Platform"
	@echo ""
	@echo "Usage: make [target]"
	@echo ""
	@echo "Targets:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

dev: ## Start all services with build
	docker-compose up --build

dev-infra: ## Start infrastructure services only (postgres, redis, minio)
	docker-compose up postgres redis minio

test: ## Run test suite
	python -m pytest tests/ -v --tb=short

lint: ## Run linters (ruff + mypy)
	ruff check . && mypy .

format: ## Format code (black + ruff fix)
	black . && ruff check --fix .

build: ## Build all Docker images
	docker-compose build

deploy-local: ## Deploy all services in detached mode
	docker-compose up -d --build

down: ## Stop all services
	docker-compose down

clean: ## Stop all services and remove volumes
	docker-compose down -v --remove-orphans

logs: ## Follow logs for all services
	docker-compose logs -f

migrate: ## Run database migrations
	alembic upgrade head

shell: ## Open psql shell to the database
	docker-compose exec postgres psql -U postgres -d vaidyanetra

health: ## Check health of all services
	@echo "Checking service health..."
	@echo "--- Anonymiser (8003) ---"
	@curl -sf http://localhost:8003/health && echo "" || echo "UNHEALTHY"
	@echo "--- Summariser (8001) ---"
	@curl -sf http://localhost:8001/health && echo "" || echo "UNHEALTHY"
	@echo "--- Validator (8002) ---"
	@curl -sf http://localhost:8002/health && echo "" || echo "UNHEALTHY"
	@echo "--- Comparator (8004) ---"
	@curl -sf http://localhost:8004/health && echo "" || echo "UNHEALTHY"
