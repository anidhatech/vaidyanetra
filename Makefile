###############################################################################
# VaidyaNetra MVP — Makefile
# ──────────────────────────
# Simple commands to build, run, and manage the platform locally.
#
#   make up        — Build and start everything
#   make down      — Stop and remove containers
#   make logs      — Tail all service logs
#   make status    — Show running containers
#   make clean     — Remove containers, volumes, and images
###############################################################################

COMPOSE = docker compose -f docker-compose.yml

.PHONY: help up down logs status clean rebuild health frontend-dev

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

up: ## Build and start all services
	$(COMPOSE) up --build -d
	@echo ""
	@echo "══════════════════════════════════════════════════"
	@echo "  VaidyaNetra MVP is starting..."
	@echo "══════════════════════════════════════════════════"
	@echo ""
	@echo "  Frontend:        http://localhost:3000"
	@echo "  Landing Page:    http://localhost:3000/landing"
	@echo ""
	@echo "  Anonymiser API:  http://localhost:8003/docs"
	@echo "  Summariser API:  http://localhost:8001/docs"
	@echo "  Validator API:   http://localhost:8002/docs"
	@echo "  Comparator API:  http://localhost:8004/docs"
	@echo "  Report Gen API:  http://localhost:8005/docs"
	@echo "  Auth API:        http://localhost:8006/docs"
	@echo ""
	@echo "  PostgreSQL:      localhost:5432"
	@echo "  Redis:           localhost:6379"
	@echo "  MinIO Console:   http://localhost:9001"
	@echo "══════════════════════════════════════════════════"

down: ## Stop all services
	$(COMPOSE) down

logs: ## Tail logs from all services
	$(COMPOSE) logs -f

logs-backend: ## Tail logs from backend services only
	$(COMPOSE) logs -f anonymiser summariser validator comparator report-generator auth

status: ## Show running containers and health
	$(COMPOSE) ps

health: ## Check health of all services
	@echo "Checking service health..."
	@curl -sf http://localhost:8003/health > /dev/null 2>&1 && echo "  Anonymiser:       ✓ healthy" || echo "  Anonymiser:       ✗ down"
	@curl -sf http://localhost:8001/health > /dev/null 2>&1 && echo "  Summariser:       ✓ healthy" || echo "  Summariser:       ✗ down"
	@curl -sf http://localhost:8002/health > /dev/null 2>&1 && echo "  Validator:        ✓ healthy" || echo "  Validator:        ✗ down"
	@curl -sf http://localhost:8004/health > /dev/null 2>&1 && echo "  Comparator:       ✓ healthy" || echo "  Comparator:       ✗ down"
	@curl -sf http://localhost:8005/health > /dev/null 2>&1 && echo "  Report Generator: ✓ healthy" || echo "  Report Generator: ✗ down"
	@curl -sf http://localhost:8006/health > /dev/null 2>&1 && echo "  Auth:             ✓ healthy" || echo "  Auth:             ✗ down"
	@curl -sf http://localhost:3000  > /dev/null 2>&1 && echo "  Frontend:         ✓ healthy" || echo "  Frontend:         ✗ down"

rebuild: ## Force rebuild all images
	$(COMPOSE) up --build --force-recreate -d

clean: ## Stop containers AND remove volumes/images
	$(COMPOSE) down -v --rmi local
	@echo "Cleaned up all containers, volumes, and local images."

infra: ## Start only infrastructure (postgres, redis, minio)
	$(COMPOSE) up -d postgres redis minio
	@echo "Infrastructure ready: PostgreSQL:5432  Redis:6379  MinIO:9000"

frontend-dev: ## Run frontend in dev mode (hot reload, not Docker)
	cd ui && npm run dev
