# VaidyaNetra

**AI-Powered Regulatory Inspection Platform for Indian Healthcare**

VaidyaNetra automates pharmaceutical inspection workflows for CDSCO (Central Drugs Standard Control Organisation). It ingests unstructured inspection documents, runs them through a six-stage NLP pipeline, and produces structured compliance reports with full audit traceability.

Built for the Indian regulatory context. Designed for zero manual intervention from upload to final report.

---

## Problem Statement

CDSCO drug inspectors produce thousands of handwritten and semi-structured inspection reports annually. The current process is:

- **Manual** -- officers transcribe findings into Word documents, often missing critical observations
- **Inconsistent** -- report quality varies by inspector, region, and workload
- **Slow** -- a single inspection report can take days to finalize
- **Opaque** -- no centralized audit trail, no version control, no compliance scoring

Regulatory bodies need a system that standardizes inspection output, catches missing fields before submission, and creates a tamper-proof record of every action.

---

## Solution

VaidyaNetra processes inspection documents through six AI-powered stages:

```
Upload --> Anonymize --> Summarize --> Validate --> Compare --> Report
```

| Stage | What It Does | Model |
|-------|-------------|-------|
| **Upload** | Accepts PDF, DOCX, TXT files via drag-and-drop | -- |
| **Anonymize** | Redacts PII/PHI (Aadhaar, PAN, patient names, diagnoses) | ClinicalBERT NER + regex |
| **Summarize** | Generates executive summary with key findings | BigBird-PEGASUS |
| **Validate** | Checks completeness, flags SAEs, detects duplicates | DeBERTa + XGBoost |
| **Compare** | Semantic diff against previous submissions | Sentence Transformers + Cross-Encoder |
| **Report** | Produces structured JSON/PDF compliance report | Flan-T5 |

Every action is logged in a SHA-256 hash-chained audit trail.

---

## Key Features

- **Six-stage NLP pipeline** -- end-to-end document processing with no manual steps
- **Indian PII detection** -- Aadhaar, PAN, UHID, Indian phone numbers, addresses
- **SAE classification** -- automatic Serious Adverse Event detection (non-serious / serious / fatal)
- **Duplicate detection** -- semantic similarity matching across submissions
- **Tamper-proof audit log** -- SHA-256 hash chaining, immutable, chain verification API
- **Role-based access** -- 4 roles, 17 granular permissions, role hierarchy
- **MFA support** -- optional TOTP-based two-factor authentication
- **SSO ready** -- pluggable OAuth2/OIDC provider architecture
- **Policy engine** -- attribute-based policies (time, IP, MFA status, resource ownership)

---

## Architecture

```
                    +------------------+
                    |   React Frontend |
                    |   (Port 3000)    |
                    +--------+---------+
                             |
                        Nginx Proxy
                             |
          +------------------+------------------+
          |         |        |        |         |
     Anonymiser Summariser Validator Comparator Report Gen
     :8003      :8001      :8002     :8004      :8005
          |         |        |        |         |
          +------------------+------------------+
                             |
                    +--------+---------+
                    |   Auth Service   |
                    |   (Port 8006)    |
                    +--------+---------+
                             |
              +--------------+--------------+
              |              |              |
          PostgreSQL      Redis          MinIO
          :5432           :6379         :9000
```

Each service is an independent FastAPI application with its own health endpoint, Swagger docs, and configuration.

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | Python 3.11, FastAPI, Pydantic v2, SQLAlchemy 2.0 (async) |
| NLP | PyTorch, HuggingFace Transformers, Sentence Transformers |
| Database | PostgreSQL 16 |
| Cache | Redis 7 |
| Object Storage | MinIO (S3-compatible) |
| Frontend | React 19, TypeScript 5.7, Vite 6, Tailwind CSS 4 |
| Auth | JWT (python-jose), bcrypt, TOTP (pyotp) |
| Deployment | Docker Compose (MVP), Kubernetes-ready |
| Logging | structlog (structured JSON) |

---

## Quick Start

### Prerequisites

- Docker Desktop (or Docker Engine + Compose v2)
- 8 GB RAM minimum (for ML models on CPU)
- Ports 3000, 5432, 6379, 8001-8006, 9000-9001 available

### Run

```bash
git clone <repository-url>
cd VaidyaNetra

# Start everything (seeds database automatically)
make up

# Or manually:
docker compose up --build -d
```

The `seed-data` container runs automatically on first startup to create tables and populate demo users and sample documents.

### Verify

```bash
make health
```

### Access

| Service | URL |
|---------|-----|
| Frontend | http://localhost:3000 |
| Landing Page | http://localhost:3000/landing |
| Swagger (Summariser) | http://localhost:8001/docs |
| Swagger (Auth) | http://localhost:8006/docs |
| MinIO Console | http://localhost:9001 |

### Stop

```bash
make down        # Stop containers
make clean       # Stop + remove volumes
```

---

## Demo Instructions

1. Open http://localhost:3000/landing -- view the platform overview
2. Click **Get Started** to reach the login page
3. Sign in with the seeded demo credentials
4. Upload a sample inspection document (PDF or TXT)
5. Watch the document flow through all six pipeline stages
6. Review the final structured report with observations and recommendations
7. Check the Audit Log to see the hash-chained activity trail

See [DEMO_GUIDE.md](./DEMO_GUIDE.md) for a detailed walkthrough.

---

## Project Structure

```
VaidyaNetra/
├── vaidyanetra/
│   ├── services/
│   │   ├── anonymiser/        # PII/PHI redaction (port 8003)
│   │   ├── summariser/        # Document summarization (port 8001)
│   │   ├── validator/         # Compliance validation (port 8002)
│   │   ├── comparator/        # Semantic comparison (port 8004)
│   │   ├── report_generator/  # Structured reports (port 8005)
│   │   └── auth/              # Authentication + IAM (port 8006)
│   ├── common/                # Shared: DB, auth, middleware, schemas
│   └── ml/                    # NER training pipeline
├── ui/                        # React frontend
├── deploy/                    # Dockerfiles, nginx, env
├── docker-compose.yml
├── Makefile
```

---

## Future Scope

- **Multi-language support** -- Hindi and regional language document processing
- **GPU acceleration** -- CUDA-enabled containers for production throughput
- **LLaMA 3 integration** -- enhanced summarization and report generation
- **Real-time collaboration** -- multi-user document review with WebSocket sync
- **Mobile inspector app** -- offline-capable field inspection tool
- **FHIR integration** -- interoperability with hospital EHR systems
- **Automated scheduling** -- integration with CDSCO inspection calendars

---

## Team

**Anidha Tech Solutions**

Built for the Indian healthcare regulatory ecosystem.

---

## License

Internal use only. All rights reserved.
