"""Seed sample users and documents for local/dev environments.

Creates one account per RBAC role and uploads a handful of demo
documents to the configured object store. Re-running is safe — existing
rows (matched by email / filename) are skipped.

    python -m scripts.seed_data                 # everything
    python -m scripts.seed_data --users-only    # users only
    python -m scripts.seed_data --docs-only     # docs only
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from typing import Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

logger = logging.getLogger("vaidyanetra.seed")


_SAMPLE_USERS: list[dict[str, str]] = [
    {
        "email": "admin@vaidyanetra.local",
        "full_name": "VaidyaNetra Admin",
        "password": "admin-change-me",
        "role": "admin",
    },
    {
        "email": "regulatory@vaidyanetra.local",
        "full_name": "Regulatory Officer (sample)",
        "password": "regulatory-change-me",
        "role": "regulatory_officer",
    },
    {
        "email": "reviewer@vaidyanetra.local",
        "full_name": "Reviewer / Analyst (sample)",
        "password": "reviewer-change-me",
        "role": "reviewer",
    },
    {
        "email": "auditor@vaidyanetra.local",
        "full_name": "Auditor (sample)",
        "password": "auditor-change-me",
        "role": "auditor",
    },
]

_SAMPLE_DOCUMENTS: list[dict[str, str]] = [
    {
        "filename": "patient_record_001.txt",
        "content": (
            "Patient Info\n"
            "Name: Rajesh Kumar\n"
            "Age: 45\n"
            "Gender: Male\n"
            "\n"
            "Diagnosis\n"
            "Type-2 Diabetes Mellitus\n"
            "Hypertension Stage 1\n"
            "\n"
            "Treatment Plan\n"
            "1. Tab Metformin 500mg 1-0-1\n"
            "2. Tab Amlodipine 5mg 0-0-1\n"
            "3. Diet modification and daily exercise\n"
            "4. Follow-up after 3 months\n"
            "\n"
            "Patient Consent\n"
            "I hereby consent to the treatment described above.\n"
            "\n"
            "Digitally Signed by Dr. Priya Sharma\n"
            "Reg. No. 12345\n"
            "Date: 15/03/2025\n"
        ),
        "content_type": "text/plain",
    },
    {
        "filename": "lab_report_001.txt",
        "content": (
            "Patient Info\n"
            "Name: Anita Singh\n"
            "Age: 32\n"
            "Gender: Female\n"
            "\n"
            "Diagnosis\n"
            "Routine Health Checkup\n"
            "\n"
            "Lab Results\n"
            "HbA1c: 5.4%\n"
            "Fasting Glucose: 92 mg/dL\n"
            "Total Cholesterol: 185 mg/dL\n"
            "HDL: 55 mg/dL\n"
            "LDL: 110 mg/dL\n"
            "Triglycerides: 100 mg/dL\n"
            "\n"
            "Treatment Plan\n"
            "No medication required. Continue healthy lifestyle.\n"
            "\n"
            "Patient consent obtained.\n"
            "Digitally Signed by Dr. Suresh Patel\n"
            "Date: 20/03/2025\n"
        ),
        "content_type": "text/plain",
    },
    {
        "filename": "regulatory_circular_001.txt",
        "content": (
            "Government of India\n"
            "Ministry of Health and Family Welfare\n"
            "\n"
            "Circular No. HC/2025/001\n"
            "Date: 01/01/2025\n"
            "\n"
            "Subject: Implementation of Electronic Health Records\n"
            "\n"
            "All clinical establishments registered under the Clinical "
            "Establishments Act, 2010 are hereby directed to implement "
            "electronic health records (EHR) in compliance with the "
            "standards notified vide S.O. 1234(E) dated 15/06/2024.\n"
            "\n"
            "The deadline for compliance is 31/03/2026.\n"
            "\n"
            "Non-compliance will attract penalties under Section 40 "
            "read with Section 41 of the Clinical Establishments Act, 2010.\n"
            "\n"
            "Hospitals accredited by NABH should comply within the "
            "first phase ending 30/09/2025.\n"
        ),
        "content_type": "text/plain",
    },
]


async def seed_users(engine: AsyncEngine) -> list[str]:
    """Insert sample users (one per role). Returns the emails that were created."""
    from vaidyanetra.common.db.models import User
    from vaidyanetra.common.schemas import UserRole
    from vaidyanetra.common.utils.hashing import hash_password

    role_map = {
        "admin": UserRole.ADMIN,
        "regulatory_officer": UserRole.REGULATORY_OFFICER,
        "reviewer": UserRole.REVIEWER,
        "auditor": UserRole.AUDITOR,
    }

    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    created: list[str] = []

    async with factory() as session:
        for user_data in _SAMPLE_USERS:
            existing = (
                await session.execute(select(User).where(User.email == user_data["email"]))
            ).scalar_one_or_none()

            if existing is not None:
                logger.info("user exists, skipping: %s", user_data["email"])
                continue

            session.add(
                User(
                    email=user_data["email"],
                    full_name=user_data["full_name"],
                    hashed_password=hash_password(user_data["password"]),
                    role=role_map[user_data["role"]],
                    is_active=True,
                )
            )
            created.append(user_data["email"])
            logger.info("created user: %s (%s)", user_data["email"], user_data["role"])

        await session.commit()

    return created


async def seed_documents(engine: AsyncEngine) -> list[str]:
    """Upload sample documents to object storage and register them in the DB."""
    from vaidyanetra.common.db.models import Document
    from vaidyanetra.common.schemas import DocumentStatus
    from vaidyanetra.common.utils.hashing import hash_bytes
    from vaidyanetra.common.utils.storage import get_storage

    storage = get_storage()
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    created: list[str] = []

    async with factory() as session:
        for doc_data in _SAMPLE_DOCUMENTS:
            existing = (
                await session.execute(
                    select(Document).where(Document.filename == doc_data["filename"])
                )
            ).scalar_one_or_none()

            if existing is not None:
                logger.info("document exists, skipping: %s", doc_data["filename"])
                continue

            content_bytes = doc_data["content"].encode("utf-8")
            storage_path = f"seed/{doc_data['filename']}"

            storage.upload_bytes(
                data=content_bytes,
                object_name=storage_path,
                content_type=doc_data["content_type"],
            )

            session.add(
                Document(
                    filename=doc_data["filename"],
                    content_hash=hash_bytes(content_bytes),
                    status=DocumentStatus.COMPLETED,
                    storage_path=storage_path,
                    file_size=len(content_bytes),
                    mime_type=doc_data["content_type"],
                )
            )
            created.append(doc_data["filename"])
            logger.info("created document: %s", doc_data["filename"])

        await session.commit()

    return created


async def main(users_only: bool = False, docs_only: bool = False) -> None:
    from vaidyanetra.common.config import get_settings
    from vaidyanetra.common.db.session import init_engine

    settings = get_settings()
    logger.info("env=%s db=%s", settings.ENVIRONMENT.value, settings.DATABASE_URL)

    engine = init_engine(settings)
    try:
        if not docs_only:
            emails = await seed_users(engine)
            logger.info("users created: %d", len(emails))

        if not users_only:
            files = await seed_documents(engine)
            logger.info("documents created: %d", len(files))
    finally:
        await engine.dispose()

    logger.info("done")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Seed test data into the VaidyaNetra database and object store.",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--users-only", action="store_true", help="Seed users only.")
    group.add_argument("--docs-only", action="store_true", help="Seed documents only.")
    return parser.parse_args(argv)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args()
    asyncio.run(main(users_only=args.users_only, docs_only=args.docs_only))
