"""Database init / bootstrap script.

Creates tables via SQLAlchemy metadata and (optionally) seeds a first
admin user. Meant to be run once per fresh environment:

    python -m scripts.init_db            # tables only
    python -m scripts.init_db --seed     # tables + admin user

A custom DATABASE_URL can be provided through the usual VAIDYANETRA_*
env vars.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from typing import Optional

from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

logger = logging.getLogger("vaidyanetra.init_db")

# Default admin seed — only used for bootstrapping a fresh dev/staging DB.
# In production this script is expected to be run WITHOUT --seed and the
# first user is provisioned via the admin API or IaC pipeline.
_SEED_ADMIN_EMAIL = "admin@vaidyanetra.local"
_SEED_ADMIN_PASSWORD = "admin-change-me"


async def create_tables(engine: AsyncEngine) -> None:
    """Run ``Base.metadata.create_all`` under an async connection."""
    from vaidyanetra.common.db.base import Base

    # Importing the models module registers every mapped class on Base.metadata.
    import vaidyanetra.common.db.models  # noqa: F401

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    logger.info("schema created (all tables)")


async def seed_admin_user(engine: AsyncEngine) -> None:
    """Insert a default admin user if one does not already exist."""
    from sqlalchemy import select

    from vaidyanetra.common.db.models import User
    from vaidyanetra.common.schemas import UserRole
    from vaidyanetra.common.utils.hashing import hash_password

    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with factory() as session:
        existing = (
            await session.execute(select(User).where(User.email == _SEED_ADMIN_EMAIL))
        ).scalar_one_or_none()

        if existing is not None:
            logger.info("admin user already present — skipping seed")
            return

        session.add(
            User(
                email=_SEED_ADMIN_EMAIL,
                full_name="VaidyaNetra Admin",
                hashed_password=hash_password(_SEED_ADMIN_PASSWORD),
                role=UserRole.ADMIN,
                is_active=True,
            )
        )
        await session.commit()

    logger.info("admin user seeded (%s)", _SEED_ADMIN_EMAIL)


async def main(seed: bool = False) -> None:
    from vaidyanetra.common.config import get_settings
    from vaidyanetra.common.db.session import init_engine

    settings = get_settings()
    logger.info("env=%s db=%s", settings.ENVIRONMENT.value, settings.DATABASE_URL)

    engine = init_engine(settings)
    try:
        await create_tables(engine)
        if seed:
            await seed_admin_user(engine)
    finally:
        await engine.dispose()

    logger.info("done")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Initialise the VaidyaNetra database.")
    parser.add_argument(
        "--seed",
        action="store_true",
        help="Also seed an initial admin user.",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args()
    asyncio.run(main(seed=args.seed))
