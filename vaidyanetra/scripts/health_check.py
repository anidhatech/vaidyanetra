"""
Health-check script for all VaidyaNetra microservices.

Sends HTTP GET requests to the ``/health`` endpoint of each service
and prints a formatted status table.  Returns exit code 0 when all
services are healthy, 1 otherwise.

Usage::

    # Check all services with default URLs
    python -m scripts.health_check

    # Custom base URLs via environment variables
    ANONYMISER_URL=http://host:8001 python -m scripts.health_check

    # Custom base URLs via command-line arguments
    python -m scripts.health_check \\
        --anonymiser-url http://host:8001 \\
        --summariser-url http://host:8002
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from dataclasses import dataclass
from typing import Optional

import httpx


# -- Configuration -----------------------------------------------------------

_DEFAULT_SERVICES: dict[str, str] = {
    "summariser": "http://localhost:8001",
    "validator": "http://localhost:8002",
    "anonymiser": "http://localhost:8003",
    "comparator": "http://localhost:8004",
}


@dataclass
class ServiceHealth:
    """
    Health-check result for a single service.

    Attributes:
        name: Human-readable service name.
        url: Full URL that was checked.
        healthy: Whether the service responded with HTTP 200.
        status: Status string from the response body (e.g. ``"healthy"``).
        version: Version string from the response body.
        response_time_ms: Round-trip time in milliseconds.
        error: Error message if the check failed.
    """

    name: str
    url: str
    healthy: bool
    status: str = ""
    version: str = ""
    response_time_ms: float = 0.0
    error: str = ""


# -- Core logic --------------------------------------------------------------


async def check_service(
    client: httpx.AsyncClient,
    name: str,
    base_url: str,
    timeout: float = 5.0,
) -> ServiceHealth:
    """
    Check the health of a single service by hitting its ``/health``
    endpoint.

    Args:
        client: Shared ``httpx.AsyncClient`` instance.
        name: Service name for display purposes.
        base_url: Base URL of the service (e.g. ``http://localhost:8001``).
        timeout: Request timeout in seconds.

    Returns:
        A :class:`ServiceHealth` result.
    """
    url = f"{base_url.rstrip('/')}/health"
    try:
        response = await client.get(url, timeout=timeout)
        elapsed_ms = response.elapsed.total_seconds() * 1000

        if response.status_code == 200:
            data = response.json()
            return ServiceHealth(
                name=name,
                url=url,
                healthy=True,
                status=data.get("status", "unknown"),
                version=data.get("version", "unknown"),
                response_time_ms=round(elapsed_ms, 1),
            )
        else:
            return ServiceHealth(
                name=name,
                url=url,
                healthy=False,
                status=f"HTTP {response.status_code}",
                response_time_ms=round(elapsed_ms, 1),
                error=f"Unexpected status code: {response.status_code}",
            )
    except httpx.ConnectError:
        return ServiceHealth(
            name=name,
            url=url,
            healthy=False,
            error="Connection refused",
        )
    except httpx.TimeoutException:
        return ServiceHealth(
            name=name,
            url=url,
            healthy=False,
            error=f"Timeout after {timeout}s",
        )
    except Exception as exc:
        return ServiceHealth(
            name=name,
            url=url,
            healthy=False,
            error=str(exc),
        )


async def check_all_services(
    service_urls: dict[str, str],
    timeout: float = 5.0,
) -> list[ServiceHealth]:
    """
    Check all services concurrently and return their health status.

    Args:
        service_urls: Mapping of service name to base URL.
        timeout: Per-request timeout in seconds.

    Returns:
        List of :class:`ServiceHealth` results, one per service.
    """
    async with httpx.AsyncClient() as client:
        tasks = [
            check_service(client, name, url, timeout)
            for name, url in service_urls.items()
        ]
        return await asyncio.gather(*tasks)


# -- Display -----------------------------------------------------------------


def print_status_table(results: list[ServiceHealth]) -> None:
    """
    Print a formatted ASCII table showing the health of each service.

    Args:
        results: List of health-check results to display.
    """
    header = f"{'Service':<14} {'Status':<12} {'Version':<12} {'Time (ms)':<12} {'URL'}"
    separator = "-" * len(header)

    print()
    print("VaidyaNetra Health Check")
    print(separator)
    print(header)
    print(separator)

    for result in results:
        if result.healthy:
            status_display = f"OK ({result.status})"
        else:
            status_display = f"FAIL"

        version_display = result.version if result.healthy else "-"
        time_display = f"{result.response_time_ms:.1f}" if result.healthy else "-"

        print(
            f"{result.name:<14} {status_display:<12} {version_display:<12} "
            f"{time_display:<12} {result.url}"
        )

        if result.error:
            print(f"{'':>14} Error: {result.error}")

    print(separator)

    healthy_count = sum(1 for r in results if r.healthy)
    total_count = len(results)
    print(f"\n{healthy_count}/{total_count} services healthy.")
    print()


# -- CLI ---------------------------------------------------------------------


def build_service_urls(args: argparse.Namespace) -> dict[str, str]:
    """
    Build the service URL mapping from CLI arguments and environment
    variables.

    Priority order (highest to lowest):
    1. Command-line arguments.
    2. Environment variables (``ANONYMISER_URL``, etc.).
    3. Default URLs.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Mapping of service name to base URL.
    """
    urls: dict[str, str] = {}
    for name, default_url in _DEFAULT_SERVICES.items():
        env_var = f"{name.upper()}_URL"
        cli_attr = f"{name}_url"
        cli_value = getattr(args, cli_attr, None)
        env_value = os.environ.get(env_var)

        if cli_value:
            urls[name] = cli_value
        elif env_value:
            urls[name] = env_value
        else:
            urls[name] = default_url

    return urls


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """
    Parse command-line arguments for the health-check script.

    Args:
        argv: Argument list. Uses ``sys.argv[1:]`` when ``None``.

    Returns:
        Parsed namespace.
    """
    parser = argparse.ArgumentParser(
        description="Check health of all VaidyaNetra microservices.",
    )
    parser.add_argument(
        "--anonymiser-url",
        default=None,
        help="Base URL for the Anonymiser service.",
    )
    parser.add_argument(
        "--summariser-url",
        default=None,
        help="Base URL for the Summariser service.",
    )
    parser.add_argument(
        "--validator-url",
        default=None,
        help="Base URL for the Validator service.",
    )
    parser.add_argument(
        "--comparator-url",
        default=None,
        help="Base URL for the Comparator service.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=5.0,
        help="Request timeout in seconds (default: 5.0).",
    )
    return parser.parse_args(argv)


async def main(argv: Optional[list[str]] = None) -> int:
    """
    Run health checks against all services and print results.

    Args:
        argv: Optional CLI argument list for testing.

    Returns:
        Exit code: 0 if all services are healthy, 1 otherwise.
    """
    args = parse_args(argv)
    service_urls = build_service_urls(args)

    results = await check_all_services(service_urls, timeout=args.timeout)
    print_status_table(results)

    all_healthy = all(r.healthy for r in results)
    return 0 if all_healthy else 1


if __name__ == "__main__":
    exit_code = asyncio.run(main())
    sys.exit(exit_code)
