import pytest
import httpx
import time
import os
import sys

# Configuration constants with defaults
DEFAULT_TIMEOUT = 1200  # 20 minutes
DEFAULT_POLL_INTERVAL = 5
BASE_URL = os.getenv("TEST_BASE_URL", "http://localhost")

# Full list of services to health check (session fixture and the parametrized
# health test). Overridable via TEST_SERVICES (comma separated) - CI starts
# every service, so it leaves the variable unset and this default applies.
ALL_SERVICES = [
    "tts",
    "ocr",
    "extraction",
    "asr-tiny",
    "sentiment",
    "emotion-nuance",
    "emotion-vibe",
    "emotion-state",
    "debug-processor",
    "transcript",
    "barcode",
    "callback-tester",
    "ocrpdf",
    "ics",
    "media",
    "resume",
    "crawler",
    "imageconvert",
    "html2pdf",
    "audiosplit"
]


def _split(raw: str) -> list:
    return [service.strip() for service in raw.split(",") if service.strip()]


def health_ok(service: str, response: httpx.Response) -> bool:
    """Interpret a /health response.

    Ollama has no health endpoint of its own: Traefik rewrites /health to
    /api/version, so the payload is {"version": ...} instead of {"status": "ok"}.
    """
    if response.status_code != 200:
        return False
    data = response.json()
    if service == "ollama":
        return "version" in data
    return data.get("status") == "ok"


def e2e_scope():
    """Services whose E2E tests may run, or None for "run all of them".

    Unset (local runs) and '*' mean the full suite; a set - even an empty one -
    restricts the run to exactly those services.
    """
    raw = os.getenv("E2E_SERVICES")
    if raw is None or raw == "*":
        return None
    return set(_split(raw))


_raw_test_services = os.getenv("TEST_SERVICES")
SERVICES = (
    list(ALL_SERVICES)
    if _raw_test_services in (None, "", "*")
    else _split(_raw_test_services)
)


def pytest_collection_modifyitems(config, items):
    """Drop the E2E tests of services that did not change in this run.

    Tests without a ``service`` marker (health checks, generic ones) always
    run; the health list itself is controlled via TEST_SERVICES.
    """
    scope = e2e_scope()
    if scope is None:
        return
    selected, deselected = [], []
    for item in items:
        marker = item.get_closest_marker("service")
        service = marker.args[0] if marker and marker.args else None
        if service is None or service in scope:
            selected.append(item)
        else:
            deselected.append(item)
    config.hook.pytest_deselected(items=deselected)
    items[:] = selected


@pytest.fixture(scope="session", autouse=True)
def wait_for_all_services():
    """
    Session-level fixture that waits for all required services to become healthy.
    Blocking until all services are ready or timeout is reached.
    """
    timeout = int(os.getenv("SERVICE_STARTUP_TIMEOUT", DEFAULT_TIMEOUT))
    poll_interval = int(os.getenv("SERVICE_POLL_INTERVAL", DEFAULT_POLL_INTERVAL))
    
    print(f"\n[Readiness] Waiting for {len(SERVICES)} services to become healthy (timeout: {timeout}s)...")
    
    start_time = time.time()
    pending_services = list(SERVICES)
    
    while pending_services:
        if time.time() - start_time > timeout:
            failed_services = []
            for service in pending_services:
                url = f"{BASE_URL}/{service}/health"
                failed_services.append(f"Service '{service}' did not become healthy within {timeout} seconds.\nHealth endpoint: {url}")
            
            error_msg = "\n\n".join(failed_services)
            pytest.exit(f"\n[Readiness] FAILED:\n{error_msg}")

        still_pending = []
        for service in pending_services:
            url = f"{BASE_URL}/{service}/health"
            try:
                # We use a short timeout for the health check itself
                response = httpx.get(url, timeout=2.0)
                if health_ok(service, response):
                    elapsed = int(time.time() - start_time)
                    print(f"[Readiness] {service} is healthy after {elapsed} seconds")
                    continue
            except Exception:
                # Ignore connection errors while waiting
                pass
            
            still_pending.append(service)
        
        pending_services = still_pending
        
        if pending_services:
            # Wait before next round of polling
            time.sleep(poll_interval)
    
    total_elapsed = int(time.time() - start_time)
    print(f"[Readiness] All services are healthy after {total_elapsed} seconds.\n")
