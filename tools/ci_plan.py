#!/usr/bin/env python3
"""Plan CI image builds and the test scope (stdlib only).

The Integration-Tests workflow must provide the complete dev image set on
one runner. Instead of building every image from scratch on every run, this
tool decides per distinct image:

* the build context changed in this PR/push -> the image must be built
  (one job per image, pushed to GHCR with tag ``ci-<sha>``),
* everything else -> pull ``ghcr.io/<owner>/<name>:latest`` (built on main).

On top of that the *test scope* is derived, so that a change in one service
does not run the whole E2E suite:

* every dev service is started and health checked (as before), except the
  ones marked ``excluded`` in ``tools/service_registry.json`` (in development,
  untested – they only consume memory on the CI runner),
* the E2E tests of a service are only run when that service (or a global
  trigger) changed; ``E2E_SERVICES=*`` means "run everything",
* docs-only changes (``*.md``, ``_bruno/``, ``_huggingface/``, ``docs/``)
  skip both builds and tests,
* ``push`` to main, ``workflow_dispatch``, global triggers and changes under
  ``tests/``/``gateway/`` force the full suite.

Input is the JSON of
``docker compose --profile dev --profile build --profile builder config
--format json`` plus the changed file list and the event name. Output goes
to ``$GITHUB_OUTPUT`` (``matrix=``, ``images=``, ``has_builds=``,
``skip_tests=``, ``full_tests=``, ``e2e_services=``, ``start_services=``)
when that file is set, plus a human-readable summary on stdout.

The dev image tag (``<name>:local``) and the GHCR image
(``ghcr.io/<owner>/<name>:latest``, built by the ``*-image-builder``
services) are matched by their base name.
"""

import argparse
import json
import os
import re
import sys

# Changes in these files affect every image or the planning itself.
GLOBAL_TRIGGERS = (
    "docker-compose.yml",
    "docker-compose.ci.yml",
    ".github/workflows/ci.yml",
    "tools/ci_plan.py",
)
# These do not change any image, but the test setup as a whole -> the full
# integration suite runs instead of the per-service scope.
FULL_TEST_TRIGGERS = (
    "tests/",
    "pytest.ini",
    "gateway/",
)

# Files that never influence a build or a test result: docs, the Bruno
# collections, local experiments. They are dropped before planning so that a
# README edit inside a service context does not rebuild that image.
NON_CODE_FILES = (
    "AGENTS.md",
    "LICENSE",
    ".gitignore",
    ".github/actionlint.yaml",
)
NON_CODE_PREFIXES = (
    "docs/",
    "_bruno/",
    "_huggingface/",
)

# dev service name -> traefik route, e.g. ``PathPrefix(`/ocr`)`` -> ``ocr``.
PATH_PREFIX_RE = re.compile(r"PathPrefix\(`([^`]+)`\)")


def base_name(image: str) -> str:
    """'ghcr.io/chbister/emotion:latest' -> 'emotion', 'emotion:local' -> 'emotion'."""
    name = image.rsplit("/", 1)[-1]
    return name.rsplit(":", 1)[0] if ":" in name else name


def ghcr_repo(image: str) -> str:
    """'ghcr.io/chbister/emotion:latest' -> 'ghcr.io/chbister/emotion'."""
    name = image.rsplit("/", 1)[-1]
    return image.rsplit(":", 1)[0] if ":" in name else image


def is_non_code(path: str) -> bool:
    if path in NON_CODE_FILES:
        return True
    if path.startswith(NON_CODE_PREFIXES):
        return True
    return path.endswith(".md")


def svc_labels(svc: dict) -> dict:
    """compose JSON emits labels as a dict (older versions: list of k=v)."""
    labels = svc.get("labels") or {}
    if isinstance(labels, dict):
        return labels
    out = {}
    for entry in labels:
        key, _, value = entry.partition("=")
        out[key] = value
    return out


def routes_of(svc: dict) -> set:
    """All ``PathPrefix(`/x`)`` routes a dev service registers."""
    routes = set()
    for key, value in svc_labels(svc).items():
        if not key.endswith(".rule"):
            continue
        match = PATH_PREFIX_RE.search(value)
        if match:
            route = match.group(1).strip("/")
            if route:
                routes.add(route)
    return routes


def build_context(svc: dict, root: str) -> str | None:
    """Build context relative to the project root ('' when the service has none)."""
    build = svc.get("build")
    if build is None:
        return None
    context = build.get("context") if isinstance(build, dict) else build
    return os.path.relpath(context, root).replace(os.sep, "/")


def image_key(svc: dict, root: str) -> str:
    """Identity of a dev service for change detection.

    Services without their own build definition (``emotion-dev``,
    ``ocr-worker-dev``, ...) reuse the image of a built service, so they are
    matched via the image base name.
    """
    context = build_context(svc, root)
    if context is not None:
        return context
    image = svc.get("image") or ""
    return f"image:{base_name(image)}" if image else "image:"


def registry_excluded(root: str) -> set:
    """IDs from the ``excluded`` list of ``tools/service_registry.json``.

    These services are in development or not wired ("in Entwicklung"). They
    are neither health checked nor covered by E2E tests, so the CI integration
    run does not start them at all – ``llm-dev`` alone loads a multi-GB model
    at startup and pushed the GitHub runner into OOM (Exit 137) when it was
    started alongside the full dev set.
    """
    path = os.path.join(root, "tools", "service_registry.json")
    try:
        with open(path, encoding="utf-8") as fh:
            registry = json.load(fh)
    except (OSError, ValueError):
        return set()
    return {entry["id"] for entry in registry.get("excluded", []) if entry.get("id")}


def plan(compose: dict, changed: list, event: str, root: str) -> dict:
    services = compose.get("services", {})

    # Docs and experiments never justify a build or a test run.
    pruned = [f for f in changed if not is_non_code(f)]
    # Only non-code files changed -> nothing to build, nothing to test.
    skip_tests = bool(changed) and not pruned and event != "workflow_dispatch"

    full_tests = (
        event in ("push", "workflow_dispatch")
        or any(f in GLOBAL_TRIGGERS for f in pruned)
        or any(f.startswith(FULL_TEST_TRIGGERS) for f in pruned)
    )

    # Every dev service is started and health checked; only the E2E tests
    # are scoped (see the module docstring). Services marked ``excluded`` in
    # tools/service_registry.json are not started at all (see
    # registry_excluded): they are untested and only consume memory.
    excluded = registry_excluded(root)

    def is_started(name: str, svc: dict) -> bool:
        if "dev" not in (svc.get("profiles") or []):
            return False
        base = name[:-len("-dev")] if name.endswith("-dev") else name
        return base not in excluded

    dev_services = {
        name: svc for name, svc in services.items()
        if is_started(name, svc)
    }
    start_services = sorted(dev_services) if not skip_tests else []
    routes_by_service = {n: routes_of(svc) for n, svc in dev_services.items()}

    # GHCR repository per image base name (from the *-image-builder services).
    ghcr_by_name = {}
    for svc in services.values():
        image = svc.get("image") or ""
        if image.startswith("ghcr.io/"):
            ghcr_by_name[base_name(image)] = ghcr_repo(image)

    # Distinct dev images: group services with a build config by image tag.
    groups = {}
    for name, svc in services.items():
        profiles = svc.get("profiles") or []
        build = svc.get("build")
        if build is None or "dev" not in profiles:
            continue
        tag = svc.get("image") or name
        group = groups.setdefault(tag, {"services": [], "build": build})
        group["services"].append(name)

    build_all = event == "workflow_dispatch" or any(
        f in GLOBAL_TRIGGERS for f in pruned
    )

    matrix, images = [], []
    changed_keys, changed_tags = set(), set()
    for tag, group in sorted(groups.items()):
        name = base_name(tag)
        ghcr = ghcr_by_name.get(name)
        if ghcr is None:
            sys.exit(f"error: no GHCR image for dev tag {tag!r} "
                     f"(missing {name}-image-builder?)")
        build = group["build"]
        rel_context = build_context(services[group["services"][0]], root) or ""
        # compose resolves build.dockerfile relative to the build context
        # (or absolute); the build job needs it relative to the project root.
        context = build.get("context") if isinstance(build, dict) else build
        df = build.get("dockerfile") if isinstance(build, dict) else None
        if df is None:
            dockerfile = f"{rel_context}/Dockerfile"
        elif os.path.isabs(df):
            dockerfile = os.path.relpath(df, root).replace(os.sep, "/")
        else:
            dockerfile = f"{rel_context}/{df}"
        target = (build.get("target") if isinstance(build, dict) else None) or ""

        if build_all:
            reason = f"Global trigger (event: {event} or shared/CI file changed)"
        elif any(f == rel_context or f.startswith(rel_context + "/") for f in pruned):
            reason = f"Changes detected in service context: {rel_context}"
        else:
            reason = ""

        if reason:
            changed_keys.add(rel_context)
            changed_tags.add(tag)

        images.append({
            "name": name,
            "ghcr": ghcr,
            "changed": bool(reason),
            "primary_service": group["services"][0],
            "dev_services": group["services"],
        })
        if reason:
            matrix.append({
                "name": name,
                "ghcr": ghcr,
                "primary_service": group["services"][0],
                "services": ", ".join(group["services"]),
                "rel_context": rel_context,
                "dockerfile": dockerfile,
                "target": target,
                "reason": reason,
            })

    # E2E scope: routes of the changed contexts (empty when the full suite
    # runs; '*' is understood by tests/conftest.py as "run everything").
    e2e_services = set()
    if not full_tests and not skip_tests:
        changed_bases = {base_name(tag) for tag in changed_tags}
        for svc_name, svc in dev_services.items():
            key = image_key(svc, root)
            if key in changed_keys or (
                key.startswith("image:") and key[6:] in changed_bases
            ):
                e2e_services |= routes_by_service[svc_name]

    start_set = set(start_services)
    pull_images = [
        img for img in images
        if any(svc in start_set for svc in img["dev_services"])
    ]

    return {
        "matrix": matrix,
        "images": pull_images,
        "start_services": start_services,
        "e2e_services": sorted(e2e_services),
        "skip_tests": skip_tests,
        "full_tests": full_tests,
        "all_images": images,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compose-json",
                        help="output of 'docker compose config --format json' "
                             "(default: stdin)")
    parser.add_argument("--changed-files-json", required=True,
                        help='JSON array of changed file paths, e.g. ["a/b.py"]')
    parser.add_argument("--event", default="pull_request")
    parser.add_argument("--root", default=os.getcwd(),
                        help="project root for relative paths (default: cwd)")
    args = parser.parse_args()

    if args.compose_json:
        with open(args.compose_json) as fh:
            compose = json.load(fh)
    else:
        compose = json.load(sys.stdin)
    changed = json.loads(args.changed_files_json)

    result = plan(compose, changed, args.event, args.root)
    matrix = result["matrix"]
    images = result["all_images"]
    e2e = result["e2e_services"]

    if result["skip_tests"]:
        print("Only non-code files changed -> no builds, no tests.")
    else:
        print(f"Changed files: {len(changed)}")
        for entry in images:
            state = "BUILD  " if entry["changed"] else "pull   "
            print(f"  {state} {entry['name']:20s} ({entry['ghcr']})")
        print(f"Builds: {len(matrix)} of {len(images)} images")
        if result["full_tests"]:
            print("Tests:  full suite")
        else:
            print(f"Tests:  E2E scope {', '.join(e2e) or '(none)'} - "
                  f"{len(result['start_services'])} services started (health checked)")

    output = os.environ.get("GITHUB_OUTPUT")
    if output:
        with open(output, "a") as fh:
            fh.write(f"matrix={json.dumps({'include': matrix}, separators=(',', ':'))}\n")
            fh.write(f"images={json.dumps(result['images'], separators=(',', ':'))}\n")
            fh.write(f"has_builds={'true' if matrix else 'false'}\n")
            fh.write(f"skip_tests={'true' if result['skip_tests'] else 'false'}\n")
            fh.write(f"full_tests={'true' if result['full_tests'] else 'false'}\n")
            # '*' = run every E2E test (full suite), so the workflow can
            # always hand the value to tests/conftest.py.
            fh.write("e2e_services=" + (
                "*" if result["full_tests"] or result["skip_tests"]
                else ",".join(e2e)) + "\n")
            fh.write(f"start_services={','.join(result['start_services'])}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
