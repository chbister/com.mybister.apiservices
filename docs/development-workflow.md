# Development Workflow

This document describes the branching strategy, pull request workflow, and automated pipeline for the API Services repository.

## 1. Branching Strategy

The repository follows a **Feature Branch Workflow** with a protected `main` branch.

### Main Branch (`main`)
- Represents the production-ready state of the platform.
- **Direct pushes are prohibited.**
- All changes must be merged via Pull Requests.
- Pushes to `main` (via PR merge) trigger the production Build and Deploy pipelines.

### Feature Branches (`feature/*`, `fix/*`, `refactor/*`)
- Developers create short-lived branches for new features or bug fixes.
- Changes are developed and tested locally before opening a Pull Request.

## 2. Pull Request Workflow

1.  **Create a branch:**
    ```bash
    git checkout -b feature/your-feature-name
    ```
2.  **Develop and test locally:**
    Follow the instructions in `docs/testing.md`.
3.  **Push and open a PR:**
    Push your branch to GitHub and open a Pull Request against `main`.
4.  **Automated CI:**
    The `CI` workflow triggers automatically on the PR. It builds the services and runs all integration tests.
5.  **Review and Merge:**
    Once CI passes and the code is reviewed, it can be merged into `main`.

## 3. Automated Pipeline (Promotion Path)

The platform uses a sequential pipeline to ensure safety:

1.  **CI (Integration Tests):**
    - Runs on every PR and push to `main`.
    - Validates service health and API behavior.
2.  **Build (Production Images):**
    - Triggers only after **CI succeeds on the `main` branch**.
    - Builds production-optimized Docker images.
    - Pushes images to GHCR with SHA and `latest` tags.
3.  **Deploy (Production):**
    - Triggers only after **Build succeeds on the `main` branch**.
    - Deploys the latest images to the production environment.

## 4. Branch Protection Rules

To maintain stability, the following rules are enforced on the `main` branch:

- **Require a pull request before merging:** Direct pushes are blocked.
- **Require status checks to pass before merging:** The `Integration Tests` job must succeed.
- **Require branches to be up to date before merging:** Ensures the feature branch is tested against the current `main`.
- **Block force pushes:** Prevents history overwrites.
- **Block branch deletion:** Prevents accidental loss of the `main` branch.

## 5. Renovate Integration

Renovate is configured to automatically create Pull Requests for dependency updates.
- **Patch updates:** Automatically merged if CI passes.
- **Minor/Major updates:** Require manual review or approval via the Dependency Dashboard.
