.PHONY: help up-prod up-dev down-prod down-dev up-careergraph-prod up-careergraph-dev down-careergraph-prod down-careergraph-dev local-asr local-diarization local-debug-processor prefetch-tts prefetch-ollama dev-service dev-service-stop test-e2e test-service registry dns dns-get dns-set dns-apply dns-sync dns-sync-apply dns-bulk dns-bulk-apply deploy-targets auth-list auth-unban auth-unban-all auth-sync auth-health auth-metrics auth-state auth-logs auth-restart-test

PROFILE ?= dev
ACTION ?= up

# Variablen der Einzel-Service-, Test- und DNS-Ziele (siehe `make help`).
#   SERVICE   Service-ID ohne Suffix, z. B. imageconvert, crawler, ocr
#   HOST      Ziel-Host der DNS-/Deploy-Ziele (Registry-Felder b01|b02|b03)
SERVICE ?=
HOST ?= b02
TEST_BASE_URL ?= http://localhost
# Bevorzugt die Projekt-venv (haelt httpx fuer die Hetzner-API), sonst python3.
PYTHON := $(shell test -x .venv/bin/python && echo .venv/bin/python || echo python3)

# Help target
help:
	@echo "Usage: make [target]"
	@echo ""
	@echo "Targets:"
	@echo "  up-prod       - Start services in production profile"
	@echo "  up-dev        - Start services in development profile"
	@echo "  up-kickfriends-prod - Start services in kickfriends production profile"
	@echo "  up-kickfriends-dev  - Start services in kickfriends development profile"
	@echo "  up-careergraph-prod - Start CareerGraph services (ocr, ocr-worker, resume) in production"
	@echo "  up-careergraph-dev  - Start CareerGraph services (ocr-dev, ocr-worker-dev, resume-dev) for development"
	@echo "  local-asr           - Run ASR service locally (GPU endpoint /v1/asr/gpu, port 8100)"
	@echo "  local-diarization   - Run diarization service locally (/v1/diarize, port 8101)"
	@echo "  local-debug-processor - Run debug-processor service locally (/v1/transcript, port 8102)"
	@echo "  down-prod     - Stop services in production profile"
	@echo "  down-dev      - Stop services in development profile"
	@echo "  down-kickfriends-prod - Stop services in kickfriends production profile"
	@echo "  down-kickfriends-dev  - Stop services in kickfriends development profile"
	@echo "  down-careergraph-prod - Stop CareerGraph production services"
	@echo "  down-careergraph-dev  - Stop CareerGraph development services"
	@echo "  prefetch-tts      - Download XTTS v2 into the hf_cache volume (TTS_MODEL_ROOT), PROFILE=prod|dev"
	@echo "  prefetch-ollama   - Download qwen2.5:3b + nomic-embed-text into ollama_models, PROFILE=prod|dev"
	@echo ""
	@echo "Einzelner Dev-Service (Traefik-Dev + ein Dienst, ohne den ganzen Stack):"
	@echo "  make dev-service SERVICE=imageconvert   - bauen und unter /<SERVICE> starten"
	@echo "  make dev-service-stop SERVICE=imageconvert - nur diesen Dienst wieder entfernen"
	@echo ""
	@echo "Tests (dev-Stack muss laufen, siehe make up-dev):"
	@echo "  make test-e2e                          - komplette E2E-Suite gegen TEST_BASE_URL"
	@echo "  make test-service SERVICE=imageconvert - Health + E2E-Tests nur eines Services"
	@echo ""
	@echo "Service-Registry & Hetzner-DNS (siehe docs/hetzner-dns.md):"
	@echo "  make registry                          - Registry-Ansicht (ohne API/Token)"
	@echo "  make deploy-targets HOST=b02           - Compose-Services eines Hosts"
	@echo "  make dns                               - alle Service-CNAMEs anzeigen"
	@echo "  make dns-get SERVICE=imageconvert      - einen CNAME abfragen"
	@echo "  make dns-set SERVICE=imageconvert HOST=b02   - CNAME planen (Dry-Run)"
	@echo "  make dns-apply SERVICE=imageconvert HOST=b02 - CNAME schreiben"
	@echo "  make dns-sync / dns-sync-apply         - Zone an Registry-Verteilung angleichen"
	@echo "  make dns-bulk HOST=b02 / dns-bulk-apply HOST=b02 - alle CNAMEs eines Hosts"
	@echo ""
	@echo "apikey-auth (forwardauthservice, nur auf dem Host, siehe forwardauthservice-README):"
	@echo "  make auth-list                          - aktive Fails/Blocks/Bans anzeigen"
	@echo "  make auth-unban IP=1.2.3.4              - eine IP komplett entsperren"
	@echo "  make auth-unban-all CONFIRM=1           - ALLE Eintraege entfernen"
	@echo "  make auth-sync                          - sofortigen Peer-Sync anstossen"
	@echo "  make auth-health                        - auth-/health und api-/health pruefen"
	@echo "  make auth-metrics                       - Prometheus-Metriken der API"
	@echo "  make auth-state                         - rohe State-Datei (pretty JSON)"
	@echo "  make auth-logs                          - Live-Logs des Auth-Servers"
	@echo "  make auth-restart-test                  - Neustart-Test (Bans muessen bleiben)"
	@echo ""
	@echo "Or use: make compose PROFILE=<prod|dev|kickfriends-prod|kickfriends-dev|careergraph-prod|careergraph-dev> ACTION=<up|down>"

# Generic compose target
compose:
	@if [ "$(PROFILE)" != "prod" ] && [ "$(PROFILE)" != "dev" ] && [ "$(PROFILE)" != "kickfriends-prod" ] && [ "$(PROFILE)" != "kickfriends-dev" ] && [ "$(PROFILE)" != "careergraph-prod" ] && [ "$(PROFILE)" != "careergraph-dev" ]; then \
		echo "Error: Invalid profile. Use 'prod', 'dev', 'kickfriends-prod', 'kickfriends-dev', 'careergraph-prod' or 'careergraph-dev'."; \
		exit 1; \
	fi
	@if [ "$(ACTION)" != "up" ] && [ "$(ACTION)" != "down" ]; then \
		echo "Error: Invalid action. Use 'up' or 'down'."; \
		exit 1; \
	fi
	@if [ "$(ACTION)" = "up" ]; then \
		if [ "$(PROFILE)" = "prod" ]; then \
			docker compose --profile $(PROFILE) up -d --scale barcode=2 --scale metadata=2 --scale ocrpdf=$${OCRPDF_REPLICAS:-2}; \
		else \
			docker compose --profile $(PROFILE) up -d; \
		fi \
	else \
		docker compose --profile $(PROFILE) down; \
	fi

# ---------------------------------------------------------------------------
# Lokale Dev-Server (ohne Docker, damit Python die Apple-GPU nutzen kann)
# In eigenen Terminals starten; Ports kollidieren nicht mit Traefik (80/443).
# ---------------------------------------------------------------------------

local-asr:
	cd asr-service && ASR_JOBS_DIR=/tmp/asr-jobs ../.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8100

local-diarization:
	cd diarization-service && DIAR_JOBS_DIR=/tmp/diar-jobs HF_TOKEN="$$(grep '^HF_TOKEN=' ../.env | cut -d= -f2-)" ../.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8101

local-debug-processor:
	cd processor-service && ../.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8102

# Convenience targets
up-prod:
	$(MAKE) compose PROFILE=prod ACTION=up

up-dev:
	docker network inspect dev-shared-network >/dev/null 2>&1 || docker network create dev-shared-network
	$(MAKE) compose PROFILE=dev ACTION=up

down-prod:
	$(MAKE) compose PROFILE=prod ACTION=down

down-dev:
	$(MAKE) compose PROFILE=dev ACTION=down

up-kickfriends-prod:
	$(MAKE) compose PROFILE=kickfriends-prod ACTION=up

down-kickfriends-prod:
	$(MAKE) compose PROFILE=kickfriends-prod ACTION=down

up-kickfriends-dev:
	docker network inspect dev-shared-network >/dev/null 2>&1 || docker network create dev-shared-network
	$(MAKE) compose PROFILE=kickfriends-dev ACTION=up

down-kickfriends-dev:
	$(MAKE) compose PROFILE=kickfriends-dev ACTION=down

up-careergraph-prod:
	$(MAKE) compose PROFILE=careergraph-prod ACTION=up

down-careergraph-prod:
	$(MAKE) compose PROFILE=careergraph-prod ACTION=down

up-careergraph-dev:
	docker network inspect dev-shared-network >/dev/null 2>&1 || docker network create dev-shared-network
	$(MAKE) compose PROFILE=careergraph-dev ACTION=up

down-careergraph-dev:
	$(MAKE) compose PROFILE=careergraph-dev ACTION=down

# ---------------------------------------------------------------------------
# XTTS-v2-Modell in die hf_cache-Volume laden (entspricht TTS_MODEL_ROOT).
# Einmalig pro Host nötig, wenn die Volume neu ist – sonst startet der
# TTS-Service ohne Modell (/health: ready:false, /v1/tts: 503) und lädt das
# Modell erst beim nächsten Start über die Repository-Strategie selbst nach.
#   make prefetch-tts PROFILE=prod   (Deployment-Host, ghcr-Image)
#   make prefetch-tts PROFILE=dev    (lokal; tts-dev-Image muss gebaut sein)
# Lädt ca. 2 GB von huggingface.co (coqui/XTTS-v2, öffentlich, kein Token).
# ---------------------------------------------------------------------------
prefetch-tts:
	@if [ "$(PROFILE)" != "prod" ] && [ "$(PROFILE)" != "dev" ]; then \
		echo "Error: Invalid profile. Use PROFILE=prod or PROFILE=dev."; \
		exit 1; \
	fi
	@SERVICE="tts"; if [ "$(PROFILE)" = "dev" ]; then SERVICE="tts-dev"; fi; \
	docker compose --profile $(PROFILE) run --rm -T --no-deps $$SERVICE \
		python -c "from huggingface_hub import snapshot_download; print(snapshot_download('coqui/XTTS-v2'))"

# ---------------------------------------------------------------------------
# Ollama-Modelle in die ollama_models-Volume laden (einmalig pro Host).
#   make prefetch-ollama PROFILE=prod   (Deployment-Host b03, Image aus Docker Hub)
#   make prefetch-ollama PROFILE=dev    (lokal, ollama-dev)
# Laedt qwen2.5:3b (~2 GB) und nomic-embed-text (~270 MB) von registry.ollama.ai.
# Die Namen entsprechen .env.example (OLLAMA_CHAT_MODEL / OLLAMA_EMBEDDINGS_MODEL)
# und sind ueber diese Variablen ueberschreibbar.
# ---------------------------------------------------------------------------
OLLAMA_CHAT_MODEL ?= qwen2.5:3b
OLLAMA_EMBEDDINGS_MODEL ?= nomic-embed-text

prefetch-ollama:
	@if [ "$(PROFILE)" != "prod" ] && [ "$(PROFILE)" != "dev" ]; then \
		echo "Error: Invalid profile. Use PROFILE=prod or PROFILE=dev."; \
		exit 1; \
	fi
	@SERVICE="ollama"; if [ "$(PROFILE)" = "dev" ]; then SERVICE="ollama-dev"; fi; \
	for MODEL in $(OLLAMA_CHAT_MODEL) $(OLLAMA_EMBEDDINGS_MODEL); do \
		echo "--- Pulling $$MODEL into $$SERVICE"; \
		docker compose --profile $(PROFILE) run --rm -T --no-deps $$SERVICE pull $$MODEL || exit 1; \
	done

# ---------------------------------------------------------------------------
# Einzelnen Dev-Service hochfahren
# Traefik-Dev + ein Dienst statt des kompletten Stacks – schnell zum Pruefen
# eines einzelnen Services (Pfad-Routing http://localhost/<SERVICE>/...).
#   make dev-service SERVICE=imageconvert
#   make dev-service-stop SERVICE=imageconvert
# ---------------------------------------------------------------------------
dev-service:
	@test -n "$(SERVICE)" || { echo "SERVICE fehlt - Aufruf: make dev-service SERVICE=imageconvert"; exit 1; }
	@docker network inspect dev-shared-network >/dev/null 2>&1 || docker network create dev-shared-network
	docker compose --profile dev build $(SERVICE)-dev
	docker compose --profile dev up -d traefik-dev $(SERVICE)-dev
	@echo "Bereit: http://localhost/$(SERVICE)/health"

dev-service-stop:
	@test -n "$(SERVICE)" || { echo "SERVICE fehlt - Aufruf: make dev-service-stop SERVICE=imageconvert"; exit 1; }
	docker compose --profile dev rm -sf $(SERVICE)-dev

# ---------------------------------------------------------------------------
# Tests (siehe docs/testing.md)
#   make test-e2e                       komplette Suite
#   make test-service SERVICE=imageconvert   nur ein Service
# Der dev-Stack muss laufen (make up-dev bzw. make dev-service).
# ---------------------------------------------------------------------------
test-e2e:
	TEST_BASE_URL=$(TEST_BASE_URL) $(PYTHON) -m pytest tests/ -q

test-service:
	@test -n "$(SERVICE)" || { echo "SERVICE fehlt - Aufruf: make test-service SERVICE=imageconvert"; exit 1; }
	TEST_SERVICES=$(SERVICE) TEST_BASE_URL=$(TEST_BASE_URL) $(PYTHON) -m pytest tests/ \
		-k "$(SERVICE) or $(subst -,_,$(SERVICE))" -q

# ---------------------------------------------------------------------------
# Service-Registry & Hetzner-DNS (siehe docs/hetzner-dns.md)
# Die Ziele laden die .env (HETZNER_API_TOKEN & Co.) automatisch in die
# Prozess-Umgebung und melden einen fehlenden Token mit Hinweis statt mit
# einem Traceback. Schreib-Ziele heissen *-apply; alles andere ist Dry-Run.
#   make dns-bulk-apply HOST=b02
#   make dns-apply SERVICE=imageconvert HOST=b02
# ---------------------------------------------------------------------------
# Die .env wird nur geladen, solange der Token nicht schon in der Shell
# steht – ein exportierter HETZNER_API_TOKEN hat also Vorrang vor .env.
LOAD_ENV := if [ -z "$$HETZNER_API_TOKEN" ] && [ -f .env ]; then set -a; . ./.env; set +a; fi;
REQUIRE_TOKEN := if [ -z "$$HETZNER_API_TOKEN" ]; then \
	echo "HETZNER_API_TOKEN fehlt - bitte in .env eintragen (docs/hetzner-dns.md, Abschnitt 2)."; \
	exit 1; fi;

registry:
	@$(PYTHON) -m tools.hetzner_dns services

deploy-targets:
	@$(PYTHON) tools/deploy_targets.py $(HOST)

dns:
	@$(LOAD_ENV) $(REQUIRE_TOKEN) $(PYTHON) -m tools.hetzner_dns list $(DNS_ARGS)

dns-get:
	@test -n "$(SERVICE)" || { echo "SERVICE fehlt - Aufruf: make dns-get SERVICE=imageconvert"; exit 1; }
	@$(LOAD_ENV) $(REQUIRE_TOKEN) $(PYTHON) -m tools.hetzner_dns get $(SERVICE)

dns-set:
	@test -n "$(SERVICE)" || { echo "SERVICE fehlt - Aufruf: make dns-set SERVICE=imageconvert HOST=b02"; exit 1; }
	@test -n "$(HOST)" || { echo "HOST fehlt - Aufruf: make dns-set SERVICE=imageconvert HOST=b02"; exit 1; }
	@$(LOAD_ENV) $(REQUIRE_TOKEN) $(PYTHON) -m tools.hetzner_dns set $(SERVICE) $(HOST)

dns-apply:
	@test -n "$(SERVICE)" || { echo "SERVICE fehlt - Aufruf: make dns-apply SERVICE=imageconvert HOST=b02"; exit 1; }
	@test -n "$(HOST)" || { echo "HOST fehlt - Aufruf: make dns-apply SERVICE=imageconvert HOST=b02"; exit 1; }
	@$(LOAD_ENV) $(REQUIRE_TOKEN) $(PYTHON) -m tools.hetzner_dns set $(SERVICE) $(HOST) --apply

dns-sync:
	@$(LOAD_ENV) $(REQUIRE_TOKEN) $(PYTHON) -m tools.hetzner_dns sync

dns-sync-apply:
	@$(LOAD_ENV) $(REQUIRE_TOKEN) $(PYTHON) -m tools.hetzner_dns sync --apply

dns-bulk:
	@test -n "$(HOST)" || { echo "HOST fehlt - Aufruf: make dns-bulk HOST=b02"; exit 1; }
	@$(LOAD_ENV) $(REQUIRE_TOKEN) $(PYTHON) -m tools.hetzner_dns bulk --host $(HOST)

dns-bulk-apply:
	@test -n "$(HOST)" || { echo "HOST fehlt - Aufruf: make dns-bulk-apply HOST=b02"; exit 1; }
	@$(LOAD_ENV) $(REQUIRE_TOKEN) $(PYTHON) -m tools.hetzner_dns bulk --host $(HOST) --apply

# ---------------------------------------------------------------------------
# apikey-auth (forwardauthservice) am Host bedienen.
# Die Ziele sprechen `docker compose exec <service>` an – der Service-Name
# ist vom Compose-Projektnamen (commybisterapiservices-…) entkoppelt und
# muss nicht ausgeschrieben werden. Im Checkout ausfuehren.
#   make auth-list
#   make auth-unban IP=195.178.110.15
#   make auth-restart-test
# Mit anderer Env-Datei bzw. anderem Compose-Aufruf:
#   make auth-list ENV_FILE=/pfad/zu/env.apiservices
#   make auth-list AUTH_COMPOSE="docker compose -f docker-compose.yml"
# ---------------------------------------------------------------------------
# Auf den Runnern liegt die Host-Env-Datei (env.apiservices) ausserhalb des
# Checkouts. Ist sie vorhanden, wird sie fuer compose geladen – sonst
# erscheinen beim exec die WARN-Zeilen "variable is not set" (harmlos: die
# Werte stecken bereits im laufenden Container).
ENV_FILE    ?= /home/theuser/__dotenv__/env.apiservices
ENV_FLAG    := $(if $(wildcard $(ENV_FILE)),--env-file $(ENV_FILE),)
AUTH_COMPOSE ?= docker compose $(ENV_FLAG)
AUTH_SERVICE  ?= apikey-auth
AUTH_API_SVC  ?= apikey-auth-api
AUTH_PORT     ?= 8000
AUTH_API_PORT ?= 8001

auth-list:
	@$(AUTH_COMPOSE) exec -T $(AUTH_SERVICE) node unban.js --list

auth-unban:
	@test -n "$(IP)" || { echo "IP fehlt - Aufruf: make auth-unban IP=195.178.110.15"; exit 1; }
	@$(AUTH_COMPOSE) exec -T $(AUTH_SERVICE) node unban.js $(IP)

auth-unban-all:
	@test "$(CONFIRM)" = "1" || { echo "Abbruch ohne CONFIRM=1 (leert ALLE Eintraege): make auth-unban-all CONFIRM=1"; exit 1; }
	@$(AUTH_COMPOSE) exec -T $(AUTH_SERVICE) node unban.js --all

auth-sync:
	@$(AUTH_COMPOSE) exec -T $(AUTH_SERVICE) node unban.js --sync

# Beide Prozesse laufen in getrennten Containern – jeder wird auf seinem
# eigenen Loopback-Port geprueft (127.0.0.1:8001 existiert im Auth-Container NICHT).
auth-health:
	@$(AUTH_COMPOSE) exec -T $(AUTH_SERVICE) node -e "fetch('http://127.0.0.1:$(AUTH_PORT)/health').then(r=>r.text()).then(t=>console.log('auth -> 200 '+t)).catch(e=>{console.error('auth UNREACHABLE: '+e.message);process.exit(1)})"
	@$(AUTH_COMPOSE) exec -T $(AUTH_API_SVC) node -e "fetch('http://127.0.0.1:$(AUTH_API_PORT)/health').then(r=>r.text()).then(t=>console.log('api  -> 200 '+t)).catch(e=>{console.error('api UNREACHABLE: '+e.message);process.exit(1)})"

auth-metrics:
	@$(AUTH_COMPOSE) exec -T $(AUTH_API_SVC) node -e "fetch('http://127.0.0.1:$(AUTH_API_PORT)/metrics').then(r=>r.text()).then(t=>process.stdout.write(t)).catch(e=>{console.error('metrics: '+e.message);process.exit(1)})"

auth-state:
	@$(AUTH_COMPOSE) exec -T $(AUTH_SERVICE) node unban.js --state

auth-logs:
	@$(AUTH_COMPOSE) logs --tail 100 -f $(AUTH_SERVICE)

# Persistenz-Test: die Bans muessen den Neustart ueberleben.
auth-restart-test:
	@echo "--- Bans VOR dem Restart:"; $(AUTH_COMPOSE) exec -T $(AUTH_SERVICE) node unban.js --list
	@$(AUTH_COMPOSE) restart $(AUTH_SERVICE)
	@sleep 2
	@echo "--- Bans NACH dem Restart (muessen identisch sein):"; $(AUTH_COMPOSE) exec -T $(AUTH_SERVICE) node unban.js --list
