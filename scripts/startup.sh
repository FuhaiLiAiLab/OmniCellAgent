#!/bin/bash

# Get the project root directory (parent of scripts folder)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Conda environment name
CONDA_ENV="omnicellagent"

# Resolve direct python interpreters (more reliable than `conda run` in
# non-interactive shells where conda's PATH manipulation hasn't been initialised).
CONDA_BASE="${CONDA_BASE:-$HOME/miniconda3}"
LG_PY="$CONDA_BASE/envs/$CONDA_ENV/bin/python"
if [ ! -x "$LG_PY" ]; then
    echo "ERROR: Python interpreter not found at $LG_PY" >&2
    exit 1
fi

# Create logs directory if it doesn't exist
LOG_DIR="$PROJECT_ROOT/logs/service-logs"
mkdir -p "$LOG_DIR"

# Read Neo4j path from config (paths.yaml)
# Using Python to parse YAML and extract the neo4j_home path
NEO4J_HOME=$("$LG_PY" -c "import yaml; print(yaml.safe_load(open('$PROJECT_ROOT/configs/paths.yaml'))['external']['neo4j_home'])" 2>/dev/null)

# Fallback to default if config read fails
if [ -z "$NEO4J_HOME" ] || [ ! -d "$NEO4J_HOME" ]; then
    echo "Warning: Could not read Neo4j path from config or path does not exist"
    NEO4J_HOME="/home/hao/Applications/neo4j-community-2025.10.1"
fi

echo "Starting services from project root: $PROJECT_ROOT"
echo "Neo4j home: $NEO4J_HOME"

# Start all services
# Start Neo4j
nohup "$NEO4J_HOME/bin/neo4j" console > "$NEO4J_HOME/logs/neo4j_log.out" 2>&1 &
echo "Started Neo4j"

# Start Scientist RAG Tool (port 8000)
nohup "$LG_PY" "$PROJECT_ROOT/tools/scientist_rag_tools/scientist_tool.py" > "$LOG_DIR/scientist_tool.log" 2>&1 &
echo "Started Scientist RAG Tool"

# BioMarkerKGAgent now reads Neo4j directly.

# The omic fetch/analysis microservice, GLiNER and BioBERT services were
# removed along with the standalone NER path. The omic workflow is called
# in-process, and the LangGraph agent does entity extraction via the LLM.

# Start ngrok tunnel
nohup ngrok http --domain=agent.omni-cells.com 8050 > "$LOG_DIR/ngrok.out" 2>&1 &
echo "Started ngrok tunnel"

# Start Webapp (port 8050)
nohup "$LG_PY" "$PROJECT_ROOT/webapp/index.py" > "$LOG_DIR/webapp_index.log" 2>&1 &
echo "Started Webapp"

echo ""
echo "All services started. Check logs in: $LOG_DIR"
echo "To check running processes: ps aux | grep python" 