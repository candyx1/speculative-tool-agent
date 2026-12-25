"""First-use prewarming and post-use retention for Docker tool environments."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
PG = "postgres-client"

CHECKPOINT = ROOT / "assets/checkpoint.json.gz"
DEVELOPMENT = ROOT / "assets/development.jsonl.gz"
