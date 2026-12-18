"""Central configuration. Every value can be overridden with an environment variable."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "localhost:9092")
TOPIC_CLICKS = os.getenv("TOPIC_CLICKS", "clicks")
TOPIC_SCORED = os.getenv("TOPIC_SCORED", "scored-clicks")

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
BLOCKLIST_KEY = os.getenv("BLOCKLIST_KEY", "blocklist:ip")
HEAVY_HITTERS_KEY = "heavy_hitters"

PG_DSN = os.getenv("PG_DSN", "postgresql://fraud:fraud@localhost:5433/fraudlens")
PG_READONLY_DSN = os.getenv(
    "PG_READONLY_DSN", "postgresql://fraud_reader:reader@localhost:5433/fraudlens"
)

MODELS_DIR = Path(os.getenv("MODELS_DIR", ROOT / "models"))
# The Spark container (Python 3.10) trains its own copy, because scikit-learn pickles
# are not portable across Python/scikit-learn versions.
IFOREST_FILE = os.getenv("IFOREST_FILE", "iforest.joblib")
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))

# Risk engine weights (must sum to 1)
W_ML = float(os.getenv("W_ML", 0.5))
W_ANOMALY = float(os.getenv("W_ANOMALY", 0.3))
W_GRAPH = float(os.getenv("W_GRAPH", 0.2))
HIGH_RISK = float(os.getenv("HIGH_RISK", 0.7))
MEDIUM_RISK = float(os.getenv("MEDIUM_RISK", 0.4))
MIN_EVENTS_TO_BLOCK = int(os.getenv("MIN_EVENTS_TO_BLOCK", 20))

# Windows
WINDOW_MINUTES = 5
SLIDE_MINUTES = 1

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1")
