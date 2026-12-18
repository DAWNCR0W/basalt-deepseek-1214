"""Time between idle generator wakeups. This is not an inference timeout."""
import os

PRIVATE = os.environ.get("BASALT_DEEPSEEK_TURN") == "1"
INTERVAL = 2.0 if PRIVATE else 10.0
