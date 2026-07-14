import os
from dotenv import load_dotenv

load_dotenv()

DB_PATH = os.environ.get("TRADER_DB_PATH", "trader.db")
CHECKPOINT_PATH = os.environ.get("TRADER_CHECKPOINT_PATH", "checkpoints.db")
