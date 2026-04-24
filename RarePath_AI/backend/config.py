"""
Configuration for RarePath AI
"""

import os
from dotenv import load_dotenv

load_dotenv()

# API Endpoints
ORPHANET_API_URL = "http://www.orphadata.org/data"
UNIPROT_API_URL = "https://rest.uniprot.org/uniprotkb"
DRUGBANK_API_URL = "https://api.drugbankplus.com"

# Neo4j Configuration
NEO4J_URI = os.getenv("NEO4J_URI", "neo4j://127.0.0.1:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "somdui007")

# Flask Configuration
FLASK_HOST = os.getenv("FLASK_HOST", "0.0.0.0")
FLASK_PORT = int(os.getenv("FLASK_PORT", 5000))
FLASK_DEBUG = os.getenv("FLASK_DEBUG", False)

# Data Configuration
DATA_DIR = os.path.join(os.path.dirname(__file__), "../data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")

# Target Disease
TARGET_DISEASE = "ORPHA:848"  # Thalassemia
TARGET_DISEASE_NAME = "Thalassemia"

# Model Configuration
MODEL_TYPE = "GCN"  # GCN, GAT, GraphSAGE
EMBEDDING_DIM = 64
NUM_EPOCHS = 100
LEARNING_RATE = 0.001
BATCH_SIZE = 32

# Logging
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FILE = os.path.join(os.path.dirname(__file__), "../logs/app.log")

# Create necessary directories
os.makedirs(RAW_DATA_DIR, exist_ok=True)
os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
