# Project Structure - RarePath AI

```
RarePath_AI/
│
├── backend/                          # Python backend services
│   ├── __init__.py                  # Package initialization
│   ├── config.py                    # Configuration management
│   ├── fetch_data.py                # Data fetching (Orphanet, UniProt, DrugBank)
│   ├── knowledge_graph.py           # Neo4j Knowledge Graph builder
│   ├── gnn_model.py                 # PyTorch Geometric GNN model
│   ├── app.py                       # Flask REST API
│   ├── test_fetch_data.py          # Unit tests for data fetching
│   └── utils.py                     # Utility functions (TBD)
│
├── data/                            # Data directory
│   ├── raw/                        # Raw data from APIs
│   │   ├── thalassemia_orphanet.json
│   │   └── ...
│   ├── processed/                  # Cleaned and processed data
│   │   ├── graph_data.json
│   │   └── ...
│   └── cache/                      # Cached results
│
├── models/                          # ML models and checkpoints
│   ├── checkpoints/                # Saved model weights
│   │   └── gnn_model_v1.pth
│   └── evaluation_metrics.json
│
├── frontend/                        # React dashboard (TBD)
│   ├── public/
│   ├── src/
│   │   ├── components/
│   │   ├── pages/
│   │   └── App.jsx
│   ├── package.json
│   └── ...
│
├── docs/                            # Documentation
│   ├── API_DOCUMENTATION.md
│   ├── MODEL_ARCHITECTURE.md
│   └── DEPLOYMENT.md
│
├── logs/                            # Application logs
│   └── app.log
│
├── tests/                           # Test suite (TBD)
│   ├── test_backend.py
│   ├── test_api.py
│   └── test_gnn_model.py
│
├── requirements.txt                 # Python dependencies
├── docker-compose.yml              # Docker compose for Neo4j
├── .env.example                    # Example environment variables
├── .gitignore                      # Git ignore rules
├── README.md                       # Project overview
├── SETUP_GUIDE.md                 # Setup instructions
└── PROJECT_STRUCTURE.md           # This file

```

## 📁 Directory Details

### `/backend/`
- **fetch_data.py**: Fetches data from:
  - Orphanet API (disease information)
  - UniProt API (protein sequences)
  - DrugBank (drug information)
  
- **knowledge_graph.py**: Neo4j operations:
  - Create nodes (Disease, Gene, Protein, Drug)
  - Build relationships
  - Query graph

- **gnn_model.py**: PyTorch Geometric model:
  - GCN/GAT architectures
  - Link prediction for drug-disease
  - Trainer and evaluator

- **app.py**: Flask API endpoints:
  - `/api/health` - Health check
  - `/api/predict` - Drug predictions
  - `/api/disease/<orpha_id>` - Disease info

### `/data/`
Organized in three folders:
- **raw/**: Direct API outputs (JSON, XML)
- **processed/**: Cleaned, formatted data ready for ML
- **cache/**: Results cache for performance

### `/models/`
- **checkpoints/**: Serialized PyTorch models (.pth files)
- **evaluation_metrics.json**: Model performance metrics

### `/frontend/`
React-based web dashboard (to be implemented):
- Disease search and browsing
- Drug predictions visualization
- Confidence scores and mechanisms
- Pathway visualization

### `/docs/`
Complete documentation:
- API reference
- Model architecture
- Deployment guides
- Research papers

## 🔄 Data Flow

```
API Data → Raw Data Files
    ↓
Data Preprocessing → Processed Data
    ↓
Knowledge Graph Construction → Neo4j
    ↓
GNN Model Training → Trained Model
    ↓
Link Prediction → Results
    ↓
REST API → Frontend Dashboard
```

## 🚀 Quick Start

### 1. Setup Environment
```bash
cd RarePath_AI
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Start Neo4j
```bash
docker-compose up -d
```

### 3. Fetch Data
```bash
cd backend
python test_fetch_data.py
```

### 4. Run API
```bash
python app.py
```

## 📊 Expected Outputs

After completing each phase:

| Phase | Output | Status |
|-------|--------|--------|
| Data Fetching | `data/raw/thalassemia_orphanet.json` | ✅ Ready |
| Preprocessing | `data/processed/graph_data.json` | ⬜ TBD |
| Knowledge Graph | Neo4j database (2000+ nodes) | ⬜ TBD |
| GNN Training | `models/checkpoints/gnn_model_v1.pth` | ⬜ TBD |
| Predictions | API `/api/predict` endpoint | ⬜ TBD |
| Dashboard | React web interface | ⬜ TBD |

---

**Last Updated**: April 2026
