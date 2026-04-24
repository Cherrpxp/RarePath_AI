# RarePath AI - Drug Repurposing Platform for Rare Diseases

An AI-powered drug repurposing platform for rare diseases in Southeast Asia, with a focus on **Thalassemia** and other rare genetic disorders.

**For SEA-CICSIC 2026 Competition**

## 🎯 Project Overview

RarePath AI leverages knowledge graphs and graph neural networks to identify novel drug repurposing candidates for rare diseases. By integrating data from multiple biomedical databases and applying machine learning, we can predict potential drug-disease associations that traditional methods might miss.

### Target Disease
- **Thalassemia** (ORPHA:848)
  - Genetic blood disorder common in Southeast Asia
  - Currently limited treatment options
  - High need for novel therapeutic approaches

## 🏗️ Project Structure

```
RarePath_AI/
├── backend/                 # Python backend services
│   ├── fetch_data.py       # Data fetching from APIs
│   ├── knowledge_graph.py   # Neo4j KG construction
│   ├── gnn_model.py        # PyTorch Geometric models
│   └── app.py              # Flask API
├── models/                  # ML models and checkpoints
├── data/                    # Fetched and processed data
│   ├── raw/                # Raw data from APIs
│   ├── processed/          # Cleaned and processed data
│   └── cache/              # Cached results
├── frontend/               # React dashboard
└── docs/                   # Documentation
```

## 🛠️ Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Data Fetching** | Python, Requests | Query Orphanet, DrugBank, UniProt APIs |
| **Knowledge Graph** | Neo4j | Store relationships: Drug ↔ Gene ↔ Disease ↔ Protein |
| **ML Model** | PyTorch Geometric | Link prediction GNN for drug-disease associations |
| **Backend API** | Flask | RESTful API for predictions |
| **Frontend** | React | Interactive dashboard with visualization |
| **Database** | Neo4j | Graph database for KG |

## 📊 Data Sources

1. **Orphanet API** - Rare disease information
2. **DrugBank** - Drug database (requires registration)
3. **UniProt** - Protein sequences and annotations
4. **PubMed/Literature** - Supporting evidence (future)

## 🚀 Getting Started

### Prerequisites
- Python 3.9+
- Neo4j 4.x or 5.x
- Node.js 16+ (for frontend)

### Installation

```bash
# Clone repository
cd RarePath_AI

# Create virtual environment
python -m venv venv
source venv/Scripts/activate  # Windows
# or
source venv/bin/activate      # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### Usage

#### 1. Fetch Thalassemia Data

```bash
cd backend
python fetch_data.py
```

This will:
- Query Orphanet API for ORPHA:848 (Thalassemia)
- Extract associated genes and proteins
- Save data to `../data/thalassemia_orphanet.json`

#### 2. Build Knowledge Graph

```python
from knowledge_graph import KnowledgeGraphBuilder

kgb = KnowledgeGraphBuilder("bolt://localhost:7687")
kgb.build_graph_from_disease("ORPHA:848")
```

#### 3. Train GNN Model

```bash
python gnn_model.py --disease ORPHA:848 --epochs 100
```

#### 4. Get Drug Predictions

```bash
python app.py  # Start Flask server at http://localhost:5000
```

Query endpoint:
```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"disease_id": "ORPHA:848", "top_k": 10}'
```

## 📁 Data Flow

```
Orphanet API ──→ Disease Info (ORPHA:848)
UniProt API ──→ Gene & Protein Data
DrugBank ────→ Drug Information
                      ↓
                 Data Preprocessing
                      ↓
              Neo4j Knowledge Graph
                      ↓
         PyTorch Geometric GNN Model
                      ↓
            Drug Repurposing Predictions
                      ↓
           Flask API + React Dashboard
```

## 🧠 Model Architecture

### Knowledge Graph Schema
```
(Disease) --[HAS_GENE]--> (Gene) --[ENCODES]--> (Protein)
(Drug) --[TARGETS]--> (Protein)
(Drug) --[INDICATED_FOR]--> (Disease)
```

### GNN Link Prediction
- **Input**: Graph with existing Drug-Disease edges
- **Task**: Predict new Drug-Disease links
- **Model**: Graph Convolutional Network (GCN) or Graph Attention Network (GAT)
- **Output**: Ranked list of repurposing candidates with confidence scores

## 📈 Expected Outcomes

1. ✅ Knowledge graph with 5000+ biomedical entities
2. ✅ GNN model with >75% AUC on validation set
3. ✅ Top-10 drug repurposing candidates for Thalassemia
4. ✅ Interactive web dashboard for exploration
5. ✅ Confidence scores for each prediction

## 🤝 Contributing

Team members should:
1. Create feature branches: `git checkout -b feature/your-feature`
2. Follow PEP8 style guide
3. Add docstrings to all functions
4. Run tests before committing

## 📝 License

This project is created for SEA-CICSIC 2026 Competition.

## 📧 Contact

For questions or collaboration, please contact the RarePath AI team.

## 🔗 Resources

- [Orphanet](https://www.orpha.net/) - Rare disease database
- [DrugBank](https://go.drugbank.com/) - Drug information
- [UniProt](https://www.uniprot.org/) - Protein database
- [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/) - GNN library
- [Neo4j Documentation](https://neo4j.com/docs/) - Graph database

---

**Last Updated**: April 2026
