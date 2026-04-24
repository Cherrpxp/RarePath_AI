# SETUP GUIDE - RarePath AI

## ⚙️ Initial Setup Instructions

### 1. Create Virtual Environment

```bash
# Navigate to project root
cd RarePath_AI

# Create virtual environment
python -m venv venv

# Activate virtual environment (Windows)
venv\Scripts\activate

# Activate virtual environment (Linux/Mac)
source venv/bin/activate
```

### 2. Install Dependencies

```bash
# Install required packages
pip install -r requirements.txt
```

### 3. Configure Neo4j

#### Option A: Local Installation
```bash
# Download Neo4j from https://neo4j.com/download/
# Follow installation instructions for your OS
```

#### Option B: Docker (Recommended)
```bash
docker run --name neo4j-rarepath \
  -p 7687:7687 \
  -p 7474:7474 \
  -e NEO4J_AUTH=neo4j/yourpassword \
  neo4j:5.13
```

### 4. Configure Environment Variables

```bash
# Copy example environment file
cp .env.example .env

# Edit .env with your settings
# - Set NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD
# - Set FLASK_PORT and other configs
```

### 5. Test Data Fetching

```bash
# Navigate to backend directory
cd backend

# Run test script
python test_fetch_data.py
```

Expected output:
```
======================================================================
RarePath AI - Thalassemia Data Fetching Test
======================================================================

[1] Fetching Thalassemia data from Orphanet API...
✓ Successfully retrieved Thalassemia data

[2] Disease Information:
    Disease Name: Thalassemia
    ORPHA ID: 848
    ...
```

### 6. Build Knowledge Graph (After Neo4j is running)

```bash
python3 << 'EOF'
from backend.knowledge_graph import KnowledgeGraphBuilder
import json

# Load data
with open('../data/thalassemia_orphanet.json') as f:
    data = json.load(f)

# Connect to Neo4j
kg_builder = KnowledgeGraphBuilder("bolt://localhost:7687", "neo4j", "yourpassword")

# Build graph
if data.get('data', {}).get('orphanet'):
    kg_builder.build_graph_from_disease(data['data']['orphanet'])
    stats = kg_builder.get_graph_stats()
    print("Knowledge Graph Stats:", stats)

kg_builder.close()
EOF
```

### 7. Start Flask API

```bash
cd backend
python app.py
```

API will be available at: http://localhost:5000

Test endpoint:
```bash
curl -X GET http://localhost:5000/api/health
```

## 📋 Project Workflow

### Week 1: Data Integration
- ✅ Fetch data from Orphanet API (ORPHA:848)
- ⬜ Fetch data from UniProt API
- ⬜ Integrate DrugBank data

### Week 2: Knowledge Graph
- ⬜ Build Neo4j Knowledge Graph
- ⬜ Create relationships: Disease → Gene → Protein
- ⬜ Add Drug entities and relationships

### Week 3: GNN Model
- ⬜ Prepare training data
- ⬜ Train link prediction model
- ⬜ Evaluate model performance

### Week 4: API & Dashboard
- ⬜ Complete Flask API endpoints
- ⬜ Build React dashboard
- ⬜ Integration testing

### Week 5: Deployment & Presentation
- ⬜ Prepare presentation slides
- ⬜ Test complete system
- ⬜ Deploy to cloud (AWS/GCP/Azure)

## 🐛 Troubleshooting

### Issue: "Connection refused" when connecting to Neo4j
**Solution**: Ensure Neo4j is running
```bash
# Check if Neo4j is running (Docker)
docker ps | grep neo4j

# Or start Neo4j if using local installation
neo4j start
```

### Issue: Orphanet API timeout
**Solution**: Check internet connection or try again later
```bash
# Test internet connectivity
python -c "import requests; print(requests.get('https://www.orphadata.org').status_code)"
```

### Issue: Missing packages after pip install
**Solution**: Update pip and reinstall
```bash
pip install --upgrade pip
pip install -r requirements.txt --force-reinstall
```

## 📚 Documentation

- [Orphanet Data Documentation](https://www.orphadata.org/)
- [Neo4j Beginner's Guide](https://neo4j.com/developer/guide-data-import/)
- [PyTorch Geometric Tutorial](https://pytorch-geometric.readthedocs.io/)
- [Flask Documentation](https://flask.palletsprojects.com/)

## 🤝 Team Collaboration

### Git Workflow
```bash
# Create feature branch
git checkout -b feature/your-feature-name

# Make changes and commit
git add .
git commit -m "Description of changes"

# Push to remote
git push origin feature/your-feature-name

# Create Pull Request on GitHub
```

### Code Style
- Follow PEP 8 guidelines
- Add docstrings to all functions
- Use type hints where applicable
- Run `black` formatter: `black backend/`

## ✅ Checklist Before Submission

- [ ] All data fetching working correctly
- [ ] Knowledge graph built successfully
- [ ] GNN model trained and evaluated
- [ ] API endpoints tested
- [ ] Frontend dashboard functional
- [ ] Documentation complete
- [ ] Code passes linting (flake8)
- [ ] No hardcoded credentials
- [ ] Environment variables properly configured

---

**Last Updated**: April 2026
