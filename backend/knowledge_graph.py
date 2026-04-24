"""
Knowledge Graph Builder for Neo4j
Constructs a knowledge graph connecting Drugs, Genes, Diseases, and Proteins
"""

import json
import logging
import os
from typing import Dict, List, Optional, Tuple
from neo4j import GraphDatabase, Session

logger = logging.getLogger(__name__)


class KnowledgeGraphBuilder:
    """Build and manage Neo4j Knowledge Graph for drug repurposing"""
    
    def __init__(self, uri: str, user: str = "neo4j", password: str = "password"):
        """
        Initialize connection to Neo4j
        
        Args:
            uri: Neo4j connection URI (e.g., "bolt://localhost:7687")
            user: Neo4j username
            password: Neo4j password
        """
        self.uri = uri
        self.user = user
        self.password = password
        self.driver = None
        self.connect()
    
    def connect(self):
        """Establish connection to Neo4j"""
        try:
            self.driver = GraphDatabase.driver(
                self.uri,
                auth=(self.user, self.password),
                encrypted=False
            )
            logger.info(f"Connected to Neo4j at {self.uri}")
        except Exception as e:
            logger.error(f"Failed to connect to Neo4j: {e}")
            raise
    
    def close(self):
        """Close Neo4j connection"""
        if self.driver:
            self.driver.close()
            logger.info("Closed Neo4j connection")
    
    def create_disease_node(self, session: Session, orpha_id: str, name: str, definition: str = ""):
        """Create a Disease node"""
        query = """
        MERGE (d:Disease {orpha_id: $orpha_id})
        SET d.name = $name, d.definition = $definition
        RETURN d
        """
        result = session.run(query, orpha_id=orpha_id, name=name, definition=definition)
        logger.info(f"Created/Updated disease node: {name}")
        return result
    
    def create_gene_node(self, session: Session, symbol: str, name: str):
        """Create a Gene node"""
        query = """
        MERGE (g:Gene {symbol: $symbol})
        SET g.name = $name
        RETURN g
        """
        result = session.run(query, symbol=symbol, name=name)
        logger.info(f"Created/Updated gene node: {symbol}")
        return result
    
    def create_disease_gene_relationship(self, session: Session, orpha_id: str, gene_symbol: str):
        """Create HAS_GENE relationship between Disease and Gene"""
        query = """
        MATCH (d:Disease {orpha_id: $orpha_id})
        MATCH (g:Gene {symbol: $gene_symbol})
        MERGE (d)-[r:HAS_GENE]->(g)
        RETURN r
        """
        result = session.run(query, orpha_id=orpha_id, gene_symbol=gene_symbol)
        logger.debug(f"Created relationship: Disease ({orpha_id}) -HAS_GENE-> Gene ({gene_symbol})")
        return result
    
    def build_graph_from_disease(self, disease_data: Dict):
        """
        Build knowledge graph from disease data
        
        Args:
            disease_data: Dictionary containing disease information and genes
        """
        with self.driver.session() as session:
            orpha_id = disease_data.get('orpha_id')
            name = disease_data.get('name', 'Unknown')
            definition = disease_data.get('definition', '')
            
            # Create disease node
            self.create_disease_node(session, orpha_id, name, definition)
            
            # Create gene nodes and relationships
            genes = disease_data.get('genes', [])
            for gene in genes:
                gene_symbol = gene.get('symbol')
                gene_name = gene.get('name')
                
                if gene_symbol:
                    self.create_gene_node(session, gene_symbol, gene_name)
                    self.create_disease_gene_relationship(session, orpha_id, gene_symbol)
            
            logger.info(f"Knowledge graph built with {len(genes)} genes for disease {orpha_id}")
    
    def create_drug_node(self, session: Session, chembl_id: str, name: str, action_type: str = ""):
        """Create a Drug node"""
        query = """
        MERGE (dr:Drug {chembl_id: $chembl_id})
        SET dr.name = $name, dr.action_type = $action_type
        RETURN dr
        """
        return session.run(query, chembl_id=chembl_id, name=name, action_type=action_type)

    def create_drug_gene_relationship(self, session: Session, chembl_id: str, gene_symbol: str, action_type: str = ""):
        """Create TARGETS relationship between Drug and Gene"""
        query = """
        MATCH (dr:Drug {chembl_id: $chembl_id})
        MATCH (g:Gene {symbol: $gene_symbol})
        MERGE (dr)-[r:TARGETS {action_type: $action_type}]->(g)
        RETURN r
        """
        return session.run(query, chembl_id=chembl_id, gene_symbol=gene_symbol, action_type=action_type)

    def build_graph_from_drugs(self, drugs: List[Dict]):
        """Add Drug nodes and TARGETS edges to the knowledge graph"""
        with self.driver.session() as session:
            added = 0
            for drug in drugs:
                self.create_drug_node(session, drug['chembl_id'], drug.get('name', ''), drug.get('action_type', ''))
                gene = drug.get('target_gene')
                if gene:
                    self.create_drug_gene_relationship(session, drug['chembl_id'], gene, drug.get('action_type', ''))
                    added += 1
            logger.info(f"Added {added} drug-gene relationships to graph")

    def query_disease_genes(self, orpha_id: str) -> List[Dict]:
        """Query all genes associated with a disease"""
        with self.driver.session() as session:
            query = """
            MATCH (d:Disease {orpha_id: $orpha_id})-[r:HAS_GENE]->(g:Gene)
            RETURN g.symbol as symbol, g.name as name
            """
            result = session.run(query, orpha_id=orpha_id)
            genes = [{"symbol": record["symbol"], "name": record["name"]} for record in result]
            return genes
    
    def create_indices(self):
        """Create database indices for performance"""
        with self.driver.session() as session:
            # Create indices
            indices = [
                "CREATE INDEX IF NOT EXISTS FOR (d:Disease) ON (d.orpha_id)",
                "CREATE INDEX IF NOT EXISTS FOR (g:Gene) ON (g.symbol)",
                "CREATE INDEX IF NOT EXISTS FOR (p:Protein) ON (p.uniprot_id)",
                "CREATE INDEX IF NOT EXISTS FOR (dr:Drug) ON (dr.drugbank_id)",
            ]
            
            for index_query in indices:
                try:
                    session.run(index_query)
                    logger.info(f"Created index: {index_query}")
                except Exception as e:
                    logger.debug(f"Index creation message: {e}")
    
    def get_graph_stats(self) -> Dict:
        """Get statistics about the knowledge graph"""
        with self.driver.session() as session:
            stats = {}
            
            # Count nodes
            node_types = ['Disease', 'Gene', 'Protein', 'Drug']
            for node_type in node_types:
                query = f"MATCH (n:{node_type}) RETURN count(n) as count"
                result = session.run(query)
                count = result.single()["count"]
                stats[f"{node_type}s"] = count
            
            # Count relationships
            rel_query = "MATCH ()-[r]->() RETURN count(r) as count"
            result = session.run(rel_query)
            stats["relationships"] = result.single()["count"]
            
            return stats


class GNNDataPreprocessor:
    """Preprocess knowledge graph data for GNN training"""

    def __init__(self, kg_builder: KnowledgeGraphBuilder):
        self.kg_builder = kg_builder

    def export_to_json(self, output_path: str) -> Dict:
        """
        Export full knowledge graph as node/edge lists for PyTorch Geometric.
        Graph structure: Disease <--HAS_GENE-- Gene <--TARGETS-- Drug
        """
        with self.kg_builder.driver.session() as session:
            nodes: List[Dict] = []
            node_id_map: Dict[str, int] = {}

            # Disease nodes
            for rec in session.run("MATCH (d:Disease) RETURN d.orpha_id AS id, d.name AS name"):
                idx = len(nodes)
                key = f"disease_{rec['id']}"
                node_id_map[key] = idx
                nodes.append({'idx': idx, 'type': 'Disease', 'id': rec['id'], 'name': rec['name'] or ''})

            # Gene nodes
            for rec in session.run("MATCH (g:Gene) RETURN g.symbol AS symbol, g.name AS name"):
                idx = len(nodes)
                key = f"gene_{rec['symbol']}"
                node_id_map[key] = idx
                nodes.append({'idx': idx, 'type': 'Gene', 'id': rec['symbol'], 'name': rec['name'] or ''})

            # Drug nodes
            for rec in session.run("MATCH (dr:Drug) RETURN dr.chembl_id AS id, dr.name AS name, dr.action_type AS action_type"):
                idx = len(nodes)
                key = f"drug_{rec['id']}"
                node_id_map[key] = idx
                nodes.append({'idx': idx, 'type': 'Drug', 'id': rec['id'], 'name': rec['name'] or '', 'action_type': rec['action_type'] or ''})

            edges: List[Dict] = []

            # Disease -HAS_GENE-> Gene  (bidirectional for message passing)
            for rec in session.run(
                "MATCH (d:Disease)-[:HAS_GENE]->(g:Gene) RETURN d.orpha_id AS did, g.symbol AS gsym"
            ):
                s = node_id_map.get(f"disease_{rec['did']}")
                t = node_id_map.get(f"gene_{rec['gsym']}")
                if s is not None and t is not None:
                    edges.append({'src': s, 'dst': t, 'type': 'HAS_GENE'})
                    edges.append({'src': t, 'dst': s, 'type': 'HAS_GENE'})

            # Drug -TARGETS-> Gene  (bidirectional)
            for rec in session.run(
                "MATCH (dr:Drug)-[:TARGETS]->(g:Gene) RETURN dr.chembl_id AS did, g.symbol AS gsym"
            ):
                s = node_id_map.get(f"drug_{rec['did']}")
                t = node_id_map.get(f"gene_{rec['gsym']}")
                if s is not None and t is not None:
                    edges.append({'src': s, 'dst': t, 'type': 'TARGETS'})
                    edges.append({'src': t, 'dst': s, 'type': 'TARGETS'})

            graph = {
                'nodes': nodes,
                'edges': edges,
                'node_id_map': node_id_map,
                'stats': {
                    'num_nodes': len(nodes),
                    'num_edges': len(edges),
                    'diseases': sum(1 for n in nodes if n['type'] == 'Disease'),
                    'genes':    sum(1 for n in nodes if n['type'] == 'Gene'),
                    'drugs':    sum(1 for n in nodes if n['type'] == 'Drug'),
                },
            }

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(graph, f, indent=2)

        logger.info(f"Graph exported → {output_path}  |  {graph['stats']}")
        return graph


def main():
    """
    Load thalassemia_orphanet.json → build Neo4j knowledge graph.
    Run fetch_data.py first to generate the JSON file.
    """
    import json, os, sys

    json_path = os.path.join(os.path.dirname(__file__), "../data/raw/thalassemia_orphanet.json")
    if not os.path.exists(json_path):
        logger.error(f"Data file not found: {json_path}")
        logger.error("Run fetch_data.py first.")
        sys.exit(1)

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    disease_info = data.get("data", {}).get("orphanet", {})
    if not disease_info:
        logger.error("No Orphanet data found in JSON.")
        sys.exit(1)

    # Connect to Neo4j
    from config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD
    kg = KnowledgeGraphBuilder(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)

    # Create indices for performance
    kg.create_indices()

    # Build graph from disease data
    kg.build_graph_from_disease(disease_info)

    # Print stats
    stats = kg.get_graph_stats()
    print(f"\n{'='*50}")
    print("Knowledge Graph built successfully!")
    print(f"  Diseases      : {stats.get('Diseases', 0)}")
    print(f"  Genes         : {stats.get('Genes', 0)}")
    print(f"  Proteins      : {stats.get('Proteins', 0)}")
    print(f"  Drugs         : {stats.get('Drugs', 0)}")
    print(f"  Relationships : {stats.get('relationships', 0)}")
    print(f"{'='*50}")
    print("Open http://localhost:7474 to browse the graph.")

    kg.close()


if __name__ == "__main__":
    main()
