import json
import uuid
import os
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue
from sentence_transformers import SentenceTransformer
from typing import Optional

# We use a local directory for Qdrant to persist data
DB_PATH = os.path.join(os.path.dirname(__file__), "qdrant_db")
COLLECTION_NAME = "legal_playbook"
MODEL_NAME = "all-MiniLM-L6-v2"
VECTOR_SIZE = 384

# Initialize singletons
_client = None
_encoder = None

def get_client() -> QdrantClient:
    global _client
    if _client is None:
        _client = QdrantClient(path=DB_PATH)
    return _client

def get_encoder() -> SentenceTransformer:
    global _encoder
    if _encoder is None:
        _encoder = SentenceTransformer(MODEL_NAME)
    return _encoder

def setup_collection():
    client = get_client()
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )

def ingest_playbook(json_path: str):
    """Parses JSON Playbook and upserts clauses into Qdrant."""
    setup_collection()
    client = get_client()
    encoder = get_encoder()
    
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    points = []
    for item in data:
        # Generate an ID for the point
        point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, item["text"]))
        
        # Embed the text
        vector = encoder.encode(item['text']).tolist()
        
        point = PointStruct(
            id=point_id,
            vector=vector,
            payload={
                "clause_type": item["clause_type"],
                "status": item["status"],
                "text": item["text"],
                "reasoning": item["reasoning"]
            }
        )
        points.append(point)
    
    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points
    )
    print(f"Successfully ingested {len(points)} clauses from {json_path} into Qdrant.")

def search_playbook(query_text: str, clause_type: Optional[str] = None, limit: int = 5):
    """
    Retrieves rules from the playbook based on similarity.
    Can optionally filter by clause_type.
    """
    client = get_client()
    encoder = get_encoder()
    
    vector = encoder.encode(query_text).tolist()
    
    query_filter = None
    if clause_type:
        query_filter = Filter(
            must=[
                FieldCondition(
                    key="clause_type",
                    match=MatchValue(value=clause_type)
                )
            ]
        )
        
    results = client.search(
        collection_name=COLLECTION_NAME,
        query_vector=vector,
        query_filter=query_filter,
        limit=limit
    )
    
    return [hit.payload for hit in results]

def get_rules_by_type(clause_type: str):
    """
    Retrieves all rules (Standard, Forbidden, Acceptable) for a specific clause_type.
    Since we don't need semantic search here, we use scroll with a filter.
    """
    client = get_client()
    
    query_filter = Filter(
        must=[
            FieldCondition(
                key="clause_type",
                match=MatchValue(value=clause_type)
            )
        ]
    )
    
    results, _ = client.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter=query_filter,
        limit=50
    )
    return [hit.payload for hit in results]

def get_all_rules():
    """
    Retrieves all rules from the playbook.
    """
    client = get_client()
    
    results, _ = client.scroll(
        collection_name=COLLECTION_NAME,
        limit=200
    )
    return [hit.payload for hit in results]


if __name__ == "__main__":
    playbook_path = os.path.join(os.path.dirname(__file__), "legal_playbook.json")
    if os.path.exists(playbook_path):
        ingest_playbook(playbook_path)
    else:
        print(f"Playbook not found at {playbook_path}")
