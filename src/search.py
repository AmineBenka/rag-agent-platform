import sys

import chromadb
from sentence_transformers import SentenceTransformer

from ingest import COLLECTION_NAME, DB_DIR, EMBEDDING_MODEL

def search(question, k=3):
    model = SentenceTransformer(EMBEDDING_MODEL)
    query_embedding = model.encode([question]).tolist()
    
    client = chromadb.PersistentClient(path=DB_DIR)
    collection = client.get_collection(COLLECTION_NAME)
    results = collection.query(query_embeddings=query_embedding, n_results=k)
    
    hits = []
    
    for text, metadata, distance in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
    ):
        hits.append({
            "text": text,
            "source": metadata["source"],
            "page": metadata["page"],
            "distance": distance,
        })
    return hits


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or input("Question: ")
    for hit in search(question):
        print(f"[{hit['source']} p.{hit['page']}] distance={hit['distance']:.3f}")
        print(hit["text"][:300], "...\n")