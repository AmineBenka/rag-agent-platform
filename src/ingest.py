from pathlib import Path
from pypdf import PdfReader
import chromadb
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DB_DIR = "chroma_db"
COLLECTION_NAME = "documents"


DOCS_DIR = Path("docs")



def read_pdfs(folder):
    pages = []
    for path in sorted(folder.glob("*.pdf")):
        reader = PdfReader(path)
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            text = " ".join(text.split())
            if text:
                pages.append({"source": path.name, "page": page_num, "text": text})
    return pages
    
    
def split_text(text, chunk_size=800, overlap=150):
    if overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk_size")
    
    pieces = []
    start = 0
    while start < len(text):
        pieces.append(text[start:start + chunk_size])
        start += chunk_size - overlap
    return pieces


def create_chunks(pages):
    chunks = []
    for page in pages:
        for i, piece in enumerate(split_text(page['text'])):
            chunks.append({
                "id": f"{page['source']} - p{page['page']} - {i}",
                "text": piece,
                "source": page["source"],
                "page": page["page"]
            })
            
    return chunks



def store_chunks(chunks):
    model = SentenceTransformer(EMBEDDING_MODEL)
    texts = [chunk["text"] for chunk in chunks]
    embeddings = model.encode(texts, show_progress_bar=True).tolist()
    
    client = chromadb.PersistentClient(path=DB_DIR)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )
    collection.upsert(
        ids=[chunk["id"] for chunk in chunks],
        documents=texts,
        embeddings=embeddings,
        metadatas=[{"source": chunk["source"], "page": chunk["page"]} for chunk in chunks],
    )
    return collection.count()


if __name__ == "__main__":
    pages = read_pdfs(DOCS_DIR)
    print(f"{len(pages)} pages read")
    chunks = create_chunks(pages)
    print(f"{len(chunks)} chunks created")
    total = store_chunks(chunks)
    print(f"{total} chunks stored in the vector database")