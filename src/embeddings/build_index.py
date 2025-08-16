import os, json
from tqdm import tqdm
from chromadb import PersistentClient
from chromadb.utils import embedding_functions

PROC_DIR = "data/processed"
DB_DIR = "data/vectorstore"
os.makedirs(DB_DIR, exist_ok=True)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"  # good default; swap for legal model later
embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=MODEL_NAME)

def main():
    client = PersistentClient(path=DB_DIR)
    coll = client.get_or_create_collection(name="legal_cases", embedding_function=embed_fn)

    corpus_path = os.path.join(PROC_DIR, "corpus.jsonl")
    if not os.path.exists(corpus_path):
        raise FileNotFoundError("Run parse_cases.py first to create data/processed/corpus.jsonl")

    ids, docs, metas = [], [], []
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            ids.append(row["id"])
            docs.append(row["text"])
            metas.append(row["metadata"])

    # upsert in manageable batches
    BATCH = 256
    for i in tqdm(range(0, len(ids), BATCH), desc="Indexing"):
        coll.upsert(ids=ids[i:i+BATCH], documents=docs[i:i+BATCH], metadatas=metas[i:i+BATCH])

    print(f"[OK] Indexed {len(ids)} chunks into Chroma at {DB_DIR}")

if __name__ == "__main__":
    main()
