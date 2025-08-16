from chromadb import PersistentClient

DB_DIR = "data/vectorstore"

def search(query="What did the Supreme Court say about interstate commerce?", k=5):
    client = PersistentClient(path=DB_DIR)
    coll = client.get_collection("legal_cases")
    res = coll.query(query_texts=[query], n_results=k)
    for i in range(len(res["ids"][0])):
        print(f"\nRANK #{i+1}")
        print("ID:", res["ids"][0][i])
        meta = res["metadatas"][0][i]
        print("Case:", meta.get("case_name"), "| Court:", meta.get("court"), "| Date:", meta.get("date_filed"))
        print(res["documents"][0][i][:600], "…")

if __name__ == "__main__":
    search()
