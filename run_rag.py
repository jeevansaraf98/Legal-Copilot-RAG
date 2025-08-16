import sys, json
from src.rag_pipeline import answer_query

def main():
    if len(sys.argv) < 2:
        print("Usage: python run_rag.py \"your legal question\"")
        sys.exit(1)
    query = sys.argv[1]
    res = answer_query(query, k=4)
    print("\n=== ANSWER ===\n")
    print(res["answer"])
    print("\n=== DEBUG: Top Chunks (ids only) ===")
    for i, ch in enumerate(res["chunks"], 1):
        m = ch["metadata"] or {}
        print(f"[{i}] {m.get('case_name')} | {m.get('court')} | {m.get('date_filed')} | {m.get('absolute_url')}")

if __name__ == "__main__":
    main()
