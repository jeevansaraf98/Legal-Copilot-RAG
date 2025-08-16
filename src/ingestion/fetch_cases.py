import requests
import os
import json
from typing import Optional
from dotenv import load_dotenv

# Load API key
load_dotenv()
API_KEY = os.getenv("COURTLISTENER_API_KEY")

BASE_URL = "https://www.courtlistener.com/api/rest/v3/opinions/"
SAVE_DIR = "data/raw/"
os.makedirs(SAVE_DIR, exist_ok=True)

HEADERS = {
    "Authorization": f"Token {API_KEY}"
}

def fetch_cases(pages: int = 2, page_size: int = 20, court: Optional[str] = None):
    """
    Fetch legal cases from CourtListener API and save them as JSON.
    """
    url = BASE_URL + f"?page_size={page_size}"
    if court:
        url += f"&court={court}"

    for i in range(pages):
        print(f"[INFO] Fetching page {i+1} -> {url}")
        resp = requests.get(url, headers=HEADERS)

        if resp.status_code != 200:
            print(f"[ERROR] Failed to fetch data: {resp.status_code} | {resp.text}")
            break

        data = resp.json()
        
        # Save batch
        file_path = os.path.join(SAVE_DIR, f"cases_batch_{i+1}.json")
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        print(f"[INFO] Saved {file_path}")
        
        # Next page
        url = data.get("next")
        if not url:
            print("[INFO] No more pages available.")
            break


if __name__ == "__main__":
    fetch_cases(pages=2, page_size=20, court="scotus")
