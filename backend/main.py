import uvicorn
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from api import app

if __name__ == "__main__":
    print("=" * 60)
    print("Code Completion Service - Starting...")
    print("=" * 60)
    print(f"Model: distilgpt2 (small GPT-2 variant)")
    print(f"API Docs: http://localhost:8000/docs")
    print(f"Frontend: http://localhost:8000/")
    print("=" * 60)
    
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info"
    )
