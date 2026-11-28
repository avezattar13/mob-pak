from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
import pyarrow.dataset as ds
import pyarrow.compute as pc
from huggingface_hub import HfFileSystem
import os
import time
import json

app = FastAPI(title="Pak-DB API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Configuration ---
REPO_ID = "avezattar/pak-db"
HF_TOKEN = os.getenv("HF_TOKEN") 

global_fs = HfFileSystem(token=HF_TOKEN)

FILE_LIST = [f"datasets/{REPO_ID}/part0{i}.parquet" for i in range(1, 5)]

@app.get("/")
def root():
    return {"status": "online", "message": "Go to /search?q=YOUR_QUERY"}

@app.get("/search")
def search(q: str = Query(..., description="Phone number to search")):
    start_time = time.time()
    
    try:
        query_val = q.strip()

        # Load dataset
        dataset = ds.dataset(FILE_LIST, filesystem=global_fs, format="parquet")
        
        # We scan for 'telephone' first.
        filter_expr_1 = pc.field("telephone") == query_val
        table_1 = dataset.scanner(filter=filter_expr_1, use_threads=False).head(50) 
        results = table_1.to_pylist()
        
        # Then we scan for 'telephone2' to avoid the missing 'or_' kernel.
        filter_expr_2 = pc.field("telephone2") == query_val
        table_2 = dataset.scanner(filter=filter_expr_2, use_threads=False).head(50) 
        results.extend(table_2.to_pylist())
        
        elapsed = time.time() - start_time
        
        response_data = {
            "meta": {
                "credits": "Devils Will Rise (Avez)",
                "search_query": query_val,
                "total_records": len(results),
                "execution_time": f"{elapsed:.3f}s"
            },
            "results": []
        }

        if not results:
            response_data["message"] = "No record found in the database."
            return Response(
                content=json.dumps(response_data, indent=4), 
                media_type="application/json"
            )
            
        # Clean the output
        for i, row in enumerate(results, 1):
            clean_row = {k: v for k, v in row.items() if v is not None}
            clean_row["result_id"] = i
            response_data["results"].append(clean_row)
            
        return Response(
            content=json.dumps(response_data, indent=4, default=str), 
            media_type="application/json"
        )
        
    except Exception as e:
        return Response(
            content=json.dumps({"error": str(e)}, indent=4), 
            media_type="application/json"
        )
