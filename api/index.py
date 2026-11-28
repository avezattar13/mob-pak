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
HF_TOKEN = os.getenv("HF_TOKEN") # Make sure this is set in Vercel

global_fs = HfFileSystem(token=HF_TOKEN)

# Pre-define the exact 4 file paths
FILE_LIST = [f"datasets/{REPO_ID}/part0{i}.parquet" for i in range(1, 5)]

@app.get("/")
def root():
    return {"status": "online", "message": "Pak-DB API is Live."}

@app.get("/search")
def search(q: str = Query(..., description="Phone number to search")):
    start_time = time.time()
    
    try:
        # Optional: Basic sanitization if needed, but leaving exact match
        # based on your request. If the DB includes '+', ensure the user passes it.
        query_val = q.strip()

        # Load the dataset using the pre-defined list
        dataset = ds.dataset(FILE_LIST, filesystem=global_fs, format="parquet")
        
        # Filter logic: query matches 'telephone' OR 'telephone2'
        filter_expr = pc.or_(
            pc.equal(pc.field("telephone"), query_val),
            pc.equal(pc.field("telephone2"), query_val)
        )
        
        # use_threads=False prevents Vercel 1GB RAM OOM crash
        # head(50) limits the result payload size so Vercel doesn't crash on output
        table = dataset.scanner(filter=filter_expr, use_threads=False).head(50) 
        raw_records = table.to_pylist()
        
        elapsed = time.time() - start_time
        
        response_data = {
            "meta": {
                "credits": "Devils Will Rise (Avez)",
                "search_query": query_val,
                "total_records": len(raw_records),
                "execution_time": f"{elapsed:.3f}s"
            },
            "results": []
        }

        if not raw_records:
            response_data["message"] = "No record found in the database."
            return Response(
                content=json.dumps(response_data, indent=4), 
                media_type="application/json"
            )
            
        for i, row in enumerate(raw_records, 1):
            clean_row = {}
            # Using the exact columns from your screenshot
            if row.get("full_name"): clean_row["full_name"] = row["full_name"]
            if row.get("father_name"): clean_row["father_name"] = row["father_name"]
            if row.get("telephone"): clean_row["telephone"] = row["telephone"]
            if row.get("telephone2"): clean_row["telephone2"] = row["telephone2"]
            if row.get("address"): clean_row["address"] = row["address"]
            if row.get("address2"): clean_row["address2"] = row["address2"]
            if row.get("city"): clean_row["city"] = row["city"]
            if row.get("passport"): clean_row["passport"] = row["passport"]
            if row.get("imei"): clean_row["imei"] = row["imei"]
            if row.get("date"): clean_row["date"] = row["date"]
            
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

# Vercel looks for a variable named 'app' or 'handler'
