@app.get("/search")
def search(q: str = Query(..., description="Phone number to search")):
    start_time = time.time()
    
    try:
        query_val = q.strip()

        # Load dataset
        dataset = ds.dataset(FILE_LIST, filesystem=global_fs, format="parquet")
        
        # FIX: Use the bitwise | operator to combine expressions
        filter_expr = (pc.field("telephone") == query_val) | (pc.field("telephone2") == query_val)
        
        # Scan with the single Expression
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
