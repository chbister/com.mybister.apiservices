import time
from fastapi import FastAPI, Response
import uvicorn
import threading

app = FastAPI()

@app.get("/slow-file")
async def slow_file():
    # Simulate a slow download
    time.sleep(5)
    return Response(content=b"some file data", media_type="application/octet-stream")

@app.head("/slow-file")
async def head_slow_file():
    return Response(status_code=200)

@app.get("/fast-file")
async def fast_file():
    return Response(content=b"fast file data", media_type="application/octet-stream")

@app.head("/fast-file")
async def head_fast_file():
    return Response(status_code=200)

@app.head("/non-existent")
async def head_non_existent():
    return Response(status_code=404)

def run_server():
    uvicorn.run(app, host="127.0.0.1", port=8001)

if __name__ == "__main__":
    run_server()
