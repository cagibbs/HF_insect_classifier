from fastapi import FastAPI
import traceback
import sys

app = FastAPI()

@app.get("/test")
async def test():
    try:
        print("TEST ENDPOINT CALLED", file=sys.stderr)
        sys.stderr.flush()
        return {"message": "API is working"}
    except Exception as e:
        error_msg = traceback.format_exc()
        print(f"ERROR: {error_msg}", file=sys.stderr)
        sys.stderr.flush()
        return {"error": error_msg}

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.get("/debug")
async def debug():
    return {
        "python_version": sys.version,
        "fastapi_working": True
    }
```

Push this and try:
```
https://insectclassifier-production.up.railway.app/debug