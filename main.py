from fastapi import FastAPI
import sys

print("=" * 50, file=sys.stderr)
print("MAIN.PY LOADED SUCCESSFULLY", file=sys.stderr)
print("=" * 50, file=sys.stderr)
sys.stderr.flush()

app = FastAPI()

print("FASTAPI APP CREATED", file=sys.stderr)
sys.stderr.flush()

@app.get("/test")
async def test():
    print("TEST ENDPOINT HIT", file=sys.stderr)
    sys.stderr.flush()
    return {"message": "API is working"}

@app.get("/health")
async def health():
    print("HEALTH ENDPOINT HIT", file=sys.stderr)
    sys.stderr.flush()
    return {"status": "ok"}