from fastapi import FastAPI
import sys

app = FastAPI()

print("=== APP STARTING ===", file=sys.stderr)

@app.get("/test")
async def test():
    return {"message": "API is working"}

@app.get("/health")
async def health():
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)