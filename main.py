from fastapi import FastAPI

app = FastAPI()

@app.on_event("startup")
async def startup():
    print("STARTUP EVENT FIRED")

@app.get("/")
async def root():
    return {"hello": "world"}

@app.get("/health")
async def health():
    return {"status": "ok"}