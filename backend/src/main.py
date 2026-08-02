from fastapi import FastAPI

app = FastAPI(title="Engineering Knowledge Assistant API")


@app.get("/health")
async def health_check():
    return {"status": "ok", "message": "Backend działa!"}
