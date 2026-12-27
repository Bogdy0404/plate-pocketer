from fastapi import FastAPI
import uvicorn

app = FastAPI(title="Plate Pocketer", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": "0.1.0"}


def main() -> None:
    uvicorn.run("pocketer.app:app", host="127.0.0.1", port=8000, reload=True)


if __name__ == "__main__":
    main()
