"""Run explicitly after preparing the model and obtaining authorized samples."""

from pathlib import Path
import socket
import sys

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.main import app  # noqa: E402


def blocked(*args, **kwargs):
    raise RuntimeError("Network access is disabled for this verification")


def main():
    paths = [Path(p) for p in sys.argv[1:]] or [ROOT / "samples" / "chinese.wav", ROOT / "samples" / "english.wav"]
    if len(paths) != 2:
        raise SystemExit("Usage: python scripts/test_real_model.py [chinese.wav english.wav]")
    socket.create_connection = blocked
    socket.socket.connect = blocked
    client = TestClient(app)
    for lang, path in zip(("zh", "en"), paths):
        name = path.name
        with path.open("rb") as audio:
            response = client.post("/api/transcribe", files={"file": (name, audio, "audio/wav")}, data={"language": lang})
        response.raise_for_status()
        print(f"{name}: {response.json()}")
        if not response.json()["text"].strip():
            raise SystemExit(f"No recognized text: {name}")
    print("Compare the recognized text with samples/reference.txt.")


if __name__ == "__main__":
    main()
