"""Download the pinned, multilingual CTranslate2 Whisper base model."""

from pathlib import Path

from huggingface_hub import snapshot_download


ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "whisper-base"
REVISION = "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66"


def main() -> None:
    snapshot_download(
        repo_id="Systran/faster-whisper-base",
        revision=REVISION,
        local_dir=MODEL_DIR,
        allow_patterns=["config.json", "model.bin", "tokenizer.json", "vocabulary.txt"],
    )
    print(f"Model ready: {MODEL_DIR}")


if __name__ == "__main__":
    main()
