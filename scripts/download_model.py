"""Download the pinned, multilingual CTranslate2 Whisper small model."""

from pathlib import Path

from huggingface_hub import snapshot_download


ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "whisper-small"
REVISION = "536b0662742c02347bc0e980a01041f333bce120"


def main() -> None:
    snapshot_download(
        repo_id="Systran/faster-whisper-small",
        revision=REVISION,
        local_dir=MODEL_DIR,
        allow_patterns=["config.json", "model.bin", "tokenizer.json", "vocabulary.txt"],
    )
    print(f"Model ready: {MODEL_DIR}")


if __name__ == "__main__":
    main()
