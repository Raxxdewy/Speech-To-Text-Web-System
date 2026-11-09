"""Validate and decode the formats offered by the browser."""

from io import BytesIO

import av
from faster_whisper.audio import decode_audio


class InvalidAudio(ValueError):
    pass


def decode(data: bytes):
    if not data:
        raise InvalidAudio("音频文件为空。")
    try:
        with av.open(BytesIO(data)) as container:
            formats = set(container.format.name.split(","))
            if not formats.intersection({"wav", "matroska", "webm"}):
                raise InvalidAudio("不支持此音频格式，请使用 WAV 或 WebM。")
            if not container.streams.audio:
                raise InvalidAudio("文件中没有音频流。")
        samples = decode_audio(BytesIO(data), sampling_rate=16000)
        if not len(samples):
            raise InvalidAudio("音频文件没有可解码的内容。")
        return samples
    except InvalidAudio:
        raise
    except Exception as exc:
        raise InvalidAudio("音频文件损坏或无法解码，请检查后重试。") from exc
