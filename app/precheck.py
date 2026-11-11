"""Admission policy: never silently switch the user's requested mode."""

from dataclasses import dataclass

from app.asr import PrecheckLanguage


@dataclass(frozen=True)
class Rejection:
    code: str
    message: str
    suggested_language: str | None = None


def rejection_for(detected: PrecheckLanguage, selected: str) -> Rejection | None:
    if detected == "no_speech":
        return Rejection("no_speech", "预检未检测到可识别语音，本次未进行文字转换。请检查音频或重新录音。")
    if detected == "uncertain":
        return Rejection("language_uncertain", "预检无法可靠确认音频语言，本次未进行文字转换。请使用更长、更清晰的语音重试。")
    if detected == "unsupported":
        return Rejection("language_unsupported", "预检检测到中英文以外的语言，本次未进行文字转换。目前仅支持中文和英文。")
    required = "zh" if detected == "mixed" else detected
    if required != selected:
        name = {"zh": "中文（Chinese）", "en": "英文（English）"}[required]
        description = "中英混合语音" if detected == "mixed" else f"{name}语音"
        return Rejection("language_mismatch", f"预检判断音频可能为{description}，与当前所选模式不一致。"
                         f"本次未进行文字转换，请选择{name}模式后重试。系统不会自动切换模式。", required)
    return None
