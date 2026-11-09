# 设计

浏览器 MediaRecorder 采集 WebM/Opus，文件上传和录音均以 multipart 提交到 FastAPI。后端限制文件大小、使用 PyAV 解码为 16 kHz 单声道样本，通过样本数计算时长，使用 faster-whisper 运行本地 Whisper base 多语言模型（CPU INT8）。模型从固定本地目录延迟加载并复用。推理以锁串行执行，模型初始化和推理不阻塞事件循环。

识别完成后，仅对 `zh` 结果使用本地 OpenCC `t2s` 将繁体转换为简体；`en` 结果保持原样。转换不纠正语音识别错误。

选择 Whisper base 是为了用单一模型支持中英文，并折中 CPU 开销和识别效果。较大的 small 可能改善准确率但增加资源开销；SenseVoice/sherpa-onnx 也是可选方案；Vosk 常需分别管理中英文模型。准确率需针对实际音频验证。

模型源为 `Systran/faster-whisper-base`，下载脚本固定 revision。PyAV 固定为 16.1.0：本机验证发现 PyAV 19 与 faster-whisper 1.2.1 的音频解码接口不兼容。Windows 依赖安装和识别仍需在目标系统实测。

`GET /health` 检查服务存活；`POST /api/transcribe` 接收 file 和 zh/en，返回 text、language、duration_seconds 和 processing_seconds。计时包含解码和推理，不包含独立的模型下载。
