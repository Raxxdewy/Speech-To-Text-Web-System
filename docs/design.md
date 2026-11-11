# 设计

当前模型已在 1.0.4 对照跑测时切换为 Whisper small 多语言版（`models/whisper-small`），CPU INT8 与其他参数不变。以下 base 选型描述是初始设计记录；当前对照结果见 `docs/test-report.md`。

浏览器 MediaRecorder 采集 WebM/Opus，文件上传和录音均以 multipart 提交到 FastAPI。后端限制文件大小、使用 PyAV 解码为 16 kHz 单声道样本，通过样本数计算时长，使用 faster-whisper 运行本地 Whisper base 多语言模型（CPU INT8）。模型从固定本地目录延迟加载并复用。推理以锁串行执行，模型初始化和推理不阻塞事件循环。

识别完成后，仅对 `zh` 结果使用本地 OpenCC `t2s` 将繁体转换为简体；`en` 结果保持原样。转换不纠正语音识别错误。

选择 Whisper base 是为了用单一模型支持中英文，并折中 CPU 开销和识别效果。较大的 small 可能改善准确率但增加资源开销；SenseVoice/sherpa-onnx 也是可选方案；Vosk 常需分别管理中英文模型。准确率需针对实际音频验证。

模型源为 `Systran/faster-whisper-base`，下载脚本固定 revision。PyAV 固定为 16.1.0：本机验证发现 PyAV 19 与 faster-whisper 1.2.1 的音频解码接口不兼容。Windows 依赖安装和识别仍需在目标系统实测。

`GET /health` 检查服务存活；`POST /api/transcribe` 接收 file 和 zh/en，返回 text、language、duration_seconds 和 processing_seconds。计时包含解码和推理，不包含独立的模型下载。

## 转写前语言预检

上传和停止后的完整录音共用 `/api/transcribe`：格式/大小检查 → 解码 → 本地 Silero VAD 检测语音 → 本地 Whisper 独立语言检测 → 模式准入 → 转写。不使用转写文本反推语言，不在预检之前调用文字转写。VAD 模型由现有 faster-whisper 包附带，无额外网络依赖。

预检拼接 VAD 检测到的语音，使用 6 秒窗口、3 秒步长扫描整段；有效语音不足 2 秒或无高置信候选时为 uncertain。每个窗口概率至少 0.8 才采纳；出现中文和英文证据为 mixed，出现其他高置信语言为 unsupported。阈值是初始启发式，未做全量校准；窗口内的短暂语码切换可能漏检，噪声/口音也可能误判，不能保证与真实语言百分之百一致。

纯中文/纯英文只允许对应模式；mixed 只允许 zh；模式不匹配、不确定、其他语言、无语音时返回 HTTP 422，包含字符串 `detail`、`code`、原请求 `language`、`detected_language` 和可空的 `suggested_language`，不包含 `text`，不执行转写。预检模型/VAD 故障返回 HTTP 503，不绕过。HTTP 200 保留题目规定字段，新增 `detected_language`；`language` 始终是请求选择的模式。`processing_seconds` 包含预检，不能直接与未加预检的历史耗时比较。

已判定 mixed 且选 zh 时，转写仍用 `language=zh, task=transcribe`，增加 `vad_filter=True` 和保留英文原词的 `initial_prompt`。这只是解码引导，不是保证：Whisper 并非可靠的指令遵循模型，英文仍可能被音译或漏掉。纯中文/纯英文不添加提示和新的解码参数。未新增更大模型、词典后处理或数字转换。

前端保留待重试音频（包括录音 Blob），收到 422 时展示明确拒绝原因并清空旧文字；用户自行选择模式后重试同一音频，不自动切换。录音模块状态独立，预检拒绝不视为录音失败。音频仅在页面内存中保留，不存为历史。
