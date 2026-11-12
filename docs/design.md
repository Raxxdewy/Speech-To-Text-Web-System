# 系统设计（当前实现）

## 1. 架构与模块

```text
Chrome / Edge
  getUserMedia + MediaRecorder / 本地文件选择
                 │ multipart/form-data
                 ▼
FastAPI /api/transcribe
  文件上限 → 实际格式校验/解码 → 语音及语言预检 → 模式准入
                                              ├─ 拒绝：422/503 + 提示，不转写
                                              └─ 允许：本地 Whisper small
                                                        ↓
                                             中文简体转换 → JSON → 页面
```

| 文件 | 职责 |
|---|---|
| `app/main.py` | 必需接口、上传读取、线程池调度、错误映射、计时和中文输出后处理 |
| `app/audio.py` | 实际容器格式检查、音频流检查、16 kHz 单声道解码 |
| `app/asr.py` | 模型复用、语音检测、滑窗语言估计、本地 CPU 转写及锁 |
| `app/precheck.py` | 根据预检结果和请求模式决定是否拒绝，不静默切换 |
| `static/index.html`、`style.css` | 输入三卡片、结果、预检说明、四项指标、桌面/窄屏布局 |
| `static/app.js` | 麦克风、计时、上传、按钮状态、结果与错误展示、重试、复制 |
| `scripts/download_model.py` | 明确的联网初始化步骤，固定模型仓库和版本 |
| `tests/test_*.py` | 不加载真实模型的常规测试 |
| `tests/asr_test.py` | 可选独立 HTTP 数据集评测、增量 CSV 和汇总 |

前后端同源，无需独立前端开发服务器、Node 构建或跨域配置。默认只监听 `127.0.0.1:8000`。没有认证或多租户安全设计，不应直接作为公网服务部署。

## 2. 核心流程与状态

### 录音与上传

1. 用户选择 `zh` 或 `en`；浏览器录音优先 `audio/webm;codecs=opus`，否则尝试 WebM。
2. 请求麦克风后开始录音和计时；手动停止或定时检查到 60 秒时调用停止。
3. 等待 onstop 的完整音频，再与文件上传共用提交函数。没有逐块实时转写。
4. 单个识别任务执行时禁用开始、上传、语言和文件选择等控件，避免页面重复提交。
5. 新任务清除旧文字/指标及复制状态。录音状态与任务失败提示分开，上传错误不标为录音失败。
6. 预检拒绝后保留待提交的 File/录音 Blob，显示同音频重试按钮；用户切换模式后手动再次提交。页面刷新会丢失内存中的录音。

当前同音频重试按钮只在带 `code` 的预检拒绝响应出现；普通格式错误、超限或模型 503 路径不一定显示该按钮。这些路径可重新上传或重新录音，不能把它们都描述为同音频一键重试。

### 音频解码与时长

后端分块读取文件内容，累计超过 10,485,760 字节返回 413；空文件返回 400。以 PyAV 从字节识别实际容器，当前允许 WAV 及 Matroska/WebM 容器，并要求存在可解码音频流。产品声明保证的格式是 WAV 和浏览器实际 WebM/Opus；不是任意视频或任意 Matroska 编码的兼容性承诺。

通过 faster-whisper 的 PyAV 音频辅助函数解码并重采样为 16 kHz 单声道浮点样本，实际时长为样本数 / 16000。不能只信扩展名、MIME 或容器标注的时长。MP3 改名为 WAV 仍按真实 MP3 拒绝。

PyAV 固定 16.1.0：曾实际发现 PyAV 19 与 faster-whisper 1.2.1 的 `metadata_errors` 调用不兼容。无需系统 FFmpeg 命令行，但包本身含原生预编译库，Windows wheel 安装仍需实机验证。

## 3. 当前模型与选型理由

当前为 **Whisper small 多语言版（不是 small.en）**，使用 faster-whisper/CTranslate2，`device="cpu", compute_type="int8", local_files_only=True`。原 base 模型可留存对照，但不是当前服务模型。

| 候选 | 项目内的取舍 |
|---|---|
| Whisper base | 初始方案：较小、CPU 较快；本机实际存在中文同音字错误及部分长音频重复 |
| Whisper small | 最终当前选择：同框架、同 API，单模型支持中英文；固定样本对照整体错误数更少，但耗时增加 |
| SenseVoice + sherpa-onnx 等 CPU 路线 | 可选的中文/双语比较对象；本项目未完成同集对比，不宣称更好 |
| Vosk 中英文模型 | 离线 CPU 路线，通常需分别管理语言模型；本项目未实现该集成 |

同一 20 条的本机一次对照：中文 CER 8.3784% → 5.6757%，英文 WER 7.6923% → 6.0440%；平均响应约变为原来的 3 倍。部分中文样本变差，所以 small 是准确性/速度取舍，不是所有输入都更好的保证。

模型仓库：`https://huggingface.co/Systran/faster-whisper-small`，下载 revision `536b0662742c02347bc0e980a01041f333bce120`。四个文件为 `config.json`、`model.bin`、`tokenizer.json`、`vocabulary.txt`；权重本体约 484 MB，不能把该体积等同于总运行内存。模型在首次需要时延迟加载并复用。模型源和 Whisper/faster-whisper 使用许可应由候选人在最终提交时复核；音频数据的使用与分发权限是另一项独立责任。

本项目使用的是本地开源权重，不是 OpenAI 云端接口。没有安装时必须自行导出/编译模型的步骤；下载预转换权重即可。模型下载与识别分开，运行路径不自动下载权重。

## 4. 转写前语言预检

使用 faster-whisper 包附带的本地 Silero VAD 提取语音区间，再拼接语音，使用 6 秒窗口、3 秒步长扫描。有效语音不足 2 秒返回 uncertain；只采纳每窗口概率至少 0.8 的候选。

聚合规则：有高置信其他语言 → unsupported；同时有 zh/en → mixed；只有 zh 或 en 证据 → 对应估计；没有采纳的候选 → uncertain。低置信窗口不单独计票，因此某些低置信片段可能被忽略。通过预检不证明整段单语，短英文插词可能漏检；概率也不是校准后的正确率。

| 检测结果 | 中文模式 | 英文模式 |
|---|---|---|
| zh | 转写 | 拒绝，建议 zh |
| en | 拒绝，建议 en | 转写 |
| mixed | 中文模式混合处理 | 拒绝，建议 zh |
| uncertain / no_speech / unsupported | 拒绝 | 拒绝 |

预检是独立音频语言推断，不能把显式传入 `language=zh` 的转写返回值当成检测结果。预检模型/VAD 发生异常返回 503，不绕过检查。原题未规定最短语音长度，2 秒规则和误拒风险属于必须披露的新增边界。

## 5. 转写、混合语音与资源

普通中英文：显式指定 `language`，使用 `task="transcribe"`，其余解码参数采用 faster-whisper 默认值；没有采用此前临时参数实验中的配置。混合且选 zh：额外启用 `vad_filter=True` 和中英文原词提示。提示不是可靠指令机制，不能保证避免音译、漏句或重复，也不做字典强制替换或翻译。

完整迭代转写片段后拼接 text。中文模式用本地 OpenCC `t2s` 转为简体，英文模式不转换；不修正同音字，不转换数字写法。服务端样本和框架上传临时文件用于请求处理，无持久化历史模块；评测脚本会按需保存原始参考和预测到 CSV，二者需区分。

模型初始化/调用以进程内锁串行执行，解码、预检和转写由线程池调度，不阻塞异步事件循环；这不是多用户吞吐或跨进程共享模型方案。默认单进程，增加 workers 会各自加载模型并增加内存。

限制：10 MiB 是业务文件读取上限，不是网关级入口限制；FastAPI multipart 解析/临时存储发生在端点执行前。上传无音频时长上限，也没有解码后样本内存上限；压缩长音频和并发资源控制未加固。60 秒录音依赖浏览器计时调度，不是毫秒级硬上限。

## 6. 必需接口契约

### GET / 与 GET /health

`GET /` 返回页面；静态资源位于 `/static/`。`GET /health` 正常 HTTP 200：

```json
{"status":"ok"}
```

健康检查只表示 Web 进程存活，不加载模型或检查权重完整性，也不是模型就绪接口。

### POST /api/transcribe

请求为 `multipart/form-data`：`file` 为音频 File，`language` 为必填 `zh` / `en`。示例以已补齐交付样本为前提（Windows PowerShell 如 curl 名称冲突使用 `curl.exe`）：

```bash
curl -F "file=@samples/chinese.wav" -F "language=zh" http://127.0.0.1:8000/api/transcribe
```

成功 HTTP 200（示例值，不是准确率证据）：

```json
{
  "text": "你好。",
  "language": "zh",
  "detected_language": "zh",
  "duration_seconds": 5.2,
  "processing_seconds": 1.8
}
```

原题四个必需字段含义不变。`language` 为请求选择的模式；额外的 `detected_language` 为 `zh/en/mixed` 估计。`duration_seconds` 是实际解码时长；`processing_seconds` 由单调时钟测量，包含业务读取、解码、预检、模型加载（如首次发生）、等待模型锁和推理等必要处理，不包含独立模型下载，也不是客户端上传至响应的完整网络时延。

模式拒绝 HTTP 422：

```json
{
  "detail": "预检判断音频可能为英文，与当前所选模式不一致。本次未进行文字转换，请切换模式后重试。",
  "code": "language_mismatch",
  "language": "zh",
  "detected_language": "en",
  "suggested_language": "en"
}
```

示例提示文字仅表示结构，具体文案以接口为准。其他拒绝 code 为 `language_uncertain`、`language_unsupported`、`no_speech`，suggested_language 可为 null；拒绝不包含 text，也不会调用转写。

| HTTP 状态 | 场景 | 返回 |
|---|---|---|
| 400 | 空文件、不支持实际格式、无音频流、无法解码 | `detail` 字符串 |
| 413 | 文件超过 10 MiB | `detail` 字符串 |
| 422 | 缺失字段或非法 language | FastAPI 标准校验结构，`detail` 通常为列表 |
| 422 | 预检拒绝 | 上述 `detail/code/language/detected_language/suggested_language` |
| 503 | 预检模型/VAD 或转写模型故障 | `detail` 字符串，服务端记录异常 |

## 7.当前不足之处
1.UI页面设计不够美观，部分按钮可能存在歧义：已规划新的UI设计图，后续需根据新的UI图更新前端页面。

2.模型识别结果仍存在部分错别字，跑测数量不够，无法突出异常点：当前测试集音频数量较少，开源集参考答案不准确，人工标注耗时成本高。建议构造一批覆盖不同音色、音量、有无杂音等特性的音频，标注正确答案后，建立同集评测的消融实验。从修改模型配置到更换强模型，每次变更都用同集评测对比，根据评测指标逐步优化识别效果。

3.为规避识别类型与上传音频不符的问题，额外设计了预检音频类型的功能，存在短语音/低置信语言会被预检拒绝，检测有误拒/漏检风险。