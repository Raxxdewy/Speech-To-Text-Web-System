# 本地语音转文字

通过浏览器录音或上传 WAV/WebM 音频，在本机使用 Whisper small 多语言模型进行中英文转写。识别过程不调用云端服务。

## 交付状态与文档导航

原始任务以 [Interview.md](Interview.md) 为准。当前支持停止录音后识别、音频上传、手动中英文模式、本地语言预检、结果复制和异常提示；**未实现边录边出字幕的实时识别**。

本机已有 51 项常规测试通过及 small 模型中英文各 10 条真实接口跑测。Windows 11 x64、物理麦克风、真正断外网的人工验收仍待补充，不能将本机自动化结果视为这些项目已通过。原题指定的三份 `samples/` 交付文件目前也未准备齐全。

| 文档 | 用途 |
|---|---|
| [需求与边界](docs/requirements.md) | F1–F6 对照、附加规则及不做范围 |
| [系统设计](docs/design.md) | 模块、音频流程、接口、模型选型及限制 |
| [测试报告](docs/test-report.md) | 已执行结果、Mock/真实测试区分、人工验收表 |
| [AI 开发记录](docs/ai-development.md) | 三阶段过程、实际问题及候选人待确认内容 |
| [交付检查清单](docs/delivery-checklist.md) | **提交前需要你补充、执行和确认的事项** |

## 环境与安装

需要 Python 3.12、Windows 11 x64（验收环境）或 macOS，以及最新版 Chrome/Edge。无需 Node.js、Docker、GPU 或系统 FFmpeg。使用项目目录作为当前目录：

建议新建隔离环境。Windows 的命令提示符（cmd）中可先执行：

```bat
python --version
python -m venv .venv
.venv\Scripts\activate.bat
```

确认输出为 Python 3.12，再执行下列统一安装、模型准备和启动命令。macOS/Linux 可用 `python3.12 -m venv .venv` 和 `source .venv/bin/activate`。Conda 只是开发时使用的环境工具，不是运行项目的必要条件。

```bash
python -m pip install -r requirements.txt
python scripts/download_model.py
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

首次下载模型需要网络，权重约 484 MB，存放于 `models/whisper-small`。模型准备完成后，运行与识别只从本地读取模型。原 base 模型可保留用于对照，不是当前服务使用的模型。访问 <http://127.0.0.1:8000>，并按浏览器提示授权麦克风。`/health` 只表示 Web 服务存活，不表示模型已就绪。

本机开发也可使用已有 `.conda` 环境中的解释器；该目录不应打包交付。所有命令须在项目根目录执行，启动入口必须保留为 `app.main:app`。仅访问本机 `127.0.0.1`，不需要 HTTPS、外部域名或数据库。

模型下载脚本固定仓库 `Systran/faster-whisper-small` 和 revision `536b0662742c02347bc0e980a01041f333bce120`，只下载四个运行文件：`config.json`、`model.bin`、`tokenizer.json`、`vocabulary.txt`。若下载失败可重新执行同一脚本；不要把 OpenAI 原版 `.pt` 权重直接当作这里使用的 CTranslate2 格式。

模型权重不要求提交到 Git。网络准备完成后，本机模型可随目录一起复制到另一台机器的相同相对位置；完整离线运行还需要目标机器已安装 Python 依赖。Windows 预编译依赖安装尚待目标机实测，不能要求验收者从源码编译特殊原生依赖。

## 使用与测试

选择中文或英文，录音停止后开始识别，最长录制 60 秒；也可上传 WAV 或 WebM，文件上限 10 MiB。系统不存储识别历史。识别质量取决于音频和模型，安静环境下的清晰语音效果较好。

音频在转写前进行本地语音与语言预检。中文或英文与所选模式不匹配时，不调用转写并显式提示；中英混合必须由用户选择 Chinese，不会自动切换。语言不确定、没有语音或检测到其他语言时也不转写。预检拒绝后，可切换模式并点击“用当前模式重试同一音频”，上传文件或刚录制的音频都会保留至下一次提交/页面刷新，无需重复录音。

预检是模型估计，可能误判；短语音（有效语音不足约 2 秒）、低置信度音频可能被拒绝。通过预检不代表证明整段音频只有一种语言，短英文词夹在中文句子中也可能漏检。确认混合后使用中文模式，启用语音分段和保留英文原词的提示，尽量原样输出中文+英文，不做音译字典替换；当前模型仍可能漏词、音译或产生其他错误。纯中文、纯英文保持原转写配置。页面显示的是“本次识别模式”，不是对输出文字语言的断言。

```bash
python -m pytest -q
python scripts/test_real_model.py
```

常规 pytest 使用模拟模型，不需要麦克风、模型文件或模型下载。真实模型测试需要事先准备模型及 `samples/chinese.wav`、`samples/english.wav`，会禁用 Python socket 网络连接并打印识别结果，需与 `samples/reference.txt` 人工比对。**上述三个样本文件当前缺失，不能直接把默认真实模型命令写成已可复现通过。** 用户须先提供或确认有分发权限的中英文样本及人工文本。

现有真实模型脚本也接受自定义路径，不需要先启动 Uvicorn：

```bash
python scripts/test_real_model.py asr_data_set/test_zh/test_zh_demo/12920606526708767779.wav asr_data_set/test_en/test_en_demo/12741024238657315067.wav
```

以上命令依赖单独提供的评测数据；`asr_data_set/` 已被 `.gitignore` 排除，克隆源码不会自动取得数据。脚本只断言请求成功和文本非空，不自动证明识别正确；应核对原始 TSV 第 4 列或人工参考文本。禁用 Python socket 连接不等同于题目要求的真正断网人工测试。手动验证步骤及记录模板见 [测试报告](docs/test-report.md)。

可选浏览器脚本依赖 Playwright 和本机 Chrome，不是系统运行或常规 `pytest` 的必要依赖，不在 `requirements.txt` 中。例如在另行准备好浏览器测试工具后：

```bash
python scripts/browser_smoke.py samples/chinese.wav zh
python scripts/browser_smoke.py samples/english.wav en
```

这两条命令需要运行中的 `http://127.0.0.1:8000` 服务及已补齐的样本。当前另两个浏览器回归脚本的限制见测试报告，不要直接当作一键全量验收工具。

## 接口与常见问题

| 方法及路径 | 说明 |
|---|---|
| `GET /` | Web 页面 |
| `GET /health` | 正常返回 HTTP 200 和 `{"status":"ok"}` |
| `POST /api/transcribe` | `multipart/form-data`，字段为 `file`、`language=zh/en` |

成功返回必需字段 `text`、`language`、`duration_seconds`、`processing_seconds`，另含辅助字段 `detected_language`。`language` 始终是用户请求的模式，不是从输出文字猜测的语言。完整错误码及请求示例见 [系统设计](docs/design.md)。

- 上传大小按 **10 MiB = 10,485,760 字节** 限制，界面文案简写为 10 MB。
- MP3 改名为 WAV 不会改变实际格式；不支持格式或无法解码时返回错误。
- 没有语音、语言不确定或模式不匹配会被预检拒绝；重试仍需预检，不会强制放行。
- 模型未准备或损坏时，`/health` 仍可能正常，但有效语音识别会失败。检查模型四个文件和安装环境。
- 麦克风权限需在 Chrome/Edge 的当前站点设置中允许；没有设备、设备占用或权限拒绝应分别查看页面原因。
- 未实现 `/v1/models`；对它的 404 不是健康检查失败。
- 关闭终端会停止前台服务；页面样式更新后可强制刷新。若出现端口占用，应先识别占用程序，不要直接结束未知进程。

## FLEURS 数据集接口评测

服务启动后，`tests/asr_test.py` 默认读取 `asr_data_set/test_zh/test_zh_demo/`、`asr_data_set/test_en/test_en_demo/` 下的 WAV 和其上一级目录的 `test_zh.tsv`、`test_en.tsv`。TSV 为无表头、制表符分隔，文件名和参考文本分别为第 2、4 列。输入路径、接口地址、数量、种子和超时可通过 `python tests/asr_test.py --help` 修改。

```bash
python tests/asr_test.py --count 10 --seed 42
python tests/asr_test.py --count 100 --seed 42
python tests/asr_test.py --count all --seed 42
```

默认在 `tests/results/` 中自动创建下一个版本目录（`1.0.1`、`1.0.2`……），每次执行分配一个版本，已有目录不会被覆盖。历史首轮的验证及正式结果保存在 `tests/results/1.0.1/` 的子目录中。也可以通过 `--output-dir` 指定自定义目录，此时不自动分配版本，已有结果文件不会被覆盖。

每次输出包含 `test_details.csv` 和 `test_summary.csv`；明细每条写入后刷新。中断时保留已写入明细，并尝试生成已完成部分的汇总。CSV 中错误率和成功率为百分数，`rtf` 为无量纲比值；P95 使用最近秩法。响应时间通过客户端单调时钟测量，音频读取和解码发生在计时之前。`--timeout` 设置 HTTPX 各网络操作超时（默认 60 秒），不是严格的整个请求墙钟时间上限。

中文 CER 对接口原始预测先转换为简体，参考和预测中的英文字母统一小写后去除标点及空格；英文 WER 先小写、去标点并合并空格。不转换中文数字或阿拉伯数字。CSV 保留未经归一化的参考和预测。全样本错误率将失败、超时和空结果按空预测计入，另提供成功样本错误率。汇总的 `failures` 表示 `error`，`empty_results` 和 `timeouts` 单列；请求成功率分母为实际发起的请求数，不含本地预处理失败。若无成功样本，相应耗时、RTF 和成功样本错误率留空。

新增的混合语言分列仅针对中文模式下参考文本同时含汉字和拉丁字母的样本：从参考和预测中分别抽取汉字序列计算中文片段 CER、拉丁字母词序列计算英文片段 WER。提取时数字不计入分列指标，但仍参与原有整体 CER/WER；大小写不敏感。没有中英文双语参考的样本，其两项明细留空；混合样本但没有识别出相应语言时计作删除。汇总分别提供全样本和成功样本的混合指标以及纳入样本数，按对应片段的总错误数除以总参考字词数计算，WER 可能超过 100%。纯英文样本继续只计算整体英文 WER。该分列按文字类别提取，并非时间对齐或语义翻译：英文人名识别成中文音译时不能被认为相等。

新汇总中的 `scoring_policy` 记录规则标识；`v2-zh-latin-lowercase-mixed-no-number-conversion` 与 `1.0.1` 的原始口径不同，指标不宜直接作为模型优化前后效果比较。

历史 `1.0.1` 汇总 CSV 示例（旧口径；新结果另含上述分列及口径标识）：

```csv
language,test_files,requests_sent,successes,success_rate_percent,error_rate_all_percent,error_rate_success_percent,mean_response_s,p95_response_s,overall_rtf,timeouts,failures,empty_results
zh,100,100,100,100.0,23.3179,23.3179,0.620267,0.83981,0.053733,0,0,0
```

## 已知情况

当前默认模型为 small，多数真实模型证据以 `tests/results/1.0.4/` 为准；该轮中文 CER 5.6757%、英文 WER 6.0440%，仅代表指定的 20 条音频。本机平均响应分别约 3.712、3.215 秒，包含预检；不保证 Windows 达到相同速度。仍可能出现同音字、数字书写差异、中英混合音译、漏词或重复。预检短语音拒绝是后加的产品边界，原题未要求最短语音长度，提交前需候选人明确接受并在现场说明。

最终源码、样本授权、真实麦克风与断网结果、Windows 复现及 OpenCode 会话证据的待办状态，统一以 [交付检查清单](docs/delivery-checklist.md) 为准。
