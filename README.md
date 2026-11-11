# 本地语音转文字

通过浏览器录音或上传 WAV/WebM 音频，在本机使用 Whisper small 多语言模型进行中英文转写。识别过程不调用云端服务。

## 环境与安装

需要 Python 3.12、Windows 11 x64（验收环境）或 macOS，以及最新版 Chrome/Edge。无需 Node.js、Docker、GPU 或系统 FFmpeg。使用项目目录作为当前目录：

```bash
python -m pip install -r requirements.txt
python scripts/download_model.py
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

首次下载模型需要网络，权重约 484 MB，存放于 `models/whisper-small`。模型准备完成后，运行与识别只从本地读取模型。原 base 模型可保留用于对照，不是当前服务使用的模型。访问 <http://127.0.0.1:8000>，并按浏览器提示授权麦克风。`/health` 只表示 Web 服务存活，不表示模型已就绪。

开发机可通过 `conda activate /Users/chen/Practice/.conda` 激活本项目独立环境；该路径仅用于本机开发，不是 Windows 运行要求。

## 使用与测试

选择中文或英文，录音停止后开始识别，最长录制 60 秒；也可上传 WAV 或 WebM，文件上限 10 MiB。系统不存储识别历史。识别质量取决于音频和模型，安静环境下的清晰语音效果较好。

音频在转写前进行本地语音与语言预检。中文或英文与所选模式不匹配时，不调用转写并显式提示；中英混合必须由用户选择 Chinese，不会自动切换。语言不确定、没有语音或检测到其他语言时也不转写。预检拒绝后，可切换模式并点击“用当前模式重试同一音频”，上传文件或刚录制的音频都会保留至下一次提交/页面刷新，无需重复录音。

预检是模型估计，可能误判；短语音（有效语音不足约 2 秒）、低置信度音频可能被拒绝。通过预检不代表证明整段音频只有一种语言，短英文词夹在中文句子中也可能漏检。确认混合后使用中文模式，启用语音分段和保留英文原词的提示，尽量原样输出中文+英文，不做音译字典替换；当前模型仍可能漏词、音译或产生其他错误。纯中文、纯英文保持原转写配置。页面显示的是“本次识别模式”，不是对输出文字语言的断言。

```bash
python -m pytest -q
python scripts/test_real_model.py
```

常规 pytest 使用模拟模型，不需要麦克风、模型文件或模型下载。真实模型测试需要事先准备模型及 `samples/chinese.wav`、`samples/english.wav`，会禁用 Python socket 网络连接并打印识别结果，需与 `samples/reference.txt` 人工比对。另可按照 `docs/test-report.md` 执行浏览器手动验证。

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

本项目正在开发中；Windows 11 验收、正式测试音频及麦克风手动验证尚未完成。详见 `docs/test-report.md`。
