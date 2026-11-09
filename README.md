# 本地语音转文字

通过浏览器录音或上传 WAV/WebM 音频，在本机使用 Whisper base 多语言模型进行中英文转写。识别过程不调用云端服务。

## 环境与安装

需要 Python 3.12、Windows 11 x64（验收环境）或 macOS，以及最新版 Chrome/Edge。无需 Node.js、Docker、GPU 或系统 FFmpeg。使用项目目录作为当前目录：

```bash
python -m pip install -r requirements.txt
python scripts/download_model.py
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

首次下载模型需要网络，权重约 145 MB，存放于 `models/whisper-base`。模型准备完成后，运行与识别只从本地读取模型。访问 <http://127.0.0.1:8000>，并按浏览器提示授权麦克风。`/health` 只表示 Web 服务存活，不表示模型已就绪。

开发机可通过 `conda activate /Users/chen/Practice/.conda` 激活本项目独立环境；该路径仅用于本机开发，不是 Windows 运行要求。

## 使用与测试

选择中文或英文，录音停止后开始识别，最长录制 60 秒；也可上传 WAV 或 WebM，文件上限 10 MiB。系统不存储识别历史。识别质量取决于音频和模型，安静环境下的清晰语音效果较好。

```bash
python -m pytest -q
python scripts/test_real_model.py
```

常规 pytest 使用模拟模型，不需要麦克风、模型文件或模型下载。真实模型测试需要事先准备模型及 `samples/chinese.wav`、`samples/english.wav`，会禁用 Python socket 网络连接并打印识别结果，需与 `samples/reference.txt` 人工比对。另可按照 `docs/test-report.md` 执行浏览器手动验证。

## 已知情况

本项目正在开发中；Windows 11 验收、正式测试音频及麦克风手动验证尚未完成。详见 `docs/test-report.md`。
