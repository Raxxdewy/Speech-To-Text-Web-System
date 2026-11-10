const $ = id => document.getElementById(id);
let recorder, stream, chunks = [], interval, startedAt, busy = false, recordingFailed = false;
const maxBytes = 10 * 1024 * 1024;

function status(message, error = false) { $('status').textContent = message; $('status').classList.toggle('error', error); }
function controls(recording = false) {
  $('start').disabled = busy || recording;
  $('stop').disabled = !recording;
  $('upload').disabled = busy || recording;
  $('file').disabled = busy || recording;
  $('language').disabled = busy || recording;
  $('dot').classList.toggle('active', recording);
}
function release() { clearInterval(interval); if (stream) stream.getTracks().forEach(track => track.stop()); stream = null; }
function tick() {
  const seconds = Math.min(60, Math.floor((Date.now() - startedAt) / 1000));
  $('timer').textContent = `${String(Math.floor(seconds / 60)).padStart(2, '0')}:${String(seconds % 60).padStart(2, '0')}`;
  if (Date.now() - startedAt >= 60000 && recorder?.state === 'recording') recorder.stop();
}
function clearResult() {
  $('result').textContent = '识别完成后，文字会显示在这里';
  $('result-language').textContent = '—';
  $('duration').textContent = '—';
  $('processing').textContent = '—';
  $('copy').disabled = true;
}
async function submit(file) {
  clearResult();
  if (!file || !file.size) return status('请选择非空音频文件。', true);
  if (file.size > maxBytes) return status('音频文件不能超过 10 MB', true);
  const language = $('language').value;
  busy = true; controls(); status('正在本机识别，请稍候。');
  const data = new FormData(); data.append('file', file); data.append('language', language);
  try {
    const response = await fetch('/api/transcribe', { method: 'POST', body: data });
    const result = await response.json();
    if (!response.ok) throw new Error(typeof result.detail === 'string' ? result.detail : '请求无效，请检查文件和语言。');
    $('result').textContent = result.text || '没有检测到可识别的语音。';
    $('copy').disabled = !result.text;
    $('result-language').textContent = result.language === 'zh' ? '中文普通话' : 'English';
    $('duration').textContent = `${result.duration_seconds} 秒`;
    $('processing').textContent = `${result.processing_seconds} 秒`;
    status(result.text ? '识别完成，可以继续录音或上传。' : '没有检测到可识别的语音，可以重试。');
  } catch (error) { status(`识别失败：${error.message}`, true); }
  finally { busy = false; controls(); }
}
$('start').addEventListener('click', async () => {
  busy = true; controls(); status('正在请求麦克风权限。');
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const mime = MediaRecorder.isTypeSupported('audio/webm;codecs=opus') ? 'audio/webm;codecs=opus' : 'audio/webm';
    if (!MediaRecorder.isTypeSupported(mime)) throw new Error('浏览器不支持 WebM 录音');
    recorder = new MediaRecorder(stream, { mimeType: mime }); chunks = []; recordingFailed = false;
    recorder.ondataavailable = event => { if (event.data.size) chunks.push(event.data); };
    recorder.onerror = () => { recordingFailed = true; release(); busy = false; controls(); $('record-state').textContent = '录音失败'; status('录音失败，请检查麦克风后重试。', true); };
    recorder.onstop = () => { release(); busy = false; controls(); if (!recordingFailed && chunks.length) { $('record-state').textContent = '录音完成'; submit(new File(chunks, 'recording.webm', { type: mime })); } else if (!recordingFailed) { $('record-state').textContent = '录音失败'; status('录音为空，请重试。', true); } };
    recorder.start(); busy = false; startedAt = Date.now(); tick(); interval = setInterval(tick, 200);
    $('record-state').textContent = '录音中'; status('正在录音，停止后开始识别。'); controls(true);
  } catch (error) {
    release(); busy = false; controls(); $('record-state').textContent = '录音失败';
    const message = error.name === 'NotAllowedError' ? '麦克风权限被拒绝，请在浏览器设置中允许访问。' : error.name === 'NotFoundError' ? '没有检测到可用麦克风。' : `无法开始录音：${error.message}`;
    status(message, true);
  }
});
$('stop').addEventListener('click', () => { if (recorder?.state === 'recording') recorder.stop(); });
$('upload').addEventListener('click', () => submit($('file').files[0]));
$('copy').addEventListener('click', async () => { try { await navigator.clipboard.writeText($('result').textContent); status('文字已复制。'); } catch { status('复制失败，请手动选择文字复制。', true); } });
window.addEventListener('beforeunload', release);
