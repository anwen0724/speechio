import {$, make, notice, post, button, config} from "./shared.js";

export function decode(file, type = "audio/wav") {
  return new Blob([Uint8Array.from(atob(file), c => c.charCodeAt(0))], {type});
}

export function pauseAll() {
  for (const audio of document.querySelectorAll("audio")) audio.pause();
}

export function release(box) {
  const audio = $(box, "audio");
  if (audio) {
    audio.pause();
    audio.cleanup();
    URL.revokeObjectURL(audio.src);
    audio.removeAttribute("src");
    audio.load();
    box.replaceChildren();
  }
}

export function time(seconds) {
  return Math.floor(seconds / 60) + ":" + (seconds % 60).toFixed(1).padStart(4, "0");
}

export function player(box, blob, meta) {
  release(box);
  box.append(make("audio-player"));
  const audio = $(box, "audio");
  const button = $(box, "button");
  const seek = $(box, "input");
  const clock = $(box, ".clock");
  const canvas = $(box, "canvas");
  const ctx = canvas.getContext("2d");
  const duration = meta.duration;
  const peak = Math.max(...meta.peaks) || 1;
  const step = canvas.width / meta.peaks.length;
  const middle = canvas.height / 2;
  const error = $(box, ".error");
  seek.max = duration;
  $(box, ".info").textContent = [meta.format, meta.subtype, meta.rate + " Hz",
    meta.channels === 1 ? "单声道" : meta.channels + " 声道"].join(" · ");

  function update() {
    seek.value = audio.currentTime;
    // A replaced media element can still emit a final pause/timeupdate.
    clock.textContent = time(audio.currentTime) + " / " + time(duration);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    meta.peaks.forEach((amp, i) => {
      const height = Math.max(1, (middle - 1) * amp / peak);
      ctx.fillStyle = i / meta.peaks.length < audio.currentTime / duration ? "#b43218" : "#cc9378";
      ctx.fillRect(i * step, middle - height, step * .68, height * 2);
    });
    button.setAttribute("aria-label", audio.paused ? "播放" : "暂停");
    $(button, "use").setAttribute("href", audio.paused ? "#play" : "#pause");
  }
  button.onclick = async () => {
    if (!audio.paused) return audio.pause();
    pauseAll();
    notice(error, "");
    try {
      await audio.play();
    } catch (cause) {
      // Pausing or replacing a pending playback rejects its play() promise.
      if (cause.name === "AbortError") return;
      notice(error, "浏览器无法播放这段音频，请检查格式和播放权限。");
    }
  };
  seek.oninput = () => { audio.currentTime = Number(seek.value); update(); };
  const events = ["play", "pause", "timeupdate", "ended"];
  for (const event of events) audio.addEventListener(event, update);
  audio.cleanup = () => events.forEach(event => audio.removeEventListener(event, update));
  audio.src = URL.createObjectURL(blob);
  update();
  return audio;
}

export function asBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(",")[1]);
    reader.onerror = () => reject(Error("无法读取本地录音。"));
    reader.readAsDataURL(file);
  });
}

export function uploader(task) {
  const source = $(task.el, ".source");
  source.append(make("upload-area"));
  const input = $(source, ".file");
  const drop = $(source, ".drop");
  const status = $(source, ".file-status");
  const reference = task.id !== "asr";
  const [min,max] = reference ? [config.sound.min, config.sound.max] : [.025, 30];
  const help = reference ? min + " 至 " + max + " 秒" : "25 毫秒至 30 秒";
  if (reference) {
    $(drop,"strong").textContent = "添加参考音频";
    $(source,".chosen .row").append(button("移除",() => {
      if (task.allowReplacement(null)) {
        task.clearRecording();
        drop.focus();
      }
    }));
  }
  $(drop, "small").textContent = "WAV / FLAC / MP3 · " + help + " · 16 MiB 以内";
  if (reference) drop.title = "可拖入已授权的清晰单人录音，建议 5–10 秒。 " + $(drop,"small").textContent;
  let selection = 0;

  async function choose(files) {
    if (task.busy || !files.length) return;
    const stamp = ++selection;
    const file = files[0];
    status.classList.remove("bad");
    notice(status, "正在检查录音…");
    task.reading = true;
    task.refresh();
    try {
      if (files.length !== 1) throw Error("请一次选择一个文件。");
      if (file.size > 16 * 1024 * 1024) throw Error("录音过大，请选择 16 MiB 以内的文件。");
      const encoded = await asBase64(file);
      if (stamp !== selection) return;
      const meta = await post("inspect", {file: encoded});
      if (stamp !== selection) return;
      if (meta.duration < min || meta.duration > max) {
        throw Error("录音时长需为 " + help + "。");
      }
      if (reference && !task.allowReplacement(config.sound.reference)) {
        notice(status, "");
        return;
      }
      task.adopt(file, meta);
    } catch (error) {
      if (stamp !== selection) return;
      status.classList.add("bad");
      notice(status, error.message + (task.recording ? " 仍使用原录音。" : ""));
    } finally {
      if (stamp === selection) {
        task.reading = false;
        task.refresh();
      }
    }
  }
  function setRecording(recording) {
    ++selection;
    task.reading = false;
    const preview = $(source, ".preview");
    if (recording) player(preview, recording.file, recording.meta);
    else release(preview);
    task.recording = recording;
    task.replaced();
    drop.hidden = !!recording;
    $(source, ".chosen").hidden = !recording;
    $(source, ".filename").textContent = recording?.name || "";
    $(source, ".check").hidden = !recording || recording.channels === 1;
    $(source, "input[name=mix]").checked = false;
    notice(status, "");
    task.changed();
  }
  task.clearRecording = () => setRecording(null);
  task.adopt = (file, meta) => setRecording({file, name:file.name, meta, channels:meta.channels});
  input.onchange = () => { choose(Array.from(input.files)); input.value = ""; };
  drop.onclick = $(source, ".change").onclick = () => input.click();
  source.ondragover = e => { e.preventDefault(); drop.classList.add("over"); };
  source.ondragleave = () => drop.classList.remove("over");
  source.ondrop = e => {
    e.preventDefault();
    drop.classList.remove("over");
    choose(e.dataTransfer.files);
  };
}
