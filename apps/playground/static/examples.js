import {$, config, make, copyButton} from "./shared.js";

function python(data) {
  const q = JSON.stringify;
  const model = config.models[data.asr ? "asr" : "tts"];
  const setup = "model = LocalModel(\n    " + q(model.id) + ",\n    " + q(model.directory) +
    ",\n    device=" + q(data.device) + ",\n)\n";
  const recording = data.material || data;
  const file = recording.filename || "speech.wav";
  const mix = recording.mix ? ", mix_down=True" : "";
  const note = ["安装 speechio[" + (data.asr ? "sensevoice" : "voxcpm") + "]，核对本地模型目录。"];
  if (data.asr || data.material) note.push("将对应录音放在运行目录：" + file + "。");
  if (data.asr) {
    const code = "from speechio import LocalModel, recognize\n\n" + setup +
      "result = recognize(\n    " + q(file) + ", model=model,\n    language=" + q(data.language) +
      (data.timing ? ', timestamps="token"' : "") + mix + ",\n)\nprint(result.text)" +
      (data.timing ? "\nfor unit in result.timestamps or ():\n    print(unit.start_ms, unit.end_ms, unit.text)" : "");
    return {code, note};
  }
  let imports = "LocalModel, synthesize, VoxCPMOptions";
  let preparation = "";
  let voice = "";
  if (data.mode === "design") {
    imports += ", VoiceDesign";
    voice = "VoiceDesign(" + q(data.description) + ")";
  } else if (data.choice === "saved") {
    imports += ", VoiceData";
    note.push("先从已有音色导出「" + data.name + "」，命名为 voice.siov。");
    voice = 'VoiceData("voice.siov")';
  } else if (data.material) {
    imports += ", VoiceClone, VoiceData, create_voice";
    const text = recording.reference ? ", reference_text=" + q(recording.reference) : "";
    preparation = "reference = VoiceClone(" + q(file) + text + mix + ")\n" +
      "voice = create_voice(reference, model=model)\n" +
      'voice.save("created.siov")\n';
    voice = 'VoiceData("created.siov")';
    note.push("会写入 created.siov（可复现声音）。");
  }
  const output = file.toLowerCase() === "speechio.wav" ? "speechio-out.wav" : "speechio.wav";
  note.push("写入 " + output + "，请避免覆盖同名文件。");
  const code = "from speechio import " + imports + "\n\n" + setup + preparation +
    "audio = synthesize(\n    " + q(data.text) + ",\n    model=model," +
    (voice ? "\n    voice=" + voice + "," : "") +
    (data.instruction ? "\n    instruction=" + q(data.instruction) + "," : "") +
    "\n    options=VoxCPMOptions(steps=" + data.steps + "),\n)\naudio.save(" + q(output) + ")";
  return {code, note};
}

function highlight(code, source) {
  const fragment = document.createDocumentFragment();
  const pattern = /"(?:[^"\\]|\\.)*"|\b(?:from|import|for|in|or|True|print)\b/g;
  let cursor = 0;
  for (const hit of source.matchAll(pattern)) {
    fragment.append(source.slice(cursor, hit.index));
    const token = document.createElement("span");
    token.className = hit[0][0] === '"' ? "str" : "kw";
    token.textContent = hit[0];
    fragment.append(token);
    cursor = hit.index + hit[0].length;
  }
  fragment.append(source.slice(cursor));
  code.replaceChildren(fragment);
}


export function example(parent, label) {
  const box = make("example").firstElementChild;
  $(box,"h2").append(" · " + label);
  copyButton($(box,"button"), $(box,"code"), $(box,".clipboard"));
  parent.append(box);
  return (data, missing = "") => {
    const {code,note} = python(data);
    $(box,".note").textContent = [missing,...note].join(" ");
    highlight($(box,"code"), code);
  };
}
