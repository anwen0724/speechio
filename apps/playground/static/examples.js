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
  let selection = "";
  if (data.choice === "saved") {
    imports += ", VoiceData";
    note.push("先从音色库导出「" + data.name + "」，命名为 voice.siov。");
    selection = 'voice=VoiceData("voice.siov")';
  } else if (data.material) {
    imports += ", VoiceReference";
    const text = recording.reference ? ", text=" + q(recording.reference) : "";
    preparation = "reference = VoiceReference(" + q(file) + text + mix + ")\n";
    if (data.choice === "reference") {
      selection = "reference=reference";
    } else {
      imports += ", VoiceData, create_voice";
      preparation += "voice = create_voice(model=model, reference=reference)\n" +
        'voice.save("created.siov")\n';
      selection = 'voice=VoiceData("created.siov")';
      note.push("会写入 created.siov（可复现声音）。");
    }
  }
  const output = file.toLowerCase() === "speechio.wav" ? "speechio-out.wav" : "speechio.wav";
  note.push("写入 " + output + "，请避免覆盖同名文件。");
  const code = "from speechio import " + imports + "\n\n" + setup + preparation +
    "audio = synthesize(\n    " + q(data.text) + ",\n    model=model," +
    (selection ? "\n    " + selection + "," : "") +
    (data.description ? "\n    description=" + q(data.description) + "," : "") +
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
