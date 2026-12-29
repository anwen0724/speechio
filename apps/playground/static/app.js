import {$, button, element, make, field, modal, notice, post, configure, config, copyButton, download} from "./shared.js";
import {player, pauseAll, time, uploader, decode, asBase64, release} from "./audio.js";
import {example} from "./examples.js";
import {Library} from "./library.js";

const root = id => document.getElementById(id);
const tasks = {};
const speechDevice = () => $(root("tts"), "select").value;
const library = new Library(selectVoice, speechDevice, maySelect, temporaryVoices);
const pages = ["asr","tts","voice","create"];
const positions = new Map();
let active;
let running;
const held = new Set();

function navigate() {
  const id = pages.includes(location.hash.slice(1)) ? location.hash.slice(1) : "asr";
  if (active) positions.set(active, window.scrollY);
  active = id;
  pauseAll();
  library.stopSamples();
  for (const name of pages) root(name).hidden = name !== id;
  document.querySelectorAll("nav a").forEach(a => {
    if (a.hash === "#" + (id === "create" ? "voice" : id)) a.setAttribute("aria-current","page");
    else a.removeAttribute("aria-current");
  });
  window.scrollTo(0, positions.get(id) || 0);
  if (id === "tts" && $(root("tts"),".choices").open) library.draw($(root("tts"),".choices"));
  if (id === "voice" || id === "tts") library.refresh();
}

function go(id, target) {
  if (active !== id) {
    history.pushState(null,"","#" + id);
    navigate();
  }
  target.focus();
  target.scrollIntoView({block:"center"});
}

function returnTo(id) {
  const link = $(root("create"),".back");
  link.href = "#" + id;
  link.textContent = "← 返回" + {asr:"识别",tts:"合成",voice:"音色库"}[id];
}

function allowReplacement(task, controls) {
  const {el} = task;
  const changes = [];
  if (task.recording && (controls || $(el,"[name=reference]").value || task.retry))
    changes.push("移除原参考音频及其参考文本和混音选择");
  if (task.id === "tts" && library.selected) changes.push("替换当前音色");
  for (const [key,label] of [["description","声音描述"],["instruction","表达指令"]]) {
    const input = $(el,"[name=" + key + "]");
    if (controls && !controls[key] && input.value && !input.disabled)
      changes.push("停用" + label + "（保留草稿）");
  }
  return !changes.length || window.confirm("将" + changes.join("，并") + "。是否继续？");
}

function maySelect(item) {
  const task = tasks.tts;
  if (task.busy || task.reading) {
    window.alert("合成页正在处理，请稍后再选用音色。");
    return false;
  }
  if (item && !allowReplacement(task, item.controls)) return false;
  if (task.recording) task.clearRecording();
  return true;
}

function selectVoice(explicit) {
  const task = tasks.tts;
  if (explicit) {
    task.changed();
    go("tts",$(task.el,".choices summary"));
    collect();
  } else task.refresh();
}

function temporary(item) {
  const source = item.data.fromDesign ? "音色设计 · 从试听克隆" : "音色克隆";
  return {token:item.token,paired:item.paired,controls:item.controls,source,
    name:"临时音色 · 试听 " + item.n, material:item.data.material,
    blob:item.blob,meta:item.meta,has_sample:true};
}

function temporaryVoices() {
  const choices = new Map();
  for (const row of tasks.create.records) {
    const item = row.preview || row;
    if (item.token) choices.set(item.token,temporary(item));
  }
  const selected = library.selection;
  if (selected?.token) choices.set(selected.token,selected);
  return choices.values();
}

function collect() {
  const live = new Set([library.selection?.token,tasks.create?.retry,tasks.tts?.submitting]);
  for (const task of Object.values(tasks)) {
    for (const item of task.records) {
      live.add(item.data.token);
      live.add(item.token);
      live.add(item.retry);
      live.add(item.preview?.token);
    }
  }
  const choices = $(root("tts"),".choices");
  if (choices.open && active !== "tts") library.draw(choices);
  const discard = [...held].filter(key => !live.has(key));
  if (discard.length) {
    discard.forEach(key => held.delete(key));
    post("keep",{discard}).catch(() => {});
  }
}

function snapshot(task) {
  const get = name => $(task.el,"[name=" + name + "]");
  const source = () => ({filename:task.recording?.name, mix:get("mix").checked});
  if (task.id === "asr") {
    return {...source(),asr:true,device:get("device").value,language:get("language").value,timing:get("timing").checked};
  }
  const mode = task.id === "tts" ? "tts" : task.recording ? "clone" : "design";
  const data = {mode,text:get("text").value, steps:Number(get("steps").value), device:speechDevice()};
  const voice = task.id === "tts" && library.selected;
  let allowed = config.sound.plain;
  if (task.recording) {
    data.material = {...source(),reference:get("reference").value};
    data.recording = task.recording;
    allowed = data.material.reference ? config.sound.paired : config.sound.reference;
  } else if (voice) {
    allowed = voice.controls || config.sound.paired;
    data.voice = voice;
    data.token = voice.token;
    data.material = voice.material;
  }
  if (allowed.instruction) data.instruction = get("instruction").value;
  if (allowed.description) data.description = get("description").value;
  if (mode === "tts") {
    data.choice = task.recording ? "reference" : !voice ? "plain" : voice.token ? "temporary" : "saved";
    data.name = voice?.name || (task.recording ? "参考音频 · " + task.recording.name :
      data.description ? "声音描述 · " + data.description : "不指定音色");
  }
  return data;
}

function soundState(task,data) {
  const {el,id,recording} = task;
  const voice = data.voice;
  if (id === "tts") {
    root("selection").textContent = voice?.name || "";
    $(el,".selected").hidden = !voice;
    const hint = voice ? (voice.unavailable ? "音色已失效，请重新选择。" :
      voice.token ? "临时音色 · 仅本次会话可用" : "已保存到本机") :
      recording || data.description ? "" : "不指定声音时，每次生成的声音可能不同。";
    notice(root("restriction"),hint);
  }
  $(el,".material").hidden = !recording;
  $(el,".upload-hint").hidden = !!recording || !!voice;
  if (id === "create") {
    $(el,".sound h2").textContent = recording ? "参考音频" : "声音描述";
    $(el,".description span").textContent = recording ? "声音描述（草稿）" : "";
    if (!task.current) {
      $(el,".result h2").textContent = recording ? "音色试听" : "试听对比";
      $(el,".empty").lastChild.textContent = recording ?
        "创建后，可在这里对比原录音和用新音色朗读的语音。" :
        "按描述生成几段试听，选中满意的一段再创建音色。";
    }
  }
  $(el,".sound").classList.toggle("attached",!!recording);
  for (const key of ["description","instruction"]) {
    const disabled = data[key] === undefined;
    $(el,".no-" + key).hidden = !disabled;
    const input = $(el,"[name=" + key + "]");
    input.disabled = !!task.busy || disabled;
    if (key === "description") $(el,".description").hidden = disabled && !input.value;
  }
  $(el,"output").value = data.steps;
  const mix = recording?.channels > 1 && !data.material.mix;
  $(el,".suggest").disabled = !!task.busy || !!task.reading || !recording || mix;
  if (voice?.unavailable) return "请移除失效音色或改选可用音色。";
  if (data.mode === "design" && !data.description?.trim()) return "请先描述声音或添加参考音频。";
  if (!data.text.trim()) return "请填写" + (id === "tts" ? "待合成文本。" : "试听文本。");
  if (recording && data.material.reference && !data.material.reference.trim()) return "请填写参考文本或完全清空。";
  if (data.description && !data.description.trim()) return "请填写声音描述或完全清空。";
  if (data.instruction && !data.instruction.trim()) return "请填写表达指令或完全清空。";
  return "";
}

function refresh(task) {
  const {el,id} = task;
  const data = snapshot(task);
  const controls = $(el,".controls");
  controls.querySelectorAll("input:not(.timeline input), textarea, select, button:not(.round)").forEach(node => {
    node.disabled = !!task.busy;
  });
  let missing = id === "asr" ? "" : soundState(task,data);
  if (task.reading) missing = "请等待录音检查完成。";
  else if (task.recording?.channels > 1 && !$(el,"[name=mix]").checked) missing = "请先允许混音或使用单声道录音。";
  const primary = $(controls,".primary");
  const needsFile = id === "asr" && !task.recording;
  primary.disabled = !!missing || !!task.busy || needsFile;
  const labels = {asr:"开始识别", tts:"生成语音", clone:task.retry ? "重新试听" : "创建并试听", design:"生成试听"};
  primary.firstChild.textContent = task.busy ? "处理中…" : labels[data.mode || id];
  notice($(controls,".required"),missing);
  task.example(data,needsFile ? "请替换示例中的 speech.wav。" : missing);
}

function resetSource(task) {
  task.retry = null;
  if (task.id === "asr") {
    task.hasResult = false;
    $(task.el,".transcript").hidden = true;
    $(task.el,".transcript .example")?.remove();
    $(task.el,".transcript .text").textContent = "";
    $(task.el,".units").replaceChildren();
    for (const action of task.el.querySelectorAll(".transcript .actions button")) action.onclick = null;
    $(task.el,".result .copy").hidden = true;
    $(task.el,".empty").hidden = false;
    $(task.el,".previous").hidden = true;
  } else {
    if (task.id === "tts" && task.recording) {
      library.selection = null;
      $(task.el,".choices").open = false;
    }
    $(task.el,".caption").open = false;
    $(task.el,"[name=reference]").value = "";
    $(task.el,".suggestion").hidden = true;
    collect();
  }
}

function showTranscript(task, result, data) {
  const {el,recording} = task;
  const transcript = $(el,".transcript");
  transcript.hidden = false;
  const text = $(transcript,".text");
  text.textContent = result.text || "未识别到语音。请试听或更换录音。";
  $(el,".result .copy").hidden = $(transcript,".actions").hidden = !result.text;
  $(transcript,".info").textContent = result.language ? "识别语言：" + result.language : "";
  $(transcript,"details").hidden = !result.text || !result.units.length;
  $(transcript,"summary").textContent = "时间信息 · 毫秒 · " + result.source;
  const list = $(transcript,".units");
  list.replaceChildren();
  for (const [word,start,end] of result.units) {
    const unit = button(word,() => {
      const audio = $(el,"audio");
      audio.currentTime = start/1000;
      if (audio.paused) $(el,".round").click();
      for (const sibling of list.children) sibling.setAttribute("aria-pressed",String(sibling === unit));
    },"unit");
    unit.append(element("small",start + "–" + end));
    list.append(unit);
  }
  $(transcript,".txt").onclick = () => download(new Blob([result.text],{type:"text/plain;charset=utf-8"}),"transcript.txt");
  $(transcript,".toText").onclick = () => {
    const target = tasks.tts;
    const input = $(target.el,"textarea");
    modal("将识别正文用于合成",element("p","将替换待合成文本，保留音色、表达设置和已有配音。"),"带入文稿",() => {
      if (target.busy) throw Error("请等合成结束后再转交。");
      input.value = result.text;
      target.changed();
      requestAnimationFrame(() => go("tts",input));
    });
  };
  $(transcript,".toClone").onclick = () => {
    const target = tasks.create;
    const check = field("同时带入识别正文，作为待核对的参考文本",false,"checkbox");
    check.className = "check";
    check.prepend($(check,"input"));
    const body = element("div","","stack");
    body.append(element("p","将替换创建工作区的参考材料并重新确认混音。声音描述将停用；带入正文时表达指令也会停用。草稿保留。"),check);
    modal("将录音用于创建音色",body,"带入录音",() => {
      if (target.busy || target.reading) throw Error("请等创建工作区当前操作完成。");
      const {min,max} = config.sound;
      if (recording.meta.duration < min || recording.meta.duration > max)
        throw Error("参考录音需为 " + min + " 至 " + max + " 秒。");
      enterCreation("asr",recording,{reference:$(check,"input").checked ? result.text : ""});
    });
  };
  $(transcript,".example")?.remove();
  example(transcript,"本次识别")(data);
}

function enterCreation(origin,recording,material = {}) {
  const task = tasks.create;
  const {el} = task;
  task.adopt(recording.file,recording.meta);
  $(el,"[name=mix]").checked = !!material.mix;
  $(el,"[name=reference]").value = material.reference || "";
  $(el,".caption").open = !!material.reference;
  task.changed();
  returnTo(origin);
  positions.set("create",0);
  requestAnimationFrame(() => go("create",$(el,material.reference ? "[name=reference]" : ".round")));
}

function transfer(recording,material) {
  const task = tasks.create;
  if (task.busy || task.reading) {
    notice($(root("tts"),".controls > .error"),"请等创建工作区当前操作完成后再转交。");
    return;
  }
  if (allowReplacement(task,material?.reference ? config.sound.paired : config.sound.reference))
    enterCreation("tts",recording,material);
}

function setupSound(task) {
  const {el,id} = task;
  const sound = $(el,".sound");
  sound.prepend(make("sound"));
  task.allowReplacement = controls => allowReplacement(task,controls);
  if (id === "tts") {
    $(sound,".source").after($(sound,".choices"),$(sound,".selected"),root("restriction"));
    $(el,".remove-voice").onclick = () => library.select(null);
    $(el,".material").append(button("用参考音频创建音色",() => transfer(task.recording,snapshot(task).material)));
  }
  const controls = $(el,".controls");
  controls.append(make("speech"));
  const steps = $(el,"[name=steps]");
  [steps.min,steps.max] = config.sound.steps;
  steps.value = config.sound.defaultSteps;
  $(el,".workspace").append(make("results"));
  $(el,".result h2").textContent = id === "tts" ? "合成结果" : "试听结果";
  $(el,".history h2").textContent = id === "tts" ? "本次生成记录" : "本次试听";
  if (id === "create") {
    $(el,"[name=description]").setAttribute("aria-label","声音描述");
    $(el,"[name=description]").rows = 3;
  }
  referenceText(task);
}

function init(id) {
  const el = root(id);
  const task = {el,id,records:[],number:0,revision:0,refresh:() => refresh(task),replaced:() => resetSource(task)};
  tasks[id] = task;
  const controls = $(el,".controls");
  if (id !== "asr") setupSound(task);
  uploader(task);
  if (id === "asr") {
    const feedback = element("p","","info");
    feedback.setAttribute("role","status");
    $(el,".transcript").append(feedback);
    copyButton($(el,".result .copy"),$(el,".text"),feedback);
  }
  task.example = example(controls,"当前设置");
  task.changed = () => {
    task.revision++;
    if (task.hasResult) $(el,".previous").hidden = false;
    notice($(el,".controls > .error"),"");
    task.refresh();
  };
  controls.oninput = event => {
    if (["file","search"].includes(event.target.type) || event.target.closest(".player")) return;
    if (id !== "asr" && ["mix","reference"].includes(event.target.name)) {
      task.retry = null;
      if (event.target.name === "mix") $(el,".suggestion").hidden = true;
      collect();
    }
    task.changed();
  };
  $(controls,".primary").onclick = () => submit(task);
  task.refresh();
}

// A result owns its immutable submission snapshot. Selecting a row never edits the form.
function record(task, data, result, original) {
  const {file,token,paired,controls,...meta} = result;
  const blob = decode(file);
  const n = original?.n ?? ++task.number;
  const item = {n,data,blob,meta,token,paired,controls,filename:(original ? "preview" : task.id) + "-" + n + ".wav"};
  if (token) held.add(token);
  return item;
}

function renderClip(box,item,label) {
  const head = element("div","","row");
  const save = button("下载 WAV",() => download(item.blob,item.filename));
  head.append(element("strong",label),save);
  const area = element("div","","generated");
  box.append(head,element("p",item.data.text,"excerpt"),area);
  player(area,item.blob,item.meta);
  example(box,label)(item.data);
}

function offer(task,box,item) {
  const voice = temporary(item);
  const actions = element("div","","offer");
  actions.append(button("用于合成",() => library.select(voice),"choose"),
    button("保存音色",() => library.save({...item,source:voice.source},$(task.el,".feedback")),"emphasis"));
  box.append(actions,element("p","用于合成只在本次会话生效。保存到音色库后可跨会话复用。","hint"));
}

function extract(task,item) {
  const body = field("复听文本",item.sentence || "远处的灯光亮了起来，海风吹过安静的街道。");
  const reuse = item.retry || item.preview;
  body.prepend(element("p",reuse ? "复用试听 " + item.n + " 已创建的音色，不会重新提取。" :
    "将从试听 " + item.n + " 克隆音色。声音可能发生变化，请换一句话复听后再保存。","hint"));
  modal(reuse ? "使用已提取的音色复听" : "从所选试听创建音色",body,"确认复听",() => {
    const sentence = $(body,"input").value;
    if (!sentence.trim()) throw Error("请填写复听文本。");
    if (running) throw Error("请等待当前任务完成。");
    item.sentence = sentence;
    submit(task, item);
  });
}

function restore(task,item) {
  modal("恢复第 " + item.n + " 段",element("p","将替换文稿、声音（含参考材料和草稿）、表达指令、采样步数和合成设备。不重新生成。"),"恢复文稿和设置",async () => {
    if (task.busy || task.reading) throw Error("请等本次操作结束。");
    const {data} = item;
    await library.refresh();
    const el = task.el;
    $(el,"textarea").value = data.text;
    $(el,"[name=instruction]").value = data.instruction || "";
    $(el,"[name=steps]").value = data.steps;
    setDevice(data.device);
    $(el,"[name=description]").value = data.description || "";
    library.selection = data.voice || null;
    if (data.recording) {
      task.adopt(data.recording.file,data.recording.meta);
      $(el,"[name=mix]").checked = data.material.mix;
      $(el,"[name=reference]").value = data.material.reference;
      $(el,".caption").open = !!data.material.reference;
    } else task.clearRecording();
    task.changed();
    collect();
    requestAnimationFrame(() => $(el,"textarea").focus());
  });
}

function clear(box) {
  box.querySelectorAll(".generated").forEach(release);
  box.replaceChildren();
}

function clipWithVolume(box,item,title) {
  renderClip(box,item,title);
  const audio = $(box,"audio");
  const volume = field("音量",1,"range");
  volume.className = "volume";
  const slider = $(volume,"input");
  slider.max = 1;
  slider.step = 0.01;
  slider.value = audio.volume;
  slider.oninput = () => audio.volume = Number(slider.value);
  $(box,".player").append(volume);
  const {min,max} = config.sound;
  if (item.meta.duration < min || item.meta.duration > max) {
    box.append(element("p","不符合 " + min + "–" + max + " 秒的参考录音时长，仍可下载。","hint"));
    return;
  }
  box.append(button("用这段语音创建音色",() => {
    const file = new File([item.blob],item.filename,{type:"audio/wav"});
    transfer({file,meta:item.meta});
  },"choose"));
}

function compareTakes(task,box,item) {
  // Keep the selected take visible even when it predates the latest two.
  const takes = task.records.filter(row => row.data.mode === "design" && row !== item).slice(0,2);
  takes.push(item);
  for (const row of takes.sort((a,b) => b.n - a.n)) {
    const current = item === row;
    const take = element("div","","take");
    const head = element("div","","row");
    const label = "试听 " + row.n;
    head.append(element("strong",label + (current ? "  ✓ 已选中" : "")));
    if (current) {
      take.setAttribute("aria-current","true");
      head.append(button("下载 WAV",() => download(row.blob,row.filename)));
    } else {
      head.append(button("选择这段",() => {
        showRecord(task,row);
        $(box,"[aria-current] .round").focus();
      }));
    }
    const area = element("div","","generated");
    take.append(head,area);
    box.append(take);
    player(area,row.blob,row.meta);
  }
  const {min,max} = config.sound;
  if (item.meta.duration < min || item.meta.duration > max) {
    box.append(element("p","不符合 " + min + "–" + max + " 秒的参考录音时长，仍可下载。","hint"));
  } else if (item.preview) {
    renderClip(box,item.preview,"用提取的音色复听");
    box.append(button("换句复听",() => extract(task,item)));
    offer(task,box,item.preview);
  } else {
    box.append(element("p","VoxCPM2 需要从选中的语音克隆音色。创建后，可换句话对比复听。","hint"));
    box.append(button(item.retry ? "重试复听" : "从试听 " + item.n + " 创建音色",() => extract(task,item),"emphasis"));
  }
  example(box,"试听 " + item.n)(item.data);
}

function renderCurrent(task,item,box) {
  const title = $(task.el,".result h2");
  if (task.id === "tts") {
    clipWithVolume(box,item,"第 " + item.n + " 段 · " + item.data.name);
  } else if (item.data.mode === "design") {
    title.textContent = "试听对比";
    compareTakes(task,box,item);
  } else {
    title.textContent = "音色试听";
    const original = item.data.recording;
    const area = element("div","","generated original");
    box.append(element("strong","原录音 · " + original.name),area);
    player(area,original.file,original.meta);
    renderClip(box,item,"用新音色朗读 · 试听 " + item.n);
    offer(task,box,item);
  }
}

function showRecord(task,item) {
  const box = $(task.el,".current");
  clear(box);
  task.current = item;
  task.hasResult = !!item;
  $(task.el,".empty").hidden = !!item;
  $(task.el,".previous").hidden = true;
  notice($(task.el,".feedback"),"");
  if (item) renderCurrent(task,item,box);
  const list = $(task.el,".records");
  list.replaceChildren();
  $(task.el,".history").hidden = !task.records.length;
  for (const row of task.records) {
    const entry = element("div","","entry");
    if (row === item) entry.setAttribute("aria-current","true");
    const head = element("div","","row");
    head.append(element("strong","第 " + row.n + " 段 · " + time(row.meta.duration)),
      element("span",row.data.name || row.data.description || (row.paired ? "带参考文本" : "仅参考录音"),"hint"));
    const actions = element("div","","actions");
    const listen = button(row === item ? "当前 · 回听" : "回听",() => {
      if (task.current !== row) showRecord(task,row);
      const play = row.data.mode === "design" ? $(box,".take[aria-current] .round") :
        $(box,".generated:not(.original) .round");
      play.focus();
      play.click();
    });
    actions.append(listen,button("下载",() => download(row.blob,row.filename)));
    if (task.id === "tts") actions.append(button("恢复文稿和设置",() => restore(task,row)));
    actions.append(button("删除",() => {
      modal("删除第 " + row.n + " 段？",element("p","只移除此段及关联试听，不影响其他配音、音色和下载文件。"),"删除记录",() => {
        if (task.busy) throw Error("请等当前任务完成。");
        task.records.splice(task.records.indexOf(row),1);
        if (task.retry === row.token) task.retry = null;
        notice($(task.el,".feedback"),"已删除第 " + row.n + " 段。");
        if (task.current === row) showRecord(task,null);
        else if (task.current?.data.mode === "design") showRecord(task,task.current);
        else {
          entry.remove();
          $(task.el,".history").hidden = !task.records.length;
        }
        task.refresh();
        collect();
        requestAnimationFrame(() => $(task.el,".primary").focus());
      });
    },"danger"));
    entry.append(head,element("p",row.data.text,"excerpt"),actions);
    list.append(entry);
  }
}

async function execute(task, operation) {
  const {el} = task;
  const error = $(el,".controls > .error");
  if (running) {
    notice(error,"另一项任务正在处理，请稍后再提交。");
    return;
  }
  running = task;
  task.busy = true;
  const revision = task.revision;
  pauseAll();
  task.refresh();
  const progress = $(el,".progress");
  notice(error,"");
  if ($(el,".feedback")) notice($(el,".feedback"),"");
  if (task.hasResult) $(el,".previous").hidden = false;
  $(el,".empty").hidden = true;
  notice(progress,"正在处理… 首次加载模型可能需要一些时间。");
  try {
    await operation();
  } catch (err) {
    notice(error,err.message);
  } finally {
    notice(progress,"");
    $(el,".empty").hidden = task.hasResult;
    if (task.revision !== revision && task.hasResult) $(el,".previous").hidden = false;
    running = null;
    task.submitting = null;
    task.busy = false;
    task.refresh();
    collect();
  }
}

function submit(task, original = null) {
  const {el,id} = task;
  if (!original && $(el,".primary").disabled) return;
  execute(task, async () => {
    const data = snapshot(task);
    if (id === "asr") {
      const result = await post("asr",{...data,file:await asBase64(task.recording.file)});
      showTranscript(task,result,data);
      task.hasResult = true;
      $(el,".previous").hidden = true;
      return;
    }
    const blobs = new Set();
    for (const t of Object.values(tasks)) {
      for (const r of t.records) {
        blobs.add(r.blob);
        if (r.preview) blobs.add(r.preview.blob);
        if (r.data.recording) blobs.add(r.data.recording.file);
        if (r.data.voice?.blob) blobs.add(r.data.voice.blob);
      }
    }
    const used = [...blobs].reduce((sum,blob) => sum + blob.size,0);
    if (used + 64 * 1024**2 > 256 * 1024**2) throw Error("请先下载并移除不再需要的记录。");
    if (original) {
      data.text = original.sentence;
      data.material = {filename:original.filename};
      data.mode = "clone";
      data.fromDesign = true;
      delete data.recording;
      delete data.description;
      delete data.instruction;
    }
    task.submitting = data.token;
    let route = data.mode;
    const payload = {text:data.text,instruction:data.instruction,description:data.description,device:data.device,steps:data.steps};
    if (route === "tts") Object.assign(payload,{choice:data.choice,id:data.voice?.id,token:data.token});
    if (route === "clone" || data.choice === "reference") {
      const retry = original ? original.retry || original.preview?.token : task.retry;
      if (retry) {
        route = "preview";
        payload.token = retry;
      } else {
        payload.file = await asBase64(original ? original.blob : data.recording.file);
        payload.reference = data.material.reference;
        payload.mix = data.material.mix;
        if (original) payload.from_design = true;
      }
    }
    const result = await post(route,payload);
    if (result.retry) {
      held.add(result.retry);
      (original || task).retry = result.retry;
      if (original && task.current === original) {
        showRecord(task,original);
        $(el,".previous").hidden = false;
      }
      throw Error("已提取音色，试听未完成。可只重试试听。" + result.reason);
    }
    const item = record(task,data,result,original);
    if (original) {
      original.preview = item;
      original.retry = null;
      if (task.current === original) showRecord(task,original);
    } else {
      if (data.mode === "clone") task.retry = item.token;
      task.records.unshift(item);
      showRecord(task,item);
    }
    notice($(el,".feedback"),id === "tts" ? "已生成第 " + item.n + " 段。" : "第 " + item.n + " 段试听已生成。");
  });
}

function referenceText(task) {
  const {el} = task;
  const suggestion = $(el,".suggestion");
  $(el,".suggest").onclick = () => execute(task,async () => {
    suggestion.hidden = true;
    const asr = snapshot(tasks.asr);
    const result = await post("asr",{language:asr.language,device:asr.device,timing:false,
      file:await asBase64(task.recording.file),mix:$(el,"[name=mix]").checked});
    suggestion.hidden = !result.text;
    if (!result.text) throw Error("未识别到正文。请手工填写参考文本。");
    $(suggestion,".text").textContent = result.text;
  });
  $(el,".ignore").onclick = () => suggestion.hidden = true;
  $(el,".adopt").onclick = () => {
    const input = $(el,"[name=reference]");
    const adopt = () => {
      input.value = $(suggestion,".text").textContent;
      suggestion.hidden = true;
      input.dispatchEvent(new Event("input",{bubbles:true}));
    };
    const stopsInstruction = !config.sound.paired.instruction && $(el,"[name=instruction]").value;
    if (input.value || stopsInstruction) modal("采用识别结果",element("p","将填入识别正文，替换原参考文本。" +
      (stopsInstruction ? "表达指令将停用，草稿保留。" : "")),"采用",adopt);
    else adopt();
  };
}

function setDevice(value) {
  for (const id of ["tts","create","voice"]) $(root(id),"select").value = value;
  for (const id of ["tts","create"]) tasks[id]?.changed();
}

async function start() {
  const status = root("boot");
  try {
    await configure();
    for (const id of pages) {
      const intro = $(root(id),id === "voice" ? ".toolbar" : ".intro");
      intro.append(make("settings"));
      const model = config.models[id === "asr" ? id : "tts"];
      $(intro,".model").textContent = model.id.split("/").at(-1);
      const device = $(intro,"select");
      for (const value of model.devices) device.add(new Option(value.toUpperCase(), value));
      device.value = config.device;
      device.onchange = () => id === "asr" ? tasks.asr.changed() : setDevice(device.value);
    }
    for (const id of ["asr","tts","create"]) init(id);
    $(root("voice"),"a[href='#create']").onclick = () => returnTo("voice");
    selectVoice(false);
    history.scrollRestoration = "manual";
    window.addEventListener("hashchange",navigate);
    window.addEventListener("focus",() => library.refresh());
    window.addEventListener("pagehide",pauseAll);
    status.hidden = true;
    navigate();
    await library.refresh();
  } catch (error) {
    notice(status,"无法初始化应用。请检查本地配置并刷新页面。");
    console.error(error.name);
  }
}

start();
