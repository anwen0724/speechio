import {$, button, element, make, field, modal, notice, post, configure, config, copyButton, download} from "./shared.js";
import {player, pauseAll, time, uploader, decode, asBase64, release} from "./audio.js";
import {example} from "./examples.js";
import {Library} from "./library.js";

const root = id => document.getElementById(id);
const tasks = {};
const speechDevice = () => $(root("tts"), "select").value;
const library = new Library(selectVoice, speechDevice);
const pages = ["asr","tts","voice","design","clone"];
const positions = new Map();
let active;
let running;
const held = new Set();

function navigate() {
  const id = pages.includes(location.hash.slice(1)) ? location.hash.slice(1) : "asr";
  const article = ["asr","tts"].includes(id) ? id : "voice";
  if (active) positions.set(active, window.scrollY);
  active = id;
  pauseAll();
  library.stopSamples();
  for (const name of ["asr","tts","voice"]) root(name).hidden = name !== article;
  root("library").hidden = id !== "voice";
  for (const name of ["design","clone"]) root(name).hidden = id !== name;
  document.querySelectorAll("nav a,.tabs a").forEach(a => {
    const selected = a.hash === "#" + (a.closest("nav") ? article : id);
    if (selected) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
  window.scrollTo(0, positions.get(id) || 0);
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

function selectVoice(explicit) {
  const task = tasks.tts;
  const voice = library.selected;
  root("selection").textContent = voice?.name || "不指定音色";
  root("restriction").textContent = !voice ? "每次生成可能使用不同的声音。" :
    voice.unavailable ? "音色已失效，请重新选择。" : voice.token ? "临时音色 · 仅本次会话可用" : "已保存到本机";
  if (explicit) {
    task.changed();
    go("tts",$(task.el,"summary"));
    collect();
  } else task.refresh();
}

function collect() {
  const live = new Set([library.selection?.token,tasks.clone?.retry,tasks.tts?.submitting]);
  for (const task of Object.values(tasks)) {
    for (const item of task.records) {
      live.add(item.data.token);
      live.add(item.token);
      live.add(item.retry);
      live.add(item.preview?.token);
    }
  }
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
  const data = {mode:task.id, text:get("text").value, steps:Number(get("steps").value), device:speechDevice()};
  let paired = false;
  if (task.id === "clone") {
    data.material = {...source(),reference:get("reference").value};
    paired = !!data.material.reference;
  } else if (task.id === "design") {
    data.description = get("description").value;
  } else {
    const voice = library.selected;
    data.choice = !voice ? "plain" : voice.token ? "temporary" : "saved";
    data.name = voice?.name || "不指定音色";
    data.id = voice?.id;
    data.token = voice?.token;
    data.material = voice?.material;
    data.paired = paired = !!voice?.paired;
  }
  if (!paired) data.instruction = get("instruction").value;
  return data;
}

function refresh(task) {
  const {el,id} = task;
  const data = snapshot(task);
  const controls = $(el,".controls");
  controls.querySelectorAll("input:not(.timeline input), textarea, select, button:not(.round)").forEach(node => {
    node.disabled = !!task.busy;
  });
  let missing = "";
  if (id !== "asr") {
    const restricted = data.instruction === undefined;
    $(el,".no-instruction").hidden = !restricted;
    $(el,"[name=instruction]").disabled = !!task.busy || restricted;
    $(el,"output").value = data.steps;
    if (!data.text.trim()) missing = "请填写" + (id === "tts" ? "待合成文本。" : "试听文本。");
    if (id === "design" && !data.description.trim()) missing = "请先描述希望听到的声音。";
    if (id === "tts" && library.selected?.unavailable) missing = "请改选可用音色，或明确选择不指定音色。";
    if (id === "clone" && data.material.reference && !data.material.reference.trim()) missing = "请填写参考文本或完全清空。";
    if (data.instruction && !data.instruction.trim()) missing = "请填写表达指令或完全清空。";
  }
  if (id === "clone" || id === "asr") {
    const ready = task.recording && !task.reading;
    if (!ready) missing = task.reading ? "请等待录音检查完成。" : "";
    else if (task.recording.channels > 1 && !$(el,"[name=mix]").checked) missing = "请先允许混音或使用单声道录音。";
    if (id === "clone") $(el,".suggest").disabled = !!task.busy || !ready ||
      (task.recording.channels > 1 && !data.material.mix);
  }
  const primary = $(controls,".primary");
  const needsFile = (id === "asr" || id === "clone") && !task.recording;
  primary.disabled = !!missing || !!task.busy || needsFile;
  const labels = {asr:"开始识别", tts:"生成语音", clone:task.retry ? "重新试听" : "生成试听", design:"生成试听"};
  primary.firstChild.textContent = task.busy ? "处理中…" : labels[id];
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
    const target = tasks.clone;
    const check = field("同时带入识别正文，作为待核对的参考文本",false,"checkbox");
    check.className = "check";
    check.prepend($(check,"input"));
    const body = element("div","","stack");
    body.append(element("p","将替换克隆区的录音和参考文本。仅带录音时清空参考文本，重新确认混音。"),check);
    modal("将录音用于克隆",body,"带入录音",() => {
      if (target.busy || target.reading) throw Error("请等克隆区当前操作完成。");
      if (recording.meta.duration < .16) throw Error("参考录音至少需要 0.16 秒。");
      target.adopt(recording.file,recording.meta);
      const input = $(target.el,"[name=reference]");
      if ($(check,"input").checked) input.value = result.text;
      target.changed();
      requestAnimationFrame(() => go("clone",input));
    });
  };
  $(transcript,".example")?.remove();
  example(transcript,"本次识别")(data);
}

function init(id) {
  const el = root(id);
  const task = {el,id,records:[],number:0,revision:0,refresh:() => refresh(task),replaced:() => resetSource(task)};
  tasks[id] = task;
  const controls = $(el,".controls");
  if (id !== "asr") {
    if (id !== "tts") {
      const label = element("label","试听文本","field");
      const script = element("textarea","沿着海边的小径一直往前走，穿过那片松林，就能看见白色的灯塔。");
      script.rows = 3;
      script.name = "text";
      script.maxLength = 8192;
      label.append(script);
      controls.append(label);
    }
    controls.append(make("speech"));
    const workspace = id === "tts" ? $(el,".workspace") : el;
    workspace.append(make("results"));
    $(el,".result h2").textContent = id === "tts" ? "合成结果" : "试听结果";
    $(el,".history h2").textContent = id === "tts" ? "本次生成记录" : "本次试听";
  }
  if (id === "asr" || id === "clone") uploader(task);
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
    if (event.target.type === "file" || event.target.closest(".player")) return;
    if (id === "clone" && ["mix","reference"].includes(event.target.name)) {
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
  const {file,token,paired,...meta} = result;
  const blob = decode(file);
  const n = original?.n ?? ++task.number;
  const item = {n,data,blob,meta,token,paired,filename:(original ? "preview" : task.id) + "-" + n + ".wav"};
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
  const source = task.id === "clone" ? "音色克隆" : "音色设计 · 从试听克隆";
  const actions = element("div","","actions");
  actions.append(button("临时用于合成",() => library.select({
    token:item.token,paired:item.paired,name:"临时音色 · " + source + " " + item.n,
    material:item.data.material
  }),"choose"),button("保存音色",() => library.save({...item,source},$(task.el,".feedback"))));
  box.append(actions);
}

function extract(task,item) {
  const body = field("复听文本",item.sentence || "远处的灯光亮了起来，海风吹过安静的街道。");
  body.prepend(element("p","将从选中的第 " + item.n + " 段试听录音克隆音色。声音可能发生变化，请换一句话复听后再保存。","hint"));
  modal(item.retry ? "使用已提取的音色复听" : "从所选试听提取音色",body,"确认复听",() => {
    const sentence = $(body,"input").value;
    if (!sentence.trim()) throw Error("请填写复听文本。");
    item.sentence = sentence;
    submit(task, item);
  });
}

function restore(task,item) {
  modal("恢复第 " + item.n + " 段",element("p","将替换文稿、音色、表达指令、采样步数和合成设备。不重新生成。"),"恢复文稿和设置",async () => {
    if (task.busy) throw Error("请等本次合成结束。");
    const {data} = item;
    await library.refresh();
    const el = task.el;
    $(el,"textarea").value = data.text;
    $(el,"[name=instruction]").value = data.instruction || "";
    $(el,"[name=steps]").value = data.steps;
    setDevice(data.device);
    library.selection = data.choice === "plain" ? null : {
      name:data.name,id:data.id,token:data.token,material:data.material,paired:data.paired
    };
    selectVoice(false);
    task.changed();
    collect();
    requestAnimationFrame(() => $(el,"textarea").focus());
  });
}

function clear(box) {
  box.querySelectorAll(".generated").forEach(release);
  box.replaceChildren();
}

function showRecord(task,item) {
  const box = $(task.el,".current");
  clear(box);
  task.current = item;
  task.hasResult = !!item;
  $(task.el,".empty").hidden = !!item;
  $(task.el,".previous").hidden = true;
  notice($(task.el,".feedback"),"");
  if (item) {
    const title = "第 " + item.n + " 段 · " + (item.data.name || (task.id === "design" ? "原试听" : "克隆试听"));
    renderClip(box,item,title);
    if (task.id === "clone") offer(task,box,item);
    if (task.id === "design") {
      if (item.meta.duration < .16 || item.meta.duration > 30) {
        box.append(element("p","不符合 0.16–30 秒的参考录音时长，仍可下载。","hint"));
      } else {
        box.append(button(item.retry || item.preview ? "换句复听" : "从本段提取音色",() => extract(task,item),"choose"));
      }
      if (item.preview) {
        renderClip(box,item.preview,"用提取的音色复听");
        offer(task,box,item.preview);
      }
    }
  }
  const list = $(task.el,".records");
  list.replaceChildren();
  $(task.el,".history").hidden = !task.records.length;
  for (const row of task.records) {
    const entry = element("div","","entry");
    const head = element("div","","row");
    head.append(element("strong","第 " + row.n + " 段 · " + time(row.meta.duration)),
      element("span",row.data.name || row.data.description || (row.paired ? "带参考文本" : "仅参考录音"),"hint"));
    const actions = element("div","","actions");
    const listen = button(row === item ? "当前 · 回听" : "回听",() => {
      if (task.current !== row) showRecord(task,row);
      const play = $(box,".round");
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
        task.refresh();
        if (task.current === row) showRecord(task,null);
        else {
          entry.remove();
          $(task.el,".history").hidden = !task.records.length;
        }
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
    const used = Object.values(tasks).flatMap(t => t.records)
      .reduce((sum,r) => sum + r.blob.size + (r.preview?.blob.size || 0),0);
    if (used + 64 * 1024**2 > 256 * 1024**2) throw Error("请先下载并移除不再需要的记录。");
    task.submitting = data.token;
    let route = id;
    let payload = {text:data.text, instruction:data.instruction, device:data.device, steps:data.steps};
    if (id === "clone" || original) {
      if (original) {
        data.text = original.sentence;
        data.material = {filename:original.filename};
        data.mode = "clone";
        delete data.description;
        delete data.instruction;
        payload.text = data.text;
        delete payload.instruction;
      }
      const retry = original ? original.retry || original.preview?.token : task.retry;
      if (retry) {
        route = "preview";
        payload.token = retry;
      } else {
        route = "clone";
        Object.assign(payload,data.material,{file:await asBase64(original ? original.blob : task.recording.file),from_design:!!original});
      }
    } else if (id === "tts") {
      Object.assign(payload,{choice:data.choice,id:data.id,token:data.token});
    } else payload.description = data.description;
    const result = await post(route,payload);
    if (result.retry) {
      held.add(result.retry);
      (original || task).retry = result.retry;
      throw Error("已提取音色，试听未完成。可只重试试听。" + result.reason);
    }
    const item = record(task,data,result,original);
    if (original) {
      original.preview = item;
      original.retry = null;
      if (task.current === original) showRecord(task,original);
    } else {
      if (id === "clone") task.retry = item.token;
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
    if (input.value) modal("采用识别结果",element("p","将替换现有参考文本。"),"替换",adopt);
    else adopt();
  };
}

function setDevice(value) {
  for (const id of ["tts","voice"]) $(root(id),"select").value = value;
  for (const id of ["tts","clone","design"]) tasks[id]?.changed();
}

async function start() {
  const status = root("boot");
  try {
    await configure();
    for (const id of ["asr","tts","voice"]) {
      const intro = $(root(id),".intro");
      intro.append(make("settings"));
      const model = config.models[id === "asr" ? id : "tts"];
      $(intro,".model").textContent = model.id.split("/").at(-1);
      const device = $(intro,"select");
      for (const value of model.devices) device.add(new Option(value.toUpperCase(), value));
      device.value = config.device;
      device.onchange = () => id === "asr" ? tasks.asr.changed() : setDevice(device.value);
    }
    for (const id of ["asr","tts","design","clone"]) init(id);
    referenceText(tasks.clone);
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
