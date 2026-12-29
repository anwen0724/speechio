import {$, button, element, field, notice, modal, post, download, Interrupted} from "./shared.js";
import {decode, player, release, asBase64} from "./audio.js";

const root = document.querySelector("#library");
const selector = document.querySelector(".choices");
const feedback = $(root, ".feedback");
const privacy = "音色数据可用于复现声音，带参考文本的音色还包含该文本。请限制文件访问。";
const limits = item => !item.controls.instruction ? "带参考文本，不支持表达指令" : "支持表达指令";
const bytes = item => item.has_sample ? "试听样音" : "暂无样音 · 生成试听";

export class Library {
  constructor(onChange, device, maySelect, temporary) {
    this.maySelect = maySelect;
    this.temporary = temporary;
    this.onChange = onChange;
    this.device = device;
    this.request = 0;
    this.items = [];
    this.selection = null;
    document.addEventListener("click", event => {
      const menu = $(root,"details[open]");
      if (menu && !menu.contains(event.target)) menu.open = false;
    });
    root.onkeydown = event => {
      const menu = $(root,"details[open]");
      if (event.key === "Escape" && menu) {
        menu.open = false;
        $(menu,"summary").focus();
      }
    };
    $(root, ".reload").onclick = () => this.refresh(true);
    $(root, ".import").onclick = () => this.import();
    $(root,"input").oninput = () => this.draw(root);
    $(selector,"input").oninput = () => this.draw(selector);
    selector.ontoggle = () => {
      if (selector.open) {
        this.draw(selector);
        this.refresh();
      } else this.stopSamples();
    };
  }

  stopSamples() {
    for (const sample of document.querySelectorAll(".catalog .sample")) {
      release(sample);
      sample.remove();
    }
  }

  select(item) {
    if (!this.maySelect(item)) return;
    this.selection = item;
    selector.open = false;
    this.onChange(true);
  }

  get selected() {
    const item = this.selection;
    if (!item?.id) return item;
    return this.items.find(v => v.id === item.id) || {...item, unavailable:true};
  }

  async refresh(force = false) {
    const request = ++this.request;
    try {
      const {items} = await post("list");
      if (request !== this.request) return;
      if (!force && this.loaded && !this.error && JSON.stringify(this.items) === JSON.stringify(items)) return;
      this.error = "";
      this.loaded = true;
      this.items = items;
    } catch (error) {
      if (request !== this.request) return;
      this.error = error.message;
      this.items = [];
    }
    $(root,".count").textContent = this.error ? "" : "本机已保存 " + this.items.length + " 个";
    this.draw(root);
    this.draw(selector);
    this.onChange(false);
  }

  draw(container) {
    const manage = container === root;
    const box = $(container, ".catalog");
    const query = $(container,"input").value.trim().toLowerCase();
    release(box);
    box.replaceChildren();
    const all = manage ? this.items : [...this.temporary(), ...this.items];
    const items = all.filter(item => item.name.toLowerCase().includes(query));
    if (this.error) {
      box.append(element("p",this.error,"error"), button("重新读取", () => this.refresh(true)));
    } else if (!items.length) {
      box.append(element("p", query ? "没有匹配的音色，请清空搜索或更换关键词。" :
        "尚无已保存音色。" + (manage ? "可创建新音色或导入 .siov 文件。" : "可前往音色库创建或导入。"), "empty"));
    }
    if (manage && items.length) {
      const headings = element("div","","columns headings");
      for (const label of ["音色","来源","使用限制","操作"]) headings.append(element("span",label));
      box.append(headings);
    }
    for (const item of items) {
      const row = element("div","","entry");
      const head = element("div","",manage ? "columns" : "row");
      const info = element("div","","identity");
      const title = element("div");
      const restriction = item.unavailable ? "已损坏或不兼容" : limits(item);
      title.append(element("strong",item.name), element("p",manage ? "VoxCPM2" :
        (item.token ? "本次会话" : "已保存") + " · " + restriction,"hint"));
      const actions = element("div","","actions");
      if (!item.unavailable) {
        const listen = button(bytes(item), () => this.listen(box, row, item),item.has_sample ? "audition" : "action");
        if (item.has_sample) {
          listen.textContent = "▶";
          listen.setAttribute("aria-label","试听 " + item.name);
        }
        info.append(listen);
        actions.append(button(manage ? "用于合成" : "选用", () => this.select(item), "choose"));
      }
      info.append(title);
      head.append(info);
      if (manage) {
        const source = item.source === "音色克隆" ? (item.paired ? "录音和参考文本" : "参考音频") : item.source;
        head.append(element("span",source),element("span",restriction,"hint"));
      }
      head.append(actions);
      row.append(head);
      if (manage) {
        const more = element("details");
        more.name = "voice-operations";
        const summary = element("summary","•••");
        summary.setAttribute("aria-label",item.name + " · 更多操作");
        summary.title = "更多操作";
        more.append(summary);
        const options = element("div","","actions");
        options.append(button("重命名", () => this.change(item,false)));
        if (!item.unavailable) options.append(button("导出 .siov", () => this.export(item)));
        options.append(button("删除", () => this.change(item,true),"danger"));
        options.onclick = () => more.open = false;
        more.append(options);
        actions.append(more);
      }
      box.append(row);
    }
  }

  async listen(box, row, item) {
    this.stopSamples();
    const area = element("div","","sample");
    row.append(area);
    if (item.token) {
      player(area,item.blob,item.meta);
      $(area,".round").click();
      return;
    }
    const progress = element("p",item.has_sample ? "读取样音…" : "正在生成临时试听，不会写入音色库。","hint");
    area.append(progress);
    try {
      const result = item.has_sample ? await post("sample",{id:item.id})
        : await post("tts",{choice:"saved", id:item.id, steps:10, device:this.device(), text:"明天早上，我们一起去看海。"});
      if (!area.isConnected || area.closest("[hidden]") || (box.closest(".choices") && !selector.open)) return;
      progress.remove();
      player(area,decode(result.file),result);
      $(area,".round").click();
    } catch (error) {
      progress.className = "error";
      progress.textContent = error.message;
    }
  }

  change(item, deleting) {
    const body = deleting ? element("p","删除本机的音色数据和关联样音，原选择将失效。已生成的配音及外部文件不受影响。") :
      field("音色名称", item.name);
    const title = deleting ? "删除音色" : "重命名";
    modal(title + "「" + item.name + "」",body,deleting ? "删除本机音色" : "确认修改",async () => {
      await post(deleting ? "delete" : "rename", {id:item.id, version:item.version, name:$(body,"input")?.value});
      await this.refresh(true);
      notice(feedback, deleting ? "已删除本机音色。" : "已更新音色名称。");
      requestAnimationFrame(() => $(root,"h2").focus());
    });
  }

  export(item) {
    modal("导出「" + item.name + "」",element("p",privacy + "只导出 .siov 文件，不包含样音。"),"下载 .siov",async () => {
      const result = await post("export",{id:item.id});
      download(decode(result.file,"application/octet-stream"), item.name + ".siov");
      notice(feedback,"已发起音色下载。");
    });
  }

  async commit(operation, token, name) {
    try {
      await post("save",{operation,token,name});
    } catch (error) {
      if (!(error instanceof Interrupted)) throw error;
      const result = await post("lookup",{operation});
      if (!result.id) throw Error("尚未查到保存记录。请核对列表，原样重试不会重复写入。");
    }
    $(root,"input").value = "";
    $(selector,"input").value = "";
    await this.refresh(true);
  }

  save(take, status) {
    const body = element("div","","stack");
    const name = field("本机名称","");
    const sample = element("div");
    body.append(element("p","VoxCPM2 · " + take.source + " · " + limits(take)),
      name,element("p","同时保存以下试听样音："),sample,element("p",privacy,"hint"));
    player(sample,take.blob,take.meta);
    const operation = crypto.randomUUID();
    modal("保存音色",body,"保存到本机",async () => {
      const value = $(name,"input").value.trim();
      await this.commit(operation,take.token,value);
      notice(status,"已保存「" + value + "」。可在合成页选择，当前文稿的音色未改变。");
    }, () => release(sample));
  }

  import() {
    const body = element("div","","stack");
    const file = field("选择可信来源的 .siov 文件（最多 1 MiB）","","file");
    const input = $(file,"input");
    input.accept = ".siov";
    const name = field("本机名称","");
    const info = element("p","文件只含音色数据，不含试听样音。","hint");
    const script = field("试听文本（可选）","明天早上，我们一起去看海。");
    const area = element("div");
    const preview = button("生成试听",listen);
    preview.disabled = true;
    body.append(file,info,name,script,preview,area,element("p",privacy,"hint"));
    const library = this;
    let current, operation;
    const tokens = [];
    const {dialog, error, confirm} = modal("导入音色",body,"直接导入，不含样音",async () => {
      const value = $(name,"input").value.trim();
      await this.commit(operation,current.token,value);
      notice(feedback,"已导入「" + value + "」。");
    }, () => {
      release(area);
      post("keep",{discard:tokens}).catch(() => {});
    });
    confirm.disabled = true;
    input.onchange = async () => {
      const chosen = input.files[0];
      if (!chosen) {
        current = null;
        confirm.disabled = preview.disabled = true;
        release(area);
        return;
      }
      release(area);
      current = null;
      operation = crypto.randomUUID();
      confirm.textContent = "直接导入，不含样音";
      preview.disabled = confirm.disabled = input.disabled = true;
      info.textContent = "正在检查音色文件…";
      notice(error,"");
      try {
        if (chosen.size > 1048576) throw Error("音色文件超过 1 MiB。");
        current = await post("open-file",{file:await asBase64(chosen)});
        if (!body.isConnected) {
          await post("keep",{discard:[current.token]});
          return;
        }
        if (tokens.length) post("keep",{discard:tokens.splice(0)}).catch(() => {});
        tokens.push(current.token);
        info.textContent = "VoxCPM2 · " + limits(current) + " · 文件不含样音";
        $(name,"input").value = chosen.name.replace(/\.siov$/i,"");
        preview.disabled = confirm.disabled = false;
      } catch (err) {
        if (!body.isConnected) return;
        info.textContent = "";
        notice(error,err.message);
      } finally { input.disabled = false; }
    };

    async function listen() {
      preview.disabled = confirm.disabled = input.disabled = true;
      const text = $(script,"input").value;
      $(script,"input").disabled = true;
      release(area);
      confirm.textContent = "直接导入，不含样音";
      current = {token:tokens[0]};
      if (tokens.length > 1) post("keep",{discard:tokens.splice(1)}).catch(() => {});
      notice(error,"");
      preview.textContent = "正在生成试听…";
      try {
        const result = await post("preview",{token:current.token, text, steps:10, device:library.device()});
        if (!dialog.open || !body.isConnected) {
          if (result.token) await post("keep",{discard:[result.token]});
          return;
        }
        if (result.retry) {
          if (result.incompatible) current = null;
          throw Error(result.reason);
        }
        tokens.push(result.token);
        current = result;
        player(area,decode(result.file),result);
        confirm.textContent = "导入并保存这段样音";
      } catch (err) {
        if (body.isConnected) notice(error,err.message);
      } finally {
        if (body.isConnected) {
          $(script,"input").disabled = false;
          input.disabled = false;
          preview.disabled = confirm.disabled = !current;
          preview.textContent = "生成试听";
        }
      }
    }
  }
}
