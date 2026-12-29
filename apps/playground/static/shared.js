export const $ = (el, selector) => el.querySelector(selector);
export const make = id => document.getElementById(id).content.cloneNode(true);

export function element(tag, text = "", className = "") {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = text;
  return node;
}

export function button(text, handler, className = "action") {
  const node = element("button", text, className);
  node.onclick = handler;
  return node;
}

export function field(label, value, type = "text") {
  const node = element("label", label, "field");
  const input = document.createElement("input");
  input.type = type;
  if (type === "checkbox") input.checked = value;
  else input.value = value;
  node.append(input);
  return node;
}

export function notice(el, message) {
  el.textContent = message;
  el.hidden = !message;
}


export let config;
export async function configure() {
  const response = await fetch("/config");
  if (!response.ok) throw Error("无法读取本地配置。");
  config = await response.json();
  const timer = setInterval(() => post("keep").catch(() => {}), 60000);
  window.addEventListener("pagehide", event => {
    if (event.persisted) return;
    clearInterval(timer);
    post("leave").catch(() => {});
  });
}

export class Interrupted extends Error {}
export async function post(operation, payload = {}) {
  let response;
  try {
    response = await fetch("/" + operation, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({...payload, session:config.session}),
      keepalive: operation === "leave"
    });
  } catch {
    throw new Interrupted("连接中断，结果未确认。请检查应用后再试。");
  }
  if (response.status === 413) throw Error("文件过大。请选择不超过 16 MiB 的录音。");
  const result = await response.json().catch(() => null);
  if (!result) throw new Interrupted("未收到完整结果，请核对应用状态。");
  if (!response.ok) throw Error(result.error);
  return result;
}

export function download(blob, name) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 30000);
}

export function modal(title, body, label, submit, dispose = () => {}) {
  const dialog = document.querySelector("dialog");
  const confirm = $(dialog, ".confirm");
  for (const audio of document.querySelectorAll("audio")) audio.pause();
  const error = $(dialog, ".error");
  $(dialog, "h2").textContent = title;
  $(dialog, ".body").replaceChildren(body);
  notice(error, "");
  confirm.textContent = label;
  confirm.disabled = false;
  const cancel = $(dialog, ".cancel");
  cancel.onclick = () => dialog.close();
  dialog.oncancel = event => { if (cancel.disabled) event.preventDefault(); };
  dialog.addEventListener("close", () => {
    dispose();
    if (dialog.open) return;
    $(dialog, ".body").replaceChildren();
    confirm.onclick = null;
  }, {once:true});
  confirm.onclick = async () => {
    const inputs = [...dialog.querySelectorAll("input,button")].filter(el => !el.disabled);
    inputs.forEach(el => el.disabled = true);
    notice(error, "");
    try {
      await submit();
      dialog.close();
    } catch (err) {
      notice(error, err.message);
    } finally {
      inputs.forEach(el => el.disabled = false);
    }
  };
  dialog.showModal();
  return {dialog, confirm, error};
}

export function copyButton(button, source, feedback) {
  let timer;
  button.onclick = async () => {
    clearTimeout(timer);
    try {
      await navigator.clipboard.writeText(source.textContent);
      notice(feedback, "已复制到剪贴板");
      timer = setTimeout(() => notice(feedback, ""), 2200);
    } catch {
      const selection = window.getSelection();
      selection.selectAllChildren(source);
      notice(feedback, "请使用 Ctrl+C 或系统复制操作。");
    }
  };
}
