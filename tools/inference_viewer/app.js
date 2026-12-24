import { fitCanvas, layout, penAt } from "./paper.js";
import { createInkLayer, createPencil, makePng, paintPaper, parkedPencil } from "./scene.js";
import { clamp, mountSettings, settingsFrom } from "./settings.js";
import { createWritingSound } from "./sound.js";

const element = (id) => document.getElementById(id);
const workspace = element("workspace");
const paperWindow = element("paper-window");
const paper = element("paper");
const editor = element("editor");
const paperInput = element("paper-input");
const pendingDraft = element("pending-draft");
const canvas = element("ink");
const background = element("sheet");
const writer = element("writer");
const modelPicker = element("model-endpoint");
let selectedModel = "";
let defaultModel = "";
let modelOptions = new Map();
const playButton = element("play");
const exportButton = element("export-png");
const progress = element("progress");
const settingsToggle = element("settings-toggle");
const inspector = element("inspector");
const status = element("paper-status");
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
const inkLayer = createInkLayer(canvas);
const drawPencil = createPencil(element("pen"));
const sound = createWritingSound();
const storageKey = "inkzi.viewer.v1";
const streamType = "application/x-ndjson";

let settings = settingsFrom();
let writerPreference = "";
let writerScope = "";
let available = { writers: [], sampling: false };
let sections = [];
let items = [];
let offset = { x: 0, y: 0 };
let viewport = {};
let scene;
let position = 0;
let frame = null;
let frameTime = null;
let request = null;
let composing = false;
let exporting = false;

const panel = mountSettings(element("settings"), changeSetting);

function message(text = "", isError = false) {
  status.textContent = text;
  status.dataset.error = String(isError);
}

function save() {
  try {
    const state = { format: "inkzi-settings", version: 1, model: selectedModel, writer: writerPreference, writerScope, settings };
    localStorage.setItem(storageKey, JSON.stringify(state));
  } catch { /* The settings remain usable in memory. */ }
}

try {
  const stored = JSON.parse(localStorage.getItem(storageKey));
  if (stored?.format === "inkzi-settings" && stored.version === 1) {
    selectedModel = stored.model ?? "";
    settings = settingsFrom(stored.settings);
    writerPreference = typeof stored.writer === "string" ? stored.writer : "";
    writerScope = typeof stored.writerScope === "string" ? stored.writerScope : "";
  }
} catch { /* A fresh session uses the default settings. */ }

async function loadCapabilities() {
  try {
    const response = await fetch("/api/models");
    if (!response.ok) throw new Error("无法读取模型列表。");
    const catalog = await response.json();
    defaultModel = catalog.default;
    modelOptions = new Map(await Promise.all(catalog.models.map(async ({ id }) => {
      const options = await fetch(`/api/models/${id}/options`);
      if (!options.ok) throw new Error("无法读取模型设置。");
      return [id, await options.json()];
    })));
    for (const { id, name } of catalog.models) modelPicker.append(new Option(name, id));
    element("model-field").hidden = catalog.models.length < 2;
    selectModel(modelOptions.has(selectedModel) ? selectedModel : defaultModel);
  } catch (error) {
    message(error.message, true);
  }
}

function selectModel(id) {
  const data = modelOptions.get(id);
  selectedModel = modelPicker.value = id;
  writer.replaceChildren(new Option("不指定", ""));
  element("text-vocabulary").hidden = !data.text_characters;
  available = { writers: data.writers ?? [], sampling: data.sampling === true };
  const scope = data.writer_scope ?? "";
  if (scope !== writerScope) writerPreference = "";
  writerScope = scope;
  if (data.text_characters) {
    const characters = Array.from(data.text_characters);
    element("vocabulary-count").textContent = characters.length.toLocaleString("zh-CN");
    element("vocabulary-characters").textContent = characters.join(" ");
    element("text-vocabulary").hidden = false;
  }
  const groups = new Map();
  for (const choice of available.writers) {
    let parent = writer;
    if (choice.group) {
      if (!groups.has(choice.group)) {
        const group = document.createElement("optgroup");
        group.label = choice.group;
        groups.set(choice.group, group);
        writer.append(group);
      }
      parent = groups.get(choice.group);
    }
    parent.append(new Option(choice.label, choice.id));
  }
  element("writer-field").hidden = element("random-writer").hidden = !available.writers.length;
  panel.showSampling(available.sampling);
  writer.value = available.writers.some(({ id }) => id === writerPreference) ? writerPreference : "";
  save();
}

modelPicker.addEventListener("change", () => {
  selectModel(modelPicker.value);
  message(sections.length ? "新内容将使用所选模型，已有内容可点“重写整页”更新。" : "");
});

function paperTint() {
  const color = settings.paper.color;
  const [r, g, b] = color.slice(1).match(/../g).map((channel) => parseInt(channel, 16));
  workspace.style.setProperty("--paper-color", color);
  workspace.style.setProperty("--paper-ui", .213 * r + .715 * g + .072 * b > 140 ? "#2d483c" : "#f3eedf");
}

function redrawAppearance(paperChanged) {
  if (paperChanged) {
    paperTint();
    paintPaper(background.getContext("2d"), scene, settings.paper);
  }
  inkLayer.reset();
  draw();
}

function changeSetting(group, key, value) {
  settings[group][key] = value;
  panel.sync(settings);
  if (group !== "model") redrawAppearance(group === "paper");
  save();
}

function resetSettings() {
  settings = settingsFrom();
  if (modelOptions.has(defaultModel)) selectModel(defaultModel);
  writerPreference = writer.value = "";
  panel.sync(settings);
  redrawAppearance(true);
  save();
  message("已恢复默认设置");
}

function writtenText() {
  return sections.map(({ separator, text }) => separator + text).join("");
}

function syncControls() {
  const hasInk = Boolean(scene.bounds);
  const playing = frame !== null || Boolean(request?.live && request.autoplay && !reducedMotion.matches);
  workspace.dataset.writing = String(playing || Boolean(request));
  modelPicker.disabled = element("reset-settings").disabled = Boolean(request);
  element("rewrite").disabled = Boolean(request) || !sections.length;
  element("replay").disabled = playButton.disabled = progress.disabled = !hasInk;
  exportButton.disabled = !hasInk || exporting || Boolean(request?.presented);
  const action = playing ? "暂停" : (position > 0 && position < scene.duration ? "继续" : "播放");
  playButton.dataset.playing = String(playing);
  playButton.setAttribute("aria-label", action);
  playButton.title = action;
}

function placeEditor() {
  const anchor = scene.editor;
  const top = Math.round(anchor.y - anchor.fontSize * 1.03);
  const minWidth = Math.min(24, Math.max(0, scene.width - anchor.x - 5));
  const width = Math.max(anchor.width, minWidth) + "px";
  const maxHeight = Math.min(Math.max(anchor.fontSize * 1.3, scene.height - top - 4), scene.ruleGap * 3.4);
  const submitted = request?.draft;
  pendingDraft.hidden = !submitted;
  if (!submitted && pendingDraft.textContent) pendingDraft.textContent = "";
  let editorTop = top;
  if (submitted) {
    pendingDraft.style.left = anchor.x + "px";
    pendingDraft.style.top = top + "px";
    pendingDraft.style.width = width;
    pendingDraft.style.fontSize = anchor.fontSize + "px";
    pendingDraft.style.maxHeight = maxHeight + "px";
    pendingDraft.scrollTop = submitted.scrollTop;
    if (paperInput.value) editorTop += Math.ceil(pendingDraft.clientHeight / scene.ruleGap) * scene.ruleGap;
  }
  editor.style.left = anchor.x + "px";
  editor.style.top = editorTop + "px";
  editor.style.width = width;
  editor.style.setProperty("--caret-height", anchor.fontSize * .74 + "px");
  paperInput.style.fontSize = anchor.fontSize + "px";
  paperInput.style.height = "0";
  paperInput.style.height = Math.min(Math.max(anchor.fontSize * 1.28, paperInput.scrollHeight), maxHeight) + "px";
  paperInput.style.overflowY = paperInput.scrollHeight > paperInput.clientHeight + 1 ? "auto" : "hidden";
  editor.dataset.empty = String(!paperInput.value);
  paperInput.setAttribute("aria-busy", String(Boolean(request)));
}

function resizeScene(next, time) {
  const resized = next.width !== scene?.width || next.height !== scene?.height;
  scene = next;
  if (resized) {
    paper.style.height = scene.height + "px";
    paintPaper(fitCanvas(background, scene.width, scene.height), scene, settings.paper);
    fitCanvas(canvas, scene.width, scene.height);
  }
  inkLayer.configure(scene);
  position = clamp(time, 0, scene.duration);
  placeEditor();
  draw();
  syncControls();
}

function arrange(force = false) {
  const width = paper.clientWidth, height = paperWindow.clientHeight;
  if (!width || (!force && viewport.width === width && viewport.height === height)) return;
  viewport = { width, height };
  const fraction = scene?.duration ? position / scene.duration : 0;
  const next = layout(canvas.getContext("2d"), items, width, height, offset);
  resizeScene(next, next.duration * fraction);
}

function drawParkedPencil() {
  const top = paperWindow.scrollTop, height = paperWindow.clientHeight;
  const pose = parkedPencil(scene, position, top, height);
  drawPencil(pose, scene.width, settings.ink.color, top, height);
}

function draw() {
  if (!scene) return;
  const playing = frame !== null && position < scene.duration;
  const lastAction = scene.actions.at(-1);
  const writing = playing && position < (lastAction?.end ?? 0);
  const waiting = request?.live && request.autoplay && !reducedMotion.matches && position >= lastAction?.end;
  const top = paperWindow.scrollTop, height = paperWindow.clientHeight;
  const draft = reducedMotion.matches ? null : { top, height, color: workspace.style.getPropertyValue("--paper-ui") };
  inkLayer.draw(position, settings, !playing && position === scene.duration, draft);
  const pose = writing ? penAt(scene, position) : waiting ? { ...penAt(scene, lastAction.end), type: "pause" }
    : { type: "rest", point: [scene.editor.x, scene.editor.y] };
  if (writing || waiting) drawPencil(pose, scene.width, settings.ink.color, top, height);
  else drawParkedPencil();
  sound.update(pose, scene.width);
  const played = scene.duration ? Math.round(position / scene.duration * 1000) : 0;
  progress.value = played;
  progress.style.setProperty("--played", played / 10 + "%");
  if (writing) {
    const distance = pose.point[1] - top;
    if (distance > height - 115) paperWindow.scrollTop += (distance - height + 115) * .2;
    if (distance < 32 && paperWindow.scrollTop > 0) paperWindow.scrollTop -= (32 - distance) * .2;
  }
}

function stop() {
  if (frame !== null) cancelAnimationFrame(frame);
  frame = null;
  frameTime = null;
}

function tick(now) {
  if (frameTime !== null) {
    const delta = clamp(now - frameTime, 1, 100);
    const catchUp = clamp((scene.duration - position) / 8000, 1, 2.4);
    position = Math.min(scene.duration, position + delta * catchUp);
  }
  frameTime = now;
  if (position >= scene.duration) {
    stop();
    syncControls();
  } else {
    frame = requestAnimationFrame(tick);
  }
  draw();
}

function play(restart = false) {
  if (!scene.duration) return;
  if (request) request.autoplay = true;
  stop();
  if (reducedMotion.matches) {
    position = scene.duration;
  } else {
    if (restart || (position >= scene.duration && !request?.live)) position = 0;
    if (position < scene.duration) frame = requestAnimationFrame(tick);
  }
  syncControls();
  draw();
}

function validPoints(points) {
  return Array.isArray(points) && points.every((point) =>
    Array.isArray(point) && point.length === 2 && point.every(Number.isFinite));
}

function checkedItem(item) {
  if (item?.kind === "break") return item;
  if (!item || typeof item.text !== "string") throw new Error("推理服务返回了无效的书写单元。");
  if (item.kind === "space" || item.kind === "literal") return item;
  if (item.kind !== "ink" || !Number.isFinite(item.advance) || item.advance <= 0 ||
      !Array.isArray(item.strokes) || !item.strokes.some((stroke) => stroke?.length) ||
      !item.strokes.every(validPoints)) {
    throw new Error("推理服务返回了无效笔迹。");
  }
  return item;
}

async function generate(text, options, signal, onProgress) {
  const response = await fetch(`/api/models/${options.model}/generate`, {
    method: "POST", headers: { "Content-Type": "application/json", Accept: streamType },
    body: JSON.stringify({ text, ...options }), signal,
  });
  if (!response.ok || response.headers.get("Content-Type")?.split(";")[0] !== streamType) {
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || "推理失败。");
    if (!Array.isArray(payload.items) || !payload.items.length) throw new Error("推理服务没有返回书写结果。");
    return payload.items.map(checkedItem);
  }

  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  const completed = [];
  let buffer = "", live = null;
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) throw new Error("笔迹传输中断，请重试。");
      buffer += value;
      let start = 0, end;
      while ((end = buffer.indexOf("\n", start)) !== -1) {
        const event = JSON.parse(buffer.slice(start, end));
        start = end + 1;
        switch (event.type) {
          case "start":
            if (live || typeof event.text !== "string") throw new Error("推理服务返回了无效的书写单元。");
            live = { kind: "preview", text: event.text, fit: event.fit, strokes: [] };
            break;
          case "points": {
            const { stroke, points } = event;
            if (!live || !Number.isInteger(stroke) || stroke < 0 || stroke > live.strokes.length ||
                !validPoints(points) || !points.length) throw new Error("推理服务返回了无效笔迹。");
            if (stroke === live.strokes.length) live.strokes.push([]);
            if (event.replace) live.strokes[stroke] = points;
            else live.strokes[stroke].push(...points);
            break;
          }
          case "item":
            completed.push(checkedItem(event.item));
            live = null;
            break;
          case "discard":
            live = null;
            break;
          case "done":
            if (live || !completed.length) throw new Error("推理服务没有返回完整笔迹。");
            return completed;
          case "error":
            throw new Error(event.error || "推理失败。");
          default:
            throw new Error("推理服务返回了未知的笔迹消息。");
        }
      }
      buffer = buffer.slice(start);
      if (start) onProgress(completed, live);
    }
  } finally {
    reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

function flatten(segments) {
  return segments.flatMap(({ separator, offset: at, ink }, index) => {
    const prefix = [];
    if (index) prefix.push({ kind: "submission" });
    if (separator) prefix.push({ kind: "join" });
    if (at.x || at.y || at.lineStart) prefix.push({ kind: "move", ...at });
    return prefix.concat(ink);
  });
}

async function write(rewrite = false) {
  const text = paperInput.value;
  if (request) {
    if (!rewrite && text.trim()) request.queued = true;
    return;
  }
  if (rewrite ? !sections.length : !text.trim()) return;

  const oldText = writtenText();
  const separator = oldText && !/\s$/.test(oldText) && !/^\s/.test(text) ? " " : "";
  const entries = rewrite ? sections : [{ text, separator, offset }];
  const controller = new AbortController();
  const pending = { controller, queued: false, autoplay: true, redraw: null, presented: false,
    draft: rewrite ? null : { scrollTop: paperInput.scrollTop } };
  if (!modelOptions.has(selectedModel)) return message("模型设置尚未加载。", true);
  const options = { model: selectedModel };
  if (writer.value) options.writer = writer.value;
  if (available.sampling) {
    const model = settings.model;
    options.sampling = { temperature: model.temperature, top_k: model.topK, seed: model.seed };
  }

  request = pending;
  if (pending.draft) {
    pendingDraft.textContent = text;
    paperInput.value = "";
  }
  message("正在生成笔迹…");
  placeEditor();
  syncControls();

  const before = { items, offset, position, scrollTop: paperWindow.scrollTop };
  const prefix = rewrite ? [] : sections;
  const nextOffset = rewrite ? offset : { x: 0, y: 0 };
  const generated = [];
  let preview = null;

  function present() {
    pending.redraw = null;
    if (request !== pending) return;
    const partial = preview ? preview.ink.concat(preview.live?.strokes.length ? [preview.live] : []) : [];
    if (!pending.presented && !generated.length && !partial.some((item) => item.strokes?.length || item.kind === "literal")) return;
    const nextSections = prefix.concat(generated);
    if (partial.length) nextSections.push({ ...preview.segment, ink: partial });
    const nextItems = flatten(nextSections);
    const next = layout(canvas.getContext("2d"), nextItems, paper.clientWidth, paperWindow.clientHeight, nextOffset);
    const first = !pending.presented;
    pending.live = Boolean(preview?.live?.strokes.length);
    let start = first && rewrite ? 0 : position;
    if (first && pending.live && pending.autoplay && (rewrite || position >= scene.duration)) {
      const from = rewrite ? 0 : scene.actions.length;
      const firstStroke = next.actions.find((action, index) => index >= from && action.kind === "ink");
      if (firstStroke) start = firstStroke.contact;
    }
    if (first && rewrite) {
      stop();
      paperWindow.scrollTop = 0;
    }
    pending.presented = true;
    pending.draft = null;
    items = nextItems;
    offset = nextOffset;
    resizeScene(next, reducedMotion.matches && pending.autoplay ? next.duration : start);
    if (pending.autoplay && frame === null && position < scene.duration) play();
  }

  function schedulePresent() {
    if (pending.redraw === null && request === pending) pending.redraw = requestAnimationFrame(present);
  }

  let success = false;
  try {
    for (const segment of entries) {
      const ink = await generate(segment.text, options, controller.signal, (ink, live) => {
        preview = { segment, ink, live };
        schedulePresent();
      });
      if (request !== pending) return;
      preview = null;
      generated.push({ ...segment, ink });
      schedulePresent();
    }
    if (pending.redraw !== null) cancelAnimationFrame(pending.redraw);
    present();
    sections = prefix.concat(generated);
    const count = items.filter((item) => item.kind === "ink").length;
    canvas.setAttribute("aria-label", "手写轨迹 " + writtenText().slice(0, 260));
    message(count ? "已生成 " + count + " 个书写单元" : "已排版文字");
    success = true;
  } catch (error) {
    if (request === pending) {
      if (pending.presented) {
        stop();
        pending.live = false;
        items = before.items;
        offset = before.offset;
        const restored = layout(canvas.getContext("2d"), items, paper.clientWidth, paperWindow.clientHeight, offset);
        resizeScene(restored, before.position);
        paperWindow.scrollTop = before.scrollTop;
      }
      if (!rewrite) paperInput.value = text + (paperInput.value ? " " + paperInput.value : "");
      message(error.message || "推理失败。", true);
    }
  } finally {
    if (pending.redraw !== null) cancelAnimationFrame(pending.redraw);
    if (request === pending) {
      request = null;
      syncControls();
      placeEditor();
      if (success && pending.queued) write();
    }
  }
}

function clearPage() {
  request?.controller.abort();
  request = null;
  stop();
  if (scene.bounds && !reducedMotion.matches) {
    const leaving = document.createElement("canvas");
    leaving.width = canvas.width;
    leaving.height = canvas.height;
    leaving.style.height = canvas.style.height;
    leaving.getContext("2d").drawImage(canvas, 0, 0);
    paper.insertBefore(leaving, element("pen-pose"));
    const transition = leaving.animate([{ opacity: 1 }, { opacity: 0, transform: "translateY(14px)" }], {
      duration: 210, easing: "cubic-bezier(.45, 0, .55, 1)",
    });
    transition.finished.then(() => leaving.remove(), () => leaving.remove());
  }
  sections = [];
  items = [];
  offset = { x: 0, y: 0 };
  paperWindow.scrollTop = 0;
  paperInput.value = "";
  canvas.setAttribute("aria-label", "手写轨迹");
  message();
  arrange(true);
  paperInput.focus({ preventScroll: true });
}

function chooseRandomWriter() {
  const candidates = available.writers.filter(({ id }) => id !== writer.value);
  const choice = candidates[Math.floor(Math.random() * candidates.length)] ?? available.writers[0];
  if (!choice) return;
  writerPreference = writer.value = choice.id;
  save();
}

function focusPaper() {
  paperInput.focus({ preventScroll: true });
  paperInput.scrollIntoView({ block: "nearest", inline: "nearest" });
}

function openSettings(open) {
  inspector.hidden = !open;
  settingsToggle.setAttribute("aria-expanded", String(open));
  const focus = open ? element("close-settings") : settingsToggle;
  focus.focus({ preventScroll: true });
}

async function exportPng() {
  if (!scene.bounds || exporting) return;
  exporting = true;
  syncControls();
  try {
    const blob = await new Promise((resolve) => makePng(scene, settings).toBlob(resolve, "image/png"));
    if (!blob) throw new Error("无法生成 PNG。");
    const url = URL.createObjectURL(blob);
    const download = document.createElement("a");
    download.href = url;
    download.download = "inkzi.png";
    document.body.append(download);
    download.click();
    download.remove();
    setTimeout(() => URL.revokeObjectURL(url), 30000);
  } catch (error) {
    message(error.message || "无法生成 PNG。", true);
  } finally {
    exporting = false;
    syncControls();
  }
}

settingsToggle.addEventListener("click", () => openSettings(inspector.hidden));
element("close-settings").addEventListener("click", () => openSettings(false));
inspector.addEventListener("keydown", (event) => {
  if (event.key === "Escape") openSettings(false);
});
element("clear").addEventListener("click", clearPage);
element("rewrite").addEventListener("click", () => write(true));
element("random-writer").addEventListener("click", chooseRandomWriter);
element("reset-settings").addEventListener("click", resetSettings);
exportButton.addEventListener("click", exportPng);
element("replay").addEventListener("click", () => play(true));
playButton.addEventListener("click", () => {
  if (playButton.dataset.playing !== "true") play();
  else {
    if (request) request.autoplay = false;
    stop();
    syncControls();
    draw();
  }
});
writer.addEventListener("change", () => { writerPreference = writer.value; save(); });
paper.addEventListener("click", () => {
  if (document.activeElement !== paperInput) focusPaper();
});
paperInput.addEventListener("compositionstart", () => { composing = true; });
paperInput.addEventListener("compositionend", () => { composing = false; });
paperInput.addEventListener("input", placeEditor);
paperWindow.addEventListener("scroll", () => {
  if (!scene || frame !== null) return;
  if (position < scene.duration && !reducedMotion.matches) draw();
  else drawParkedPencil();
}, { passive: true });
paperInput.addEventListener("keydown", (event) => {
  if (composing || event.isComposing || event.keyCode === 229) return;
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    if (paperInput.value.trim()) write();
    else if (!request) {
      offset = { x: 0, y: Math.min(160, offset.y + 1), lineStart: true };
      arrange(true);
      focusPaper();
    }
  } else if (!paperInput.value && !request && /^Arrow(Up|Down|Left|Right)$/.test(event.key)) {
    event.preventDefault();
    const dx = { ArrowLeft: -18, ArrowRight: 18 }[event.key] ?? 0;
    const dy = { ArrowUp: -1, ArrowDown: 1 }[event.key] ?? 0;
    offset = { ...offset, x: clamp(offset.x + dx, -scene.width, scene.width), y: clamp(offset.y + dy, -160, 160) };
    arrange(true);
    focusPaper();
  }
});
progress.addEventListener("input", () => {
  if (request) request.autoplay = false;
  stop();
  position = Number(progress.value) / 1000 * scene.duration;
  syncControls();
  draw();
});
for (const type of ["pointerdown", "keydown"]) {
  window.addEventListener(type, sound.unlock, { capture: true, passive: true });
}
document.addEventListener("visibilitychange", () => {
  if (document.hidden && scene) sound.update({ type: "rest", point: [scene.editor.x, scene.editor.y] }, scene.width);
});

panel.sync(settings);
panel.showSampling(false);
paperTint();
arrange();
new ResizeObserver(() => arrange()).observe(paperWindow);
loadCapabilities();
paperInput.focus({ preventScroll: true });
