const numeric = (label, value, min, max, step = 1) => ({ label, value, min, max, step, type: "number" });
const color = (label, value) => ({ label, value, type: "color" });

const groups = {
  model: ["模型", {
    temperature: numeric("温度", 0, 0, 2, .05),
    topK: numeric("Top K", 5, 1, 64),
    seed: numeric("种子", 51, 0, 2147483647),
  }],
  paper: ["纸张", {
    type: { label: "纸型", value: "lined", type: "select", choices: { lined: "横线", grid: "方格", dot: "点阵", blank: "素纸" } },
    color: color("纸色", "#faf7ed"),
  }],
  ink: ["墨水", {
    color: color("墨色", "#263936"),
    width: { ...numeric("笔画宽度", 2.4, .5, 12, .1), type: "range" },
  }],
};

export const paperFont = '"Segoe UI", "Microsoft YaHei UI", "PingFang SC", sans-serif';
export const clamp = (value, min, max) => Math.max(min, Math.min(max, value));

function normalize(field, input) {
  if (field.type === "color") {
    return typeof input === "string" && /^#[0-9a-f]{6}$/i.test(input) ? input.toLowerCase() : field.value;
  }
  if (field.type === "select") return Object.hasOwn(field.choices, input) ? input : field.value;
  if (typeof input !== "number" || !Number.isFinite(input)) return field.value;
  const steps = Math.round((clamp(input, field.min, field.max) - field.min) / field.step);
  return Number((field.min + steps * field.step).toFixed(6));
}

export function settingsFrom(input) {
  return Object.fromEntries(Object.entries(groups).map(([group, [, fields]]) => [
    group, Object.fromEntries(Object.entries(fields).map(([key, field]) => [key, normalize(field, input?.[group]?.[key])])),
  ]));
}

export function mountSettings(parent, change) {
  const controls = [];
  for (const [group, [title, fields]] of Object.entries(groups)) {
    const section = document.createElement("fieldset");
    section.className = "setting-section";
    const legend = document.createElement("legend");
    legend.textContent = title;
    section.append(legend);
    const content = document.createElement("div");
    content.className = "settings-fields";
    const before = parent.querySelector('[data-before="' + group + '"]');
    if (before) content.append(before);

    for (const [key, field] of Object.entries(fields)) {
      const row = document.createElement("div");
      row.className = "setting " + field.type;
      const label = document.createElement("label");
      label.textContent = field.label;
      label.htmlFor = group + "-" + key;
      const input = document.createElement(field.type === "select" ? "select" : "input");
      input.id = label.htmlFor;
      const takesNumber = field.type === "number" || field.type === "range";
      if (field.type === "select") {
        for (const [value, name] of Object.entries(field.choices)) input.add(new Option(name, value));
      } else {
        input.type = field.type;
      }
      if (takesNumber) Object.assign(input, { min: field.min, max: field.max, step: field.step });
      row.append(label, input);

      let output;
      if (field.type === "range") {
        output = document.createElement("output");
        output.setAttribute("for", input.id);
        row.append(output);
      }
      input.addEventListener(field.type === "number" ? "change" : "input", () => {
        change(group, key, normalize(field, takesNumber ? input.valueAsNumber : input.value));
      });
      content.append(row);
      controls.push({ group, key, row, input, output });
    }

    const after = parent.querySelector('[data-after="' + group + '"]');
    if (after) content.append(after);
    section.append(content);
    parent.append(section);
  }

  return {
    showSampling(visible) {
      for (const { group, row } of controls) if (group === "model") row.hidden = !visible;
    },
    sync(settings) {
      for (const { group, key, input, output } of controls) {
        const value = String(settings[group][key]);
        if (input.value !== value) input.value = value;
        if (output) output.value = value;
      }
    },
  };
}
