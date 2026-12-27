// Small helpers shared by both pages. Text always goes in as text, never as HTML.

export const $ = (id) => document.getElementById(id);

export function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

export const num = (n) => n.toLocaleString("en-US");
export const plural = (n, word) => `${num(n)} ${word}${n === 1 ? "" : "s"}`;

export async function call(url, body) {
  const res = await fetch(url, body && { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : `the service answered ${res.status}`);
  return data;
}

export function problem(text) {
  $("problem").hidden = !text;
  $("problem").textContent = text;
}
