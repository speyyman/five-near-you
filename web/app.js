import { makeGroups, allocate, PRICE, PER_PET, SIZE, POOL, MAX_BUDGET } from "./groups.js";
import { samplePets, STATES, PHOTOS, NAMES } from "./pets.js";

const $ = id => document.getElementById(id), rm = n => `RM ${n.toLocaleString("en-MY")}`, many = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;
const el = (tag, text, cls) => { const e = document.createElement(tag); if (text != null) e.textContent = text; if (cls) e.className = cls; return e; };
const MAX_MB = 12, MAX_ADDED = 5;

const base = samplePets();
let added = [], paid = 0;
const funded = new Map(); // group id -> group, kept as it was when paid
let world;

// Pets already funded this month leave the pool, so adding a pet never reshuffles a paid group.
function regroup() {
  const done = new Set([...funded.values()].flatMap(g => g.pets.map(p => p.id)));
  world = makeGroups([...base, ...added].filter(p => !done.has(p.id)));
  // Adding a pet can bring two pets with the same stock photo or name together: give the second one another.
  for (const { pets } of world.groups) for (const key of ["photo", "name"]) {
    const used = new Set(pets.filter(p => p.kind === "Pet").map(p => p[key]));
    for (const p of pets) if (p.kind !== "Pet" && p[key]) {
      if (used.has(p[key])) p[key] = key === "name" ? NAMES.find(n => !pets.some(q => q.name === n)) : PHOTOS[p.kind].map(f => `photos/${f}`).find(f => !pets.some(q => q.photo === f));
      used.add(p[key]);
    }
  }
}

function face(p) {
  const i = el("img"); i.src = p.photo; i.alt = p.kind === "Pet" ? p.name : `${p.name}, a ${p.kind.toLowerCase()}`; i.width = i.height = 480;
  return i;
}

function groupView(g, on, title) {
  const d = el("div", null, "group" + (on ? " on" : "")), h = el("h3"), ul = el("ul", null, "row");
  h.append(el("b", title), el("span", `  ${g.area}, ${rm(PRICE)}`));
  for (const p of g.pets) {
    const li = el("li"), t = el("p", p.name);
    t.append(el("small", `${p.need}${g.area === POOL ? `, ${p.state}` : ""}`));
    li.append(face(p), t); ul.append(li);
  }
  d.append(h, ul); return d;
}

const plan = () => allocate(world.groups, $("state").value, $("budget").value);

function draw() {
  const s = $("state").value, a = plan(), shared = a.chosen.filter(g => g.area === POOL).length, n = a.chosen.length;
  const left = world.groups.filter(g => g.area === s || g.area === POOL);
  let msg;
  if (!left.length) msg = `Every group open to ${s} is funded this month.`;
  else if (!n) msg = `One group costs ${rm(PRICE)}. Raise the budget to sponsor ${SIZE} pets.`;
  else {
    msg = `${many(n, "group")}, ${n * SIZE} pets, ${rm(a.charge)}.`;
    if (shared) msg += shared === n ? ` ${s} has no open group of its own, so this goes to the shared pool.` : ` ${many(shared, "group")} from the shared pool.`;
    if (a.unused) msg += ` ${rm(a.unused)} of your budget stays with you.`;
  }
  if (Number($("budget").value) > MAX_BUDGET) msg += ` The monthly limit is ${rm(MAX_BUDGET)}.`;
  $("sum").textContent = msg;
  $("pay").disabled = !n; $("pay").textContent = n ? `Sponsor ${n * SIZE} pets (simulated)` : "Sponsor";
  const show = a.chosen.slice(0, 6), next = left.find(g => !a.chosen.includes(g)), out = [...show.map(g => groupView(g, true, "Selected"))];
  if (n > show.length) out.push(el("p", `And ${many(n - show.length, "more group")}.`));
  if (next) out.push(groupView(next, false, "Next in line"));
  $("groups").replaceChildren(...out);
}

$("pay").onclick = () => {
  const a = plan(); if (!a.chosen.length) return;
  a.chosen.forEach(g => funded.set(g.id, g)); paid += a.charge; world.groups = world.groups.filter(g => !funded.has(g.id));
  const b = el("div", null, "box");
  b.append(el("h3", "Simulated receipt"), el("p", `${rm(a.charge)} for ${a.chosen.length * SIZE} pets. Each rescuer would get ${rm(PER_PET)} of credit per pet at a partner clinic.`),
    el("p", `Sponsored in this demo so far: ${rm(paid)}.`));
  const shop = $("shop").value.trim() || "a local shop", ul = el("ul", null, "row");
  for (const p of a.chosen[0].pets) { const li = el("li"), t = el("p", p.name); t.append(el("small", `Supported by ${shop}`)); li.append(face(p), t); ul.append(li); }
  b.append(el("p", "What people looking for a pet would see:"), ul);
  $("receipt").replaceChildren(b); draw();
};
$("f").onsubmit = e => e.preventDefault();
$("f").oninput = e => { if (e.target.id === "shop") return; $("receipt").replaceChildren(); draw(); };

let worker, calls = new Map(), n = 0, percent = 0;
const status = () => percent < 100 ? `Downloading the photo model, first time only: ${percent}% of 18 MB.` : "Nearly there.";
function score(blob) {
  if (!worker) {
    worker = new Worker("scorer.js", { type: "module" });
    worker.onmessage = ({ data }) => {
      if ("progress" in data) { percent = data.progress; const e = $("progress"); if (e) e.textContent = status(); return; }
      calls.get(data.id)?.(data); calls.delete(data.id); };
    worker.onerror = () => { calls.forEach(f => f({ error: "worker failed" })); calls.clear(); worker = null; };
  }
  return new Promise(r => { calls.set(++n, r); worker.postMessage({ id: n, blob }); });
}

// Difference hash: catches the same photo added twice, even when resized or recompressed.
async function dhash(blob) {
  const im = await createImageBitmap(blob), c = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
  c.canvas.width = 9; c.canvas.height = 8; c.imageSmoothingQuality = "high"; c.drawImage(im, 0, 0, 9, 8); im.close();
  const d = c.getImageData(0, 0, 9, 8).data, g = i => d[i * 4] * .3 + d[i * 4 + 1] * .59 + d[i * 4 + 2] * .11;
  return Array.from({ length: 64 }, (_, i) => { const r = i >> 3, k = r * 9 + (i & 7); return g(k) > g(k + 1); });
}
const same = (a, b) => a.filter((v, i) => v !== b[i]).length <= 3;

function say(title, ...lines) { const b = el("div", null, "box"); b.append(el("h3", title), ...lines.map(l => el("p", l))); $("result").replaceChildren(b); return b; }

$("photo").onchange = e => { if (e.target.files.length) score(); }; // start the model download early
$("add").onsubmit = async e => {
  e.preventDefault();
  const file = $("photo").files[0], name = $("name").value.trim(), state = $("petstate").value;
  if (!file || !name) return;
  if (!/^image\/(jpeg|png|webp)$/.test(file.type)) return say("Use a JPEG, PNG or WebP photo");
  if (file.size > MAX_MB * 1e6) return say(`Use a photo under ${MAX_MB} MB`);
  if (added.length >= MAX_ADDED) return say(`This demo takes ${MAX_ADDED} added pets`, "Reset the demo to add more.");
  $("go").disabled = true; say("Checking the photo", status()).lastChild.id = "progress";
  try {
    let hash; try { hash = await dhash(file); } catch { return say("This photo could not be opened", "Try another file."); }
    const twin = added.find(p => same(p.hash, hash));
    if (twin) return say("This photo is already used", `It belongs to ${twin.name}. Each pet needs its own photo.`);
    const r = await score(file);
    if (r.error) return say("The photo could not be checked", "Check your connection and try again.");
    const pet = { id: `u${added.length}`, name, state, kind: "Pet", need: "Check-up", score: r.score, hash, photo: URL.createObjectURL(file) };
    added.push(pet); regroup();
    const g = world.groups.find(g => g.pets.includes(pet));
    const b = say(`${name} is in`, g ? `Group: ${g.area}, with ${g.pets.filter(p => p !== pet).map(p => p.name).join(", ")}.` : `${name} is waiting for the next group to fill.`,
      `Predicted photo attention: ${Math.round(r.score)} out of 100. Most photos score 25 to 50. Checked on this device in ${(r.ms / 1000).toFixed(1)} s.`,
      "This is a rough guess, shown only to you. Sponsors never see it, and the price stays the same.");
    const i = el("img"); i.src = pet.photo; i.alt = name; b.prepend(i);
    $("add").reset(); draw();
  } finally { $("go").disabled = false; }
};
$("reset").onclick = () => { added.forEach(p => URL.revokeObjectURL(p.photo)); added = []; funded.clear(); paid = 0; $("shop").value = ""; $("receipt").replaceChildren(); $("result").replaceChildren(); regroup(); draw(); scrollTo(0, 0); };

for (const id of ["state", "petstate"]) $(id).append(...STATES.map(s => new Option(s)));
regroup();
// Names and photos repeat across the demo; dealing them out group by group keeps each group free of repeats.
const dealt = { Cat: 0, Dog: 0 };
[...world.groups.flatMap(g => g.pets), ...world.waiting].forEach((p, i) => {
  p.name = NAMES[i % NAMES.length]; p.photo = `photos/${PHOTOS[p.kind][dealt[p.kind]++ % PHOTOS[p.kind].length]}`;
});
draw();
