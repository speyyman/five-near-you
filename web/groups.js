// Grouping and sponsoring rules, free of page code so they can be tested on their own.
export const SIZE = 5, PER_PET = 10, PRICE = SIZE * PER_PET, MAX_BUDGET = 5000, POOL = "Shared pool";

export function rng(seed) { // mulberry32: same seed, same groups
  return () => { seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
}
function shuffle(a, rand) {
  a = [...a];
  for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
  return a;
}

// Sort by predicted attention, cut into SIZE bands, and give every group one pet from each band.
function balanced(pets, rand) {
  const k = Math.floor(pets.length / SIZE), out = Array.from({ length: k }, () => []);
  const sorted = [...pets].sort((a, b) => b.score - a.score || (a.id < b.id ? -1 : 1));
  for (let s = 0; s < k * SIZE; s += k) shuffle(sorted.slice(s, s + k), rand).forEach((p, g) => out[g].push(p));
  return out.map(g => shuffle(g, rand));
}

// Groups form inside a state. Pets left over, including whole small states, form groups in the shared pool.
export function makeGroups(pets, seed = 1) {
  const rand = rng(seed), states = {}, spare = [], groups = [];
  for (const p of pets) (states[p.state] ??= []).push(p);
  for (const s of Object.keys(states).sort()) {
    const list = shuffle(states[s], rand), keep = Math.floor(list.length / SIZE) * SIZE;
    balanced(list.slice(0, keep), rand).forEach(g => groups.push({ area: s, pets: g }));
    spare.push(...list.slice(keep));
  }
  const keep = Math.floor(spare.length / SIZE) * SIZE, pool = shuffle(spare, rand);
  balanced(pool.slice(0, keep), rand).forEach(g => groups.push({ area: POOL, pets: g }));
  groups.forEach(g => g.id = g.pets.map(p => p.id).sort().join("."));
  return { groups, waiting: pool.slice(keep) };
}

// Local groups first, then the shared pool. The sponsor sets a budget and does not pick pets.
export function allocate(groups, state, budget, funded = new Set()) {
  const b = Math.min(Math.max(0, Math.floor(Number(budget) || 0)), MAX_BUDGET);
  const open = a => groups.filter(g => g.area === a && !funded.has(g.id));
  const chosen = [...open(state), ...open(POOL)].slice(0, Math.floor(b / PRICE));
  return { budget: b, chosen, charge: chosen.length * PRICE, unused: b - chosen.length * PRICE };
}
