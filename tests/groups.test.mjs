import test from "node:test"; import assert from "node:assert/strict";
import { makeGroups, allocate, SIZE, PRICE, POOL, MAX_BUDGET } from "../web/groups.js"; import { samplePets } from "../web/pets.js";
const pets = samplePets(), { groups, waiting } = makeGroups(pets);
test("every pet is in exactly one group or waiting", () => {
  const ids = [...groups.flatMap(g => g.pets), ...waiting].map(p => p.id).sort();
  assert.deepEqual(ids, pets.map(p => p.id).sort()); assert.ok(waiting.length < SIZE);
  assert.ok(groups.every(g => g.pets.length === SIZE));
});
test("local groups hold only local pets", () => { for (const g of groups) if (g.area !== POOL) assert.ok(g.pets.every(p => p.state === g.area)); });
test("balanced groups are more alike than random ones", () => {
  const sd = gs => { const m = gs.map(g => g.pets.reduce((a, p) => a + p.score, 0) / SIZE), u = m.reduce((a, b) => a + b) / m.length; return Math.sqrt(m.reduce((a, b) => a + (b - u) ** 2, 0) / m.length); };
  let bal = 0, ran = 0;
  for (let s = 0; s < 50; s++) { bal += sd(makeGroups(pets, s).groups.filter(g => g.area === "Selangor")); ran += sd(makeGroups(pets.map(p => ({ ...p, score: 0, real: p.score })), s).groups.filter(g => g.area === "Selangor").map(g => ({ pets: g.pets.map(p => ({ score: p.real })) }))); }
  assert.ok(bal < ran, `${bal} ${ran}`);
});
test("budget is never exceeded and odd input is safe", () => {
  for (const b of [0, 49, 50, 149, 1e9, -5, "abc", NaN, Infinity]) { const a = allocate(groups, "Selangor", b); assert.ok(a.charge <= a.budget && a.budget <= MAX_BUDGET && a.charge === a.chosen.length * PRICE, String(b)); }
});
test("local first, then shared; funded groups are skipped; small states use the pool", () => {
  const a = allocate(groups, "Selangor", 5000), cut = a.chosen.findIndex(g => g.area === POOL);
  assert.ok(cut > 0 && a.chosen.slice(cut).every(g => g.area === POOL));
  const first = a.chosen[0]; assert.ok(!allocate(groups, "Selangor", 5000, new Set([first.id])).chosen.includes(first));
  assert.equal(allocate(groups, "Sabah", 50).chosen[0].area, POOL);
});
