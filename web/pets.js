// Fictional pets for the demo, with CC0 stock photos (photos/credits.txt). The scores are made up too; only uploaded photos are scored by the model.
import { rng } from "./groups.js";
export const NAMES = "Milo Kopi Luna Teh Oreo Mochi Bobo Ginger Lucky Coco Tompok Snowy Kiki Rex Nasi Bella Comel Max Putih Simba Pepper Lulu Oyen Ruby Tiger Biskut Daisy Sambal Nala Hitam".split(" ");
const COUNTS = { "Selangor": 43, "Kuala Lumpur": 27, "Pulau Pinang": 12, "Johor": 11, "Perak": 8, "Negeri Sembilan": 6, "Melaka": 4, "Kedah": 3, "Pahang": 3, "Sabah": 2, "Sarawak": 2, "Terengganu": 1, "Kelantan": 1, "Labuan": 1 };
const NEEDS = ["Vaccination", "Neutering", "Flea treatment", "Deworming", "Skin treatment", "Check-up"];
export const PHOTOS = {"Cat": ["cat01.jpg", "cat02.jpg", "cat03.jpg", "cat04.jpg", "cat05.jpg", "cat06.jpg", "cat07.jpg", "cat08.jpg", "cat09.jpg", "cat10.jpg", "cat11.jpg", "cat12.jpg", "cat13.jpg", "cat14.jpg"], "Dog": ["dog15.jpg", "dog16.jpg", "dog17.jpg", "dog18.jpg", "dog19.jpg", "dog20.jpg", "dog21.jpg", "dog22.jpg", "dog23.jpg", "dog24.jpg", "dog25.jpg", "dog26.jpg", "dog27.jpg", "dog28.jpg"]};
export const STATES = Object.keys(COUNTS);
export function samplePets() {
  const r = rng(7), pick = a => a[Math.floor(r() * a.length)], out = [];
  for (const [state, n] of Object.entries(COUNTS)) for (let i = 0; i < n; i++)
    out.push({ id: `p${String(out.length).padStart(3, "0")}`, name: NAMES[(out.length * 7) % NAMES.length], kind: r() < .5 ? "Cat" : "Dog", state, need: pick(NEEDS), score: Math.round(20 + 45 * r()) });
  return out;
}
