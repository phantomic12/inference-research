/**
 * Typed access to pick.json — the recommendation set behind /pick/.
 *
 * `pick.json` is emitted by tools/pick_index.py into site/public/joined/ and is
 * gitignored, so it is read from disk at build time rather than imported as a
 * module (an import would fail on a checkout that has not run the tool yet).
 *
 * This file is the ONLY place page code parses that JSON. If you need a new
 * selector, add it here instead of reaching for the file.
 */
import fs from 'node:fs';
import path from 'node:path';

export interface Hw {
  id: string;
  label: string;
  vram_gb: number;
  bw_gbps: number;
  ram_gb: number;
  class: 'gpu' | 'unified' | 'cpu';
  vendor: string;
  backends: string[];
  note?: string;
}

export interface Task {
  id: string;
  label: string;
  axis: string;
  blurb: string;
}

export interface Result {
  model_id: string;
  name: string;
  quant_bits: number;
  quant_label: string;
  footprint_gib: number;
  resident_gib: number | null;
  spill_gib: number | null;
  fit: 'gpu' | 'offload' | 'ram';
  est_tok_s: number;
  est_tok_s_multi: number | null;
  capability: number;
  axis_score: number | null;
  score: number;
  bench_count: number;
  engine: string;
  engine_id: string;
  why: string;
  give_up: string;
  record: string;
}

export interface Answer {
  h: string;
  t: string;
  u: string;
  results: Result[];
  also_considered: number;
  no_fit: boolean;
}

export interface Pick {
  generated: string;
  method: Record<string, unknown>;
  tasks: Task[];
  hardware: Hw[];
  users: { id: string; label: string; concurrency: number }[];
  answers: Answer[];
}

const FILE = path.join(process.cwd(), 'public', 'joined', 'pick.json');

let cached: Pick | null = null;

export function loadPick(): Pick {
  if (cached) return cached;
  if (!fs.existsSync(FILE)) {
    throw new Error(
      `pick.json is missing (looked in ${FILE}). Run: python3 tools/pick_index.py`,
    );
  }
  cached = JSON.parse(fs.readFileSync(FILE, 'utf8')) as Pick;
  return cached;
}

export function answersFor(p: Pick, h: string, t: string, u: string): Answer | undefined {
  return p.answers.find((a) => a.h === h && a.t === t && a.u === u);
}

export function hardwareById(p: Pick, id: string): Hw | undefined {
  return p.hardware.find((x) => x.id === id);
}

export function taskById(p: Pick, id: string): Task | undefined {
  return p.tasks.find((x) => x.id === id);
}

/** "nvidia-rtx-4090" + "coding" -> "4090-coding": stable, human-readable, in a URL. */
export function slugFor(p: Pick, h: string, t: string): string {
  const hw = hardwareById(p, h);
  const vram = hw ? `${hw.vram_gb}gb` : h;
  const vendor = hw && hw.vendor !== 'cpu' ? `${hw.vendor}-` : '';
  return `${vendor}${vram}-${t}`.toLowerCase();
}

export function slugIndex(p: Pick): {
  slug: string;
  h: string;
  t: string;
  label: string;
  headline: Result | undefined;
}[] {
  const out: {
    slug: string;
    h: string;
    t: string;
    label: string;
    headline: Result | undefined;
  }[] = [];
  for (const hw of p.hardware) {
    for (const task of p.tasks) {
      const slug = slugFor(p, hw.id, task.id);
      if (out.some((x) => x.slug === slug)) continue;
      const a = answersFor(p, hw.id, task.id, 'solo');
      out.push({
        slug,
        h: hw.id,
        t: task.id,
        label: `${task.label} on ${hw.label}`,
        headline: a?.results[0],
      });
    }
  }
  return out;
}

/**
 * Slug per hardware x task, unique by construction. slugIndex()'s scheme collides
 * (RTX 4090 and 3090 are both "nvidia-24gb-*", every CPU-only row is "0gb-*"), so
 * the first combination to claim a canonical slug keeps it and the rest fall back
 * to their hardware id. Returns "h\0t" -> slug.
 *
 * Lives here rather than in the page because Astro hoists getStaticPaths into its
 * own chunk, where frontmatter functions and consts are not in scope.
 */
export function slugMapFor(p: Pick): Map<string, string> {
  const canonical = new Map(slugIndex(p).map((e) => [`${e.h}\0${e.t}`, e.slug]));
  const used = new Set<string>();
  const map = new Map<string, string>();
  for (const hw of p.hardware) {
    for (const task of p.tasks) {
      const key = `${hw.id}\0${task.id}`;
      const wanted = canonical.get(key) ?? `${hw.id}-${task.id}`.toLowerCase();
      let slug = wanted;
      let n = 2;
      while (used.has(slug)) {
        slug = `${wanted}-${n}`;
        n += 1;
      }
      used.add(slug);
      map.set(key, slug);
    }
  }
  return map;
}
