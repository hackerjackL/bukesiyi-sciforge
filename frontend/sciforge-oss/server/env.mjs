import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

export const PROJECT_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
export const REPO_ROOT = path.resolve(PROJECT_DIR, '..', '..');

/** Minimal dotenv loader — no dependency, no cloud defaults. */
function parseEnvFile(file) {
  const out = {};
  if (!fs.existsSync(file)) return out;
  const text = fs.readFileSync(file, 'utf8');
  for (const rawLine of text.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#')) continue;
    const eq = line.indexOf('=');
    if (eq <= 0) continue;
    const key = line.slice(0, eq).trim();
    let value = line.slice(eq + 1).trim();
    if (
      (value.startsWith('"') && value.endsWith('"')) ||
      (value.startsWith("'") && value.endsWith("'"))
    ) {
      value = value.slice(1, -1);
    }
    out[key] = value;
  }
  return out;
}

const fromFiles = {
  ...parseEnvFile(path.join(PROJECT_DIR, '.env')),
  ...parseEnvFile(path.join(PROJECT_DIR, '.env.local'))
};

const env = { ...fromFiles, ...process.env };

function str(name, fallback) {
  const value = env[name];
  return value === undefined || value === null || value === '' ? fallback : String(value);
}

function int(name, fallback) {
  const n = Number.parseInt(String(env[name] ?? ''), 10);
  return Number.isFinite(n) ? n : fallback;
}

function bool(name, fallback) {
  const value = String(env[name] ?? '').toLowerCase();
  if (['1', 'true', 'yes', 'on'].includes(value)) return true;
  if (['0', 'false', 'no', 'off'].includes(value)) return false;
  return fallback;
}

function resolveFromProject(value) {
  return path.isAbsolute(value) ? value : path.resolve(PROJECT_DIR, value);
}

export const config = {
  host: str('HOST', '127.0.0.1'),
  port: int('PORT', 18121),
  dev: bool('SCIFORGE_DEV', false),
  llm: {
    enabled: bool('SCIFORGE_LLM_ENABLED', true),
    baseUrl: str('SCIFORGE_LLM_BASE_URL', 'http://127.0.0.1:18120/v1').replace(/\/+$/, ''),
    model: str('SCIFORGE_LLM_MODEL', 'qwen3.5-0.8b'),
    apiKey: str('SCIFORGE_LLM_API_KEY', 'local-placeholder'),
    timeoutMs: int('SCIFORGE_MODEL_TIMEOUT_MS', 15000)
  },
  engine: resolveFromProject(
    str('SCIFORGE_ENGINE', '../../.agents/skills/_sciforge_common/sciforge.py')
  ),
  papers: str('SCIFORGE_PAPERS', ''),
  ideaApiBase: str('SCIFORGE_IDEA_BASE_URL', 'http://127.0.0.1:18120/v1').replace(/\/+$/, ''),
  ideaModel: str('SCIFORGE_IDEA_MODEL', 'qwen3.5-0.8b'),
  rewriteBaseUrl: str('SCIFORGE_REWRITE_BASE_URL', 'http://127.0.0.1:18120/v1').replace(/\/+$/, ''),
  translateBaseUrl: str('SCIFORGE_TRANSLATE_BASE_URL', 'http://127.0.0.1:18120/v1').replace(/\/+$/, ''),
  runsDir: resolveFromProject(str('SCIFORGE_RUNS_DIR', '.runs')),
  distDir: path.join(PROJECT_DIR, 'dist'),
  paceMs: Math.max(0, Math.min(3000, int('SCIFORGE_PACE_MS', 450))),
  verifier: {
    enabled: bool('SCIFORGE_VERIFIER', true),
    device: str('SCIFORGE_VERIFIER_DEVICE', 'npu:1'),
    timeoutMs: int('SCIFORGE_VERIFIER_TIMEOUT_MS', 240000)
  },
  maxDirectionChars: 600
};

export function publicConfig() {
  return {
    ui: { host: config.host, port: config.port },
    llm: {
      enabled: config.llm.enabled,
      base_url: config.llm.baseUrl,
      model: config.llm.model,
      api_key: config.llm.apiKey ? 'configured' : 'missing',
      timeout_ms: config.llm.timeoutMs
    },
    engine: path.relative(REPO_ROOT, config.engine),
    papers: config.papers ? path.relative(REPO_ROOT, config.papers) : null,
    pace_ms: config.paceMs,
    scope: ['anchor', 'literature', 'evidence', 'gap', 'matches', 'idea', 'critic', 'verifier'],
    version: '1.0.0'
  };
}