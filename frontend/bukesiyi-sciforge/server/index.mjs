/**
 * 不可思议sciforge — deterministic-first idea-stage API + static UI server.
 *
 * The only source of factual artifacts is the repository's sciforge.py engine.
 * The local 0.8B model may rewrite text, but invalid output is discarded and the
 * stage is labelled fallback. The server never invents a proposal.
 */
import express from 'express';
import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';

import { config, publicConfig, REPO_ROOT, PROJECT_DIR } from './env.mjs';
import {
  ARTIFACT_DEFS,
  STAGE_DEFS,
  extractAnchor,
  listArtifacts,
  parseRunArtifacts,
  probeModel,
  readArtifact,
  runDeterministicStage,
  safeDirection,
  enrichAnchorWithLLM
} from './engine.mjs';

const execFileAsync = promisify(execFile);
const PRODUCT = '不可思议sciforge';
const VERSION = '1.0.0';
const CAPABILITY_BOUNDARY =
  'Idea-stage only. Deterministic stages extract verbatim evidence; Qwen3.5-0.8B writes ' +
  'grounded proposals from it. It is not an autonomous scientist. No experiments, plots, ' +
  'method design, paper writing, or rebuttal. Human review is mandatory.';

await fs.mkdir(config.runsDir, { recursive: true });
await fs.mkdir(path.join(config.runsDir, '..', '.run'), { recursive: true });

const app = express();
app.disable('x-powered-by');
app.use(express.json({ limit: '32mb' }));

const runs = new Map();
const active = new Set();

/* ------------------------------------------------------------------ */
/* Run records                                                         */
/* ------------------------------------------------------------------ */

function newRunId() {
  const stamp = new Date()
    .toISOString()
    .replace(/[-:]/g, '')
    .replace('T', '-')
    .slice(0, 15);
  return `RUN-${stamp}-${crypto.randomBytes(2).toString('hex').toUpperCase()}`;
}

function runDir(id) {
  return path.join(config.runsDir, id);
}

function newStages() {
  return STAGE_DEFS.map((def) => ({
    ...def,
    status: 'pending',
    started_at: null,
    ended_at: null,
    duration_ms: null,
    summary: null,
    detail: null,
    error: null,
    model_status: 'not_attempted'
  }));
}

function makeJob(direction, papersPath = "", mode = 'research') {
  const now = new Date().toISOString();
  return {
    id: newRunId(),
    direction,
    mode,
    papers_path: papersPath || null,
    status: 'queued',
    created_at: now,
    started_at: null,
    finished_at: null,
    duration_ms: null,
    degraded: false,
    model: null,
    stages: newStages(),
    logs: [],
    anchor: null,
    result: null,
    error: null,
    artifact_count: 0,
    product: PRODUCT,
    version: VERSION,
    capability_boundary: CAPABILITY_BOUNDARY
  };
}

function stageByKey(job, key) {
  return job.stages.find((stage) => stage.key === key);
}

function log(job, level, stage, message) {
  const entry = {
    at: new Date().toISOString(),
    level,
    stage,
    message: String(message).slice(0, 2000)
  };
  job.logs.push(entry);
  if (job.logs.length > 300) job.logs = job.logs.slice(-300);
  try {
    void fs.appendFile(
      path.join(runDir(job.id), 'engine.log'),
      `${entry.at} [${level}] [${stage}] ${entry.message}\n`
    );
  } catch {
    /* log file is best-effort */
  }
}

async function saveJob(job) {
  try {
    await fs.mkdir(runDir(job.id), { recursive: true });
    const file = path.join(runDir(job.id), 'job.json');
    const tmp = `${file}.tmp`;
    await fs.writeFile(tmp, JSON.stringify(job, null, 2), 'utf8');
    await fs.rename(tmp, file);
  } catch {
    /* in-memory job remains authoritative for the active process */
  }
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/* ------------------------------------------------------------------ */
/* Model health cache                                                  */
/* ------------------------------------------------------------------ */

let modelCache = { at: 0, value: null };

async function modelHealth({ force = false } = {}) {
  if (!force && modelCache.value && Date.now() - modelCache.at < 8000) {
    return modelCache.value;
  }
  const value = await probeModel(config);
  modelCache = { at: Date.now(), value };
  return value;
}

/* ------------------------------------------------------------------ */
/* Deterministic run                                                   */
/* ------------------------------------------------------------------ */

async function runStage(job, key, fn) {
  const stage = stageByKey(job, key);
  stage.status = 'running';
  stage.started_at = new Date().toISOString();
  const started = Date.now();
  log(job, 'info', key, `${stage.label} · 开始`);
  try {
    const detail = await fn();
    stage.ended_at = new Date().toISOString();
    stage.duration_ms = Date.now() - started;
    stage.model_status = detail?.model_status ?? 'not_attempted';
    // Skipped optional stages must not look like successful completion.
    stage.status =
      detail?.status ||
      (stage.model_status === 'skipped' ? 'skipped' : 'done');
    stage.summary = detail?.summary ?? null;
    stage.detail = detail?.detail ?? null;
    const endLabel =
      stage.status === 'skipped'
        ? '跳过'
        : stage.status === 'done'
          ? '完成'
          : stage.status;
    log(
      job,
      stage.status === 'skipped' ? 'warn' : 'info',
      key,
      `${stage.label} · ${endLabel} (${stage.duration_ms} ms)` +
        (stage.model_status && stage.model_status !== 'not_attempted'
          ? ` · model:${stage.model_status}`
          : '')
    );
    return detail;
  } catch (error) {
    stage.ended_at = new Date().toISOString();
    stage.duration_ms = Date.now() - started;
    stage.status = 'error';
    stage.error = String(error?.message || error).slice(0, 3000);
    log(job, 'error', key, `${stage.label} · 失败：${stage.error}`);
    throw error;
  }
}

async function writeJson(dir, name, value) {
  await fs.mkdir(dir, { recursive: true });
  await fs.writeFile(path.join(dir, name), JSON.stringify(value, null, 2), 'utf8');
}


async function runVerifier(job, dir) {
  if (!config.verifier.enabled) return null;
  const script = path.join(REPO_ROOT, 'scripts/verifier/score_run.py');
  try {
    await fs.access(script);
    const head = path.join(REPO_ROOT, 'data/verifier/verifier.pt');
    await fs.access(head);
  } catch {
    log(job, 'warn', 'system', 'verifier head/script missing; decision panel will be empty');
    return null;
  }
  const output = path.join(dir, 'refine-logs/DECISION.json');
  try {
    log(job, 'info', 'system', `verifier scoring on ${config.verifier.device}`);
    await execFileAsync('python3', ['-I', script, '--run-dir', dir,
      '--device', config.verifier.device, '--output', output], {
      cwd: REPO_ROOT,
      timeout: config.verifier.timeoutMs,
      maxBuffer: 8 * 1024 * 1024
    });
    return JSON.parse(await fs.readFile(output, 'utf8'));
  } catch (error) {
    log(job, 'warn', 'system', `verifier failed: ${String(error?.message || error).slice(0, 300)}`);
    return null;
  }
}

async function runModelIdeaStage(dir, mode = 'research') {
  const script = path.join(REPO_ROOT, 'scripts/model_ideas.py');
  const started = Date.now();
  const { stdout, stderr } = await execFileAsync('python3', [
    '-I', script, '--workspace', dir, '--mode', mode,
    '--api-base', config.ideaApiBase, '--model', config.ideaModel,
    '--translate-api-base', config.translateBaseUrl || config.llm.baseUrl
  ], { cwd: REPO_ROOT, timeout: 900000, maxBuffer: 16 * 1024 * 1024 });
  const summary = JSON.parse(stdout);
  return { summary, detail: `${summary.roots} model ideas · ${summary.final} final`,
           durationMs: Date.now() - started, stderr };
}

async function executeRun(job) {
  const dir = runDir(job.id);
  await fs.mkdir(dir, { recursive: true });
  job.status = 'running';
  job.started_at = new Date().toISOString();
  active.add(job.id);
  await saveJob(job);

  try {
    const model = await modelHealth({ force: true });
    job.model = model;
    job.degraded = !model.reachable;
    if (model.reachable) {
      log(job, 'info', 'system', `本地模型已连接：${config.llm.model} @ ${config.llm.baseUrl}`);
    } else {
      log(
        job,
        'error',
        'system',
        `本地模型不可达（${model.error || 'unknown'}）；Qwen 提案阶段无法运行`
      );
      throw new Error(
        `本地 Qwen 不可达（${model.error || 'unknown'}）；无法生成提案。` +
        '请先启动 :18120 的本地模型，再开始推演。'
      );
    }

    const ctx = {
      dir,
      direction: job.direction,
      engine: config.engine,
      papers: path.resolve(REPO_ROOT, job.papers_path),
      repoRoot: REPO_ROOT,
      timeoutMs: 120000
    };

    /* Stage 1 — problem anchor (deterministic + optional local LLM). */
    await runStage(job, 'anchor', async () => {
      const base = extractAnchor(job.direction);
      const anchor = await enrichAnchorWithLLM(base, {
        baseUrl: config.rewriteBaseUrl || config.ideaApiBase || config.llm.baseUrl,
        model: config.ideaModel || config.llm.model
      });
      job.anchor = anchor;
      await writeJson(dir, 'ANCHOR.json', anchor);
      return {
        summary: {
          key_terms: anchor.key_terms.length,
          constraints: anchor.constraints.length,
          mode: anchor.mode,
          anchor_source: anchor.anchor_source || 'deterministic'
        },
        detail: anchor.problem_statement || anchor.direction,
        model_status: anchor.anchor_source === 'local-llm' ? 'anchored' : 'not_attempted'
      };
    });

    /* Stages 2-6 — deterministic evidence stages plus Qwen proposals. */
    for (const key of ['literature', 'evidence', 'gap', 'matches', 'idea', 'critic']) {
      if (config.paceMs > 0) await sleep(config.paceMs);
      await runStage(job, key, async () => {
        let outcome;
        if (key === 'idea') {
          const local = await runModelIdeaStage(dir, job.mode);
          outcome = { ok: true, exitCode: 0, timedOut: false,
                      durationMs: local.durationMs, summary: local.summary,
                      stdout: JSON.stringify(local.summary), stderr: local.stderr || '' };
        } else {
          outcome = await runDeterministicStage(key, ctx);
        }
        if (outcome.timedOut) {
          throw new Error(`${key}: sciforge.py timed out after ${ctx.timeoutMs} ms`);
        }
        if (!outcome.summary) {
          const tail = (outcome.stderr || outcome.stdout || '').trim().slice(-900);
          throw new Error(`${key}: sciforge.py exited ${outcome.exitCode} without JSON. ${tail}`);
        }
        if (!outcome.ok) {
          const tail = (outcome.stderr || '').trim().slice(-900);
          throw new Error(`${key}: sciforge.py exited ${outcome.exitCode}. ${tail}`);
        }
        await fs.appendFile(
          path.join(dir, 'engine.log'),
          `\n===== ${key} (exit ${outcome.exitCode}, ${outcome.durationMs} ms) =====\n` +
            `${outcome.stdout}\n${outcome.stderr ? `--- stderr ---\n${outcome.stderr}\n` : ''}`
        );
        const stage = stageByKey(job, key);
        if (key !== 'idea') {
          stage.model_status = 'not_attempted';
        }
        if (key === 'critic' && outcome.summary.verdict !== 'PASS') {
          log(job, 'warn', key, `critic verdict = ${outcome.summary.verdict}`);
        }
        return {
          summary: outcome.summary,
          detail:
            key === 'literature'
              ? `${outcome.summary.papers} papers · ${outcome.summary.gaps} gaps`
              : key === 'evidence'
                ? `${outcome.summary.limitations} limitation spans · ${outcome.summary.mechanisms} mechanism spans`
                : key === 'gap'
                  ? `${outcome.summary.gaps} gaps · ${(outcome.summary.gap_ids || []).join(', ')}`
                  : key === 'matches'
                    ? `${outcome.summary.matches} matches across ${outcome.summary.gaps_with_matches} gaps`
                    : key === 'idea'
                      ? `${outcome.summary.roots} roots · ${outcome.summary.promoted} pre-screen PASS · ${outcome.summary.final} final`
                      : `verdict ${outcome.summary.verdict} · ${outcome.summary.errors} errors`,
          model_status: key === 'idea' ? 'validated' : 'not_attempted'
        };
      });
    }

    const stageSummaries = {
      literature: stageByKey(job, 'literature').summary,
      evidence: stageByKey(job, 'evidence').summary,
      gap: stageByKey(job, 'gap').summary,
      matches: stageByKey(job, 'matches').summary,
      idea: stageByKey(job, 'idea').summary,
      critic: stageByKey(job, 'critic').summary,
      finished_at: new Date().toISOString()
    };

    let decisionDoc = null;
    await runStage(job, 'verifier', async () => {
      const d = await runVerifier(job, dir);
      decisionDoc = d;
      if (!d) {
        return {
          summary: { status: 'unavailable', scored: 0, selected: [] },
          detail: 'verifier unavailable; deterministic ranking only',
          model_status: 'skipped'
        };
      }
      const top = (d.candidates || [])[0] || {};
      return {
        summary: {
          status: 'scored',
          scored: (d.candidates || []).length,
          selected: d.selected || [],
          top: top.id || null,
          overall: top.overall ?? null
        },
        detail: `${(d.candidates || []).length} candidates · top ${top.id || '—'} · overall ${top.overall ?? '—'}`,
        model_status: 'validated'
      };
    });
    const result = await parseRunArtifacts(dir, {
      anchor: job.anchor,
      stages: stageSummaries
    });
    if (decisionDoc) result.decision = decisionDoc;
    result.stages = {
      ...(result.stages || {}),
      verifier: stageByKey(job, 'verifier').summary,
      finished_at: new Date().toISOString()
    };

    const presentArtifacts = await listArtifacts(dir);
    const summary = {
      schema_version: '1.0',
      generated_at: new Date().toISOString(),
      orchestrator: PRODUCT,
      problem_anchor: job.direction,
      work_mode: job.mode,
      mode: 'Qwen proposals + verbatim evidence',
      capability_boundary: CAPABILITY_BOUNDARY,
      model: {
        base_url: model.base_url,
        model: model.model,
        reachable: model.reachable
      },
      stages: {
        lit_survey: stageByKey(job, 'literature').summary,
        evidence: stageByKey(job, 'evidence').summary,
        gap: stageByKey(job, 'gap').summary,
        matches: stageByKey(job, 'matches').summary,
        idea: stageByKey(job, 'idea').summary,
        critic: stageByKey(job, 'critic').summary,
        verifier: stageByKey(job, 'verifier').summary
      },
      artifacts: presentArtifacts.map((artifact) => artifact.path)
    };
    await writeJson(dir, 'RUN_SUMMARY.json', summary);

    job.result = result;
    job.artifact_count = presentArtifacts.length;
    job.status = 'complete';
    job.finished_at = new Date().toISOString();
    job.duration_ms = Date.parse(job.finished_at) - Date.parse(job.started_at);
    log(
      job,
      'info',
      'system',
      `推演完成：${result.stats.final} 个最终提案 · critic ${result.stats.critic_verdict} · ` +
        `${job.duration_ms} ms`
    );
    await saveJob(job);
  } catch (error) {
    job.status = 'failed';
    job.finished_at = new Date().toISOString();
    job.duration_ms = job.started_at
      ? Date.parse(job.finished_at) - Date.parse(job.started_at)
      : null;
    job.error = String(error?.message || error).slice(0, 4000);
    log(job, 'error', 'system', `推演失败：${job.error}`);
    await saveJob(job);
  } finally {
    active.delete(job.id);
  }
}

/* ------------------------------------------------------------------ */
/* API                                                                 */
/* ------------------------------------------------------------------ */

app.get('/api/health', async (_req, res) => {
  const [model, engineExists] = await Promise.all([
    modelHealth(),
    fs
      .access(config.engine)
      .then(() => true)
      .catch(() => false)
  ]);
  res.json({
    ok: engineExists,
    product: PRODUCT,
    version: VERSION,
    uptime_s: Math.round(process.uptime()),
    scope: ['problem anchor', 'literature survey', 'evidence spans', 'gap analysis', 'limitation × mechanism matches', 'idea generation', 'critic', 'learned verifier'],
    port: config.port,
    engine: { path: path.relative(REPO_ROOT, config.engine), exists: engineExists },
    papers: config.papers ? { path: path.relative(REPO_ROOT, config.papers), exists: true } : null,
    model,
    active_runs: active.size,
    capability_boundary: CAPABILITY_BOUNDARY
  });
});

app.get('/api/config', (_req, res) => {
  res.json(publicConfig());
});

app.get('/api/runs', async (_req, res) => {
  try {
    const entries = await fs.readdir(config.runsDir, { withFileTypes: true });
    const items = [];
    for (const entry of entries) {
      if (!entry.isDirectory() || !entry.name.startsWith('RUN-')) continue;
      try {
        const raw = await fs.readFile(path.join(config.runsDir, entry.name, 'job.json'), 'utf8');
        const job = JSON.parse(raw);
        items.push({
          id: job.id,
          direction: job.direction,
          status: job.status,
          created_at: job.created_at,
          duration_ms: job.duration_ms,
          final: job.result?.stats?.final ?? null,
          critic: job.result?.stats?.critic_verdict ?? null,
          degraded: job.degraded
        });
      } catch {
        /* ignore incomplete run directories */
      }
    }
    items.sort((a, b) => String(b.created_at).localeCompare(String(a.created_at)));
    res.json({ runs: items.slice(0, 12) });
  } catch {
    res.json({ runs: [] });
  }
});

app.post('/api/retrieve', async (req, res) => {
  const query = safeDirection(req.body?.query);
  if (query.length < 3 || query.length > 300) {
    return res.status(400).json({ error: '检索词长度需在 3–300 字符' });
  }
  const dir = path.join(config.runsDir, 'retrieval');
  await fs.mkdir(dir, { recursive: true });
  const id = `RET-${Date.now()}-${crypto.randomBytes(3).toString('hex')}`;
  const out = path.join(dir, `${id}.json`);
  const script = path.join(REPO_ROOT, 'scripts/retrieval/fetch_arxiv.py');
  try {
    await execFileAsync('python3', ['-I', script, '--query', query, '--limit', '8',
      '--out', out, '--metadata',
      '--llm-base', config.rewriteBaseUrl || config.ideaApiBase || config.llm.baseUrl,
      '--llm-model', config.ideaModel || config.llm.model], {
      cwd: REPO_ROOT, timeout: 120000, maxBuffer: 8 * 1024 * 1024
    });
    const doc = JSON.parse(await fs.readFile(out, 'utf8'));
    const papers = Array.isArray(doc) ? doc : (doc.papers || []);
    return res.json({
      id,
      path: path.relative(REPO_ROOT, out),
      papers,
      query: doc.query || query,
      resolved_query: doc.resolved_query || query,
      retrieved_at: doc.retrieved_at || new Date().toISOString(),
      source: doc.source || 'arxiv-api'
    });
  } catch (error) {
    const detail = [error?.stderr, error?.message]
      .filter(Boolean)
      .join(' ')
      .replace(/\s+/g, ' ')
      .slice(0, 320);
    return res.status(502).json({
      error: `arXiv 检索失败（真实 API，非 mock）：${detail}`
    });
  }
});

app.post('/api/kb/upload', async (req, res) => {
  const files = Array.isArray(req.body?.files) ? req.body.files : [];
  if (files.length < 2 || files.length > 12) {
    return res.status(400).json({ error: '请一次导入 2–12 个本地文件（PDF / DOCX / MD / TXT）' });
  }
  const allowedExt = new Set(['.pdf', '.docx', '.md', '.txt', '.html', '.htm']);
  const id = `KB-${Date.now()}-${crypto.randomBytes(3).toString('hex')}`;
  const dir = path.join(config.runsDir, 'kb', id);
  const rawDir = path.join(dir, 'raw');
  await fs.mkdir(rawDir, { recursive: true });
  const saved = [];
  let totalBytes = 0;
  try {
    for (const [index, file] of files.entries()) {
      const name = String(file?.name || `document-${index + 1}`)
        .replace(/[\\/]/g, '_')
        .replace(/[^\w.\-() 一-鿿]/g, '_')
        .slice(0, 120);
      const ext = path.extname(name).toLowerCase();
      if (!allowedExt.has(ext)) {
        throw new Error(`unsupported file type: ${name}`);
      }
      const data = String(file?.data_b64 || '');
      if (!data) throw new Error(`empty file: ${name}`);
      const buffer = Buffer.from(data, 'base64');
      if (!buffer.length || buffer.length > 15 * 1024 * 1024) {
        throw new Error(`file must be 1 byte–15 MB: ${name}`);
      }
      totalBytes += buffer.length;
      if (totalBytes > 20 * 1024 * 1024) {
        throw new Error('total local corpus must be <= 20 MB');
      }
      const target = path.join(rawDir, `${String(index + 1).padStart(2, '0')}-${name}`);
      await fs.writeFile(target, buffer);
      saved.push(target);
    }
    const script = path.join(REPO_ROOT, 'scripts/kb/ingest.py');
    await execFileAsync('python3', ['-I', script, '--out', dir, '--files', ...saved], {
      cwd: REPO_ROOT, timeout: 120000, maxBuffer: 8 * 1024 * 1024
    });
    const doc = JSON.parse(await fs.readFile(path.join(dir, 'papers.json'), 'utf8'));
    return res.json({
      id,
      path: path.relative(REPO_ROOT, path.join(dir, 'papers.json')),
      papers: doc.papers || [],
      source: 'local-kb',
      created_at: doc.created_at || new Date().toISOString()
    });
  } catch (error) {
    await fs.rm(dir, { recursive: true, force: true }).catch(() => {});
    return res.status(400).json({
      error: `local corpus rejected: ${String(error?.message || error).slice(0, 300)}`
    });
  }
});

app.post('/api/runs', async (req, res) => {
  const direction = safeDirection(req.body?.direction);
  if (direction.length < 3) {
    return res.status(400).json({ error: '研究命题过短（至少 3 个字符）' });
  }
  if (direction.length > config.maxDirectionChars) {
    return res
      .status(400)
      .json({ error: `研究命题过长（最多 ${config.maxDirectionChars} 个字符）` });
  }
  if (!/[A-Za-z一-鿿]/.test(direction)) {
    return res.status(400).json({ error: '研究命题必须包含文字内容' });
  }
  if (active.size >= 2) {
    return res.status(429).json({ error: '当前已有推演任务运行中，请稍后再试' });
  }
  const mode = ['research', 'lab', 'teaching'].includes(req.body?.mode)
    ? req.body.mode
    : 'research';
  if (!req.body?.papers_path) {
    return res.status(400).json({
      error: mode === 'lab'
        ? '请先导入至少 2 份本地 PDF / DOCX / Markdown / 文本'
        : '请先联网检索真实论文（最多 8 篇，DOI 由 arXiv API 返回），再开始推演'
    });
  }
  const candidate = String(req.body.papers_path);
  const resolved = path.resolve(REPO_ROOT, candidate);
  const allowed = [path.resolve(
    config.runsDir,
    mode === 'lab' ? 'kb' : 'retrieval'
  )];
  if (!allowed.some((root) => resolved === root || resolved.startsWith(root + path.sep))) {
    return res.status(400).json({
      error: mode === 'lab'
        ? 'papers_path not allowed: upload a local corpus first'
        : 'papers_path not allowed: use /api/retrieve first'
    });
  }
  const papersPath = path.relative(REPO_ROOT, resolved);
  const job = makeJob(direction, papersPath, mode);
  runs.set(job.id, job);
  await saveJob(job);
  log(job, 'info', 'system', `任务已创建：${job.id}`);
  res.status(202).json({ run: publicJob(job) });
  void executeRun(job);
});

app.get('/api/runs/:id', async (req, res) => {
  const job = await loadJob(req.params.id);
  if (!job) return res.status(404).json({ error: 'run not found' });
  res.json({ run: publicJob(job) });
});

app.get('/api/runs/:id/artifacts', async (req, res) => {
  const job = await loadJob(req.params.id);
  if (!job) return res.status(404).json({ error: 'run not found' });
  const artifacts = await listArtifacts(runDir(job.id));
  res.json({ run_id: job.id, artifacts });
});

app.get('/api/runs/:id/artifact', async (req, res) => {
  const job = await loadJob(req.params.id);
  if (!job) return res.status(404).json({ error: 'run not found' });
  const relative = String(req.query.path || '');
  const artifact = await readArtifact(runDir(job.id), relative);
  if (!artifact) return res.status(404).json({ error: 'artifact not found or not whitelisted' });
  res.json(artifact);
});

app.get('/api/runs/:id/download', async (req, res) => {
  const job = await loadJob(req.params.id);
  if (!job) return res.status(404).json({ error: 'run not found' });
  const dir = runDir(job.id);
  const artifacts = {};
  const artifactHashes = {};
  for (const def of ARTIFACT_DEFS) {
    const artifact = await readArtifact(dir, def.path);
    if (artifact) {
      artifacts[def.path] = artifact.content;
      artifactHashes[def.path] = crypto.createHash('sha256')
        .update(String(artifact.content)).digest('hex');
    }
  }
  const bundle = {
    product: PRODUCT,
    product_version: VERSION,
    exported_at: new Date().toISOString(),
    capability_boundary: CAPABILITY_BOUNDARY,
    run: publicJob(job),
    evidence_manifest: {
      algorithm: 'sha256',
      artifacts: artifactHashes,
      note: 'Hashes cover the raw artifact text in this bundle.'
    },
    artifacts
  };
  res.setHeader('Content-Type', 'application/json; charset=utf-8');
  res.setHeader('Content-Disposition', `attachment; filename="${job.id}.json"`);
  res.send(JSON.stringify(bundle, null, 2));
});

function publicJob(job) {
  return job;
}

async function loadJob(id) {
  if (!/^RUN-[A-Za-z0-9-]+$/.test(String(id))) return null;
  if (runs.has(id)) return runs.get(id);
  try {
    const raw = await fs.readFile(path.join(runDir(id), 'job.json'), 'utf8');
    const job = JSON.parse(raw);
    runs.set(id, job);
    return job;
  } catch {
    return null;
  }
}

app.post('/api/runs/:id/select', async (req, res) => {
  const job = await loadJob(req.params.id);
  if (!job) return res.status(404).json({ error: 'run not found' });
  const ideaId = String(req.body?.idea_id || '').trim();
  const node = (job.result?.candidates || []).find((c) => c.id === ideaId);
  if (!node) return res.status(400).json({ error: 'unknown idea id for this run' });
  const selection = {
    run_id: job.id,
    idea_id: node.id,
    title: (job.result?.language === 'zh' && node.localized?.idea_title)
      ? node.localized.idea_title
      : (node.title || node.id),
    selected_at: new Date().toISOString(),
    evidence_spans: node.evidence_spans || [],
    decision_rank: (job.result?.decision?.candidates || []).find((c) => c.id === ideaId)?.rank || null,
    note: 'Human selection recorded. The system does not choose a final idea automatically.'
  };
  await writeJson(runDir(job.id), 'SELECTED_IDEA.json', selection);
  const zh = (job.result?.language || 'en') === 'zh';
  const loc = node.localized || {};
  const field = (k) => (zh ? (loc[k] || node[k]) : node[k])
    || (k === 'idea_title' ? node.title : '') || '';
  const brief = [
    zh ? '# 研究简报（人工选择）' : '# Research brief (human selection)',
    '',
    `- ${zh ? '研究命题' : 'Problem anchor'}: ${job.direction}`,
    `- ${zh ? '选中方案' : 'Selected idea'}: ${node.id} · ${field('idea_title')}`,
    `- ${zh ? '选择时间' : 'Selected at'}: ${selection.selected_at}`,
    '',
    `## ${zh ? '可证伪断言' : 'Falsifiable claim'}`,
    '',
    field('falsifiable_claim'),
    '',
    `## ${zh ? '最小实验' : 'Minimal experiment'}`,
    '',
    field('minimal_experiment'),
    '',
    `## ${zh ? '预期信号' : 'Expected signal'}`,
    '',
    field('expected_signal'),
    '',
    `## ${zh ? '证据原文' : 'Verbatim evidence'}`,
    '',
    ...((node.evidence_spans || []).map((s) => {
      const link = s.doi ? ` — DOI ${s.doi}` : s.url ? ` — ${s.url}` : ' — local document';
      return `- ${s.role} [${s.paper_id}] “${s.text}”${link}`;
    })),
    '',
    zh
      ? '> 该简报只整理已选候选的原文与计划；没有运行实验，也没有新增结论。'
      : '> This brief only restates the selected candidate and its evidence; no experiment was run and no new claim is made.',
    ''
  ].join('\n');
  await fs.writeFile(path.join(runDir(job.id), 'RESEARCH_BRIEF.md'), brief, 'utf8');
  job.selection = selection;
  await saveJob(job);
  log(job, 'info', 'human', `人工选择方案：${node.id}`);
  return res.json({ selection });
});

app.use('/api', (_req, res) => {
  res.status(404).json({ error: 'unknown API endpoint' });
});

/* ------------------------------------------------------------------ */
/* UI serving                                                          */
/* ------------------------------------------------------------------ */

if (config.dev) {
  const { createServer } = await import('vite');
  const vite = await createServer({
    root: PROJECT_DIR,
    server: { middlewareMode: true },
    appType: 'spa'
  });
  app.use(vite.middlewares);
} else {
  try {
    await fs.access(path.join(config.distDir, 'index.html'));
    app.use(express.static(config.distDir, { index: false, maxAge: '1h' }));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(config.distDir, 'index.html'));
    });
  } catch {
    app.get('*', (_req, res) => {
      res
        .status(503)
        .type('html')
        .send(
          '<pre style="font:14px monospace;padding:24px">不可思议sciforge UI is not built.\n\n' +
            'Run:  npm run build\n' +
            'Then: npm start</pre>'
        );
    });
  }
}

app.use((error, _req, res, _next) => {
  if (error?.type === 'entity.parse.failed') {
    return res.status(400).json({ error: 'invalid JSON body' });
  }
  res.status(500).json({ error: String(error?.message || 'internal error') });
});

const server = app.listen(config.port, config.host, () => {
  const mode = config.dev ? 'dev (vite middleware)' : 'production';
  console.log(`[bukesiyi-sciforge] ${mode} listening on http://${config.host}:${config.port}`);
  console.log(`[bukesiyi-sciforge] model ${config.llm.model} @ ${config.llm.baseUrl}`);
  console.log(`[bukesiyi-sciforge] engine ${config.engine}`);
  console.log(`[bukesiyi-sciforge] runs   ${config.runsDir}`);
});

function shutdown(signal) {
  console.log(`[bukesiyi-sciforge] ${signal} — shutting down`);
  server.close(() => process.exit(0));
  setTimeout(() => process.exit(0), 3000).unref();
}
process.on('SIGINT', () => shutdown('SIGINT'));
process.on('SIGTERM', () => shutdown('SIGTERM'));