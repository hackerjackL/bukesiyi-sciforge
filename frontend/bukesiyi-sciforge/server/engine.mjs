/**
 * Deterministic-first SciForge idea-stage engine.
 *
 * Every factual artifact comes from `.agents/skills/_sciforge_common/sciforge.py`
 * (stdlib only, dry-run). The local Qwen3.5-0.8B is used only for optional,
 * validated rewrites; when a rewrite is empty, invalid, or overclaiming, the
 * deterministic artifact is kept and the stage is labelled `fallback`.
 *
 * Scope: problem anchor -> literature survey -> gap analysis -> idea generation
 * -> mechanical critic. No experiments, plots, method design, papers, or rebuttal.
 */
import { spawn } from 'node:child_process';
import fs from 'node:fs/promises';
import path from 'node:path';

export const STAGE_DEFS = [
  { key: 'anchor', index: 0, label: '问题锚定', labelEn: 'Problem anchor' },
  { key: 'literature', index: 1, label: '文献综述', labelEn: 'Literature survey' },
  { key: 'evidence', index: 2, label: '证据抽取', labelEn: 'Evidence spans' },
  { key: 'gap', index: 3, label: '缺口分析', labelEn: 'Gap analysis' },
  { key: 'matches', index: 4, label: '限制×机制匹配', labelEn: 'Limitation × mechanism' },
  { key: 'idea', index: 5, label: '创意推演', labelEn: 'Idea search' },
  { key: 'critic', index: 6, label: '评审冻结', labelEn: 'Mechanical critic' },
  { key: 'verifier', index: 7, label: '决策模型', labelEn: 'Learned verifier' }
];

export const ARTIFACT_DEFS = [
  { path: 'literature/verified_papers.json', group: 'literature', label: 'verified_papers.json', kind: 'json' },
  { path: 'literature/paper_notes.json', group: 'literature', label: 'paper_notes.json', kind: 'json' },
  { path: 'literature/landscape_report.md', group: 'literature', label: 'landscape_report.md', kind: 'markdown' },
  { path: 'literature/GAP_REPORT.md', group: 'literature', label: 'GAP_REPORT.md', kind: 'markdown' },
  { path: 'literature/gaps.json', group: 'literature', label: 'gaps.json', kind: 'json' },
  { path: 'literature/GAP_ANCHORS.json', group: 'literature', label: 'GAP_ANCHORS.json', kind: 'json' },
  { path: 'literature/VERIFICATION_LOG.md', group: 'literature', label: 'VERIFICATION_LOG.md', kind: 'markdown' },
  { path: 'literature/EVIDENCE_TABLE.json', group: 'literature', label: 'EVIDENCE_TABLE.json', kind: 'json' },
  { path: 'literature/EVIDENCE_TABLE.md', group: 'literature', label: 'EVIDENCE_TABLE.md', kind: 'markdown' },
  { path: 'literature/MATCHES.json', group: 'literature', label: 'MATCHES.json', kind: 'json' },
  { path: 'literature/MATCHES.md', group: 'literature', label: 'MATCHES.md', kind: 'markdown' },
  { path: 'refine-logs/IDEA_CANDIDATES.md', group: 'ideas', label: 'IDEA_CANDIDATES.md', kind: 'markdown' },
  { path: 'refine-logs/IDEA_DAG.json', group: 'ideas', label: 'IDEA_DAG.json', kind: 'json' },
  { path: 'refine-logs/SEARCH_LOG.md', group: 'ideas', label: 'SEARCH_LOG.md', kind: 'markdown' },
  { path: 'refine-logs/FINAL_PROPOSAL.md', group: 'ideas', label: 'FINAL_PROPOSAL.md', kind: 'markdown' },
  { path: 'refine-logs/GAP_ANCHOR_LOG.md', group: 'ideas', label: 'GAP_ANCHOR_LOG.md', kind: 'markdown' },
  { path: 'refine-logs/CRITIC_AUDIT.json', group: 'critic', label: 'CRITIC_AUDIT.json', kind: 'json' },
  { path: 'refine-logs/CRITIC_REPORT.md', group: 'critic', label: 'CRITIC_REPORT.md', kind: 'markdown' },
  { path: 'refine-logs/DECISION.json', group: 'decision', label: 'DECISION.json', kind: 'json' },
  { path: 'refine-logs/RECOMMENDATION.md', group: 'decision', label: 'RECOMMENDATION.md', kind: 'markdown' },
  { path: 'SELECTED_IDEA.json', group: 'decision', label: 'SELECTED_IDEA.json', kind: 'json' },
  { path: 'RESEARCH_BRIEF.md', group: 'decision', label: 'RESEARCH_BRIEF.md', kind: 'markdown' },
  { path: 'RUN_SUMMARY.json', group: 'run', label: 'RUN_SUMMARY.json', kind: 'json' },
  { path: 'ANCHOR.json', group: 'run', label: 'ANCHOR.json', kind: 'json' }
];

const ARTIFACT_WHITELIST = new Set(ARTIFACT_DEFS.map((a) => a.path));

const TERM_STOPWORDS = new Set([
  'the', 'and', 'for', 'with', 'without', 'from', 'into', 'under', 'over', 'about',
  'using', 'used', 'use', 'based', 'toward', 'towards', 'via', 'per', 'this', 'that',
  'these', 'those', 'their', 'there', 'which', 'while', 'when', 'where', 'what',
  'how', 'why', 'can', 'could', 'should', 'would', 'will', 'may', 'might', 'must',
  'not', 'nor', 'but', 'are', 'was', 'were', 'been', 'being', 'has', 'have', 'had',
  'does', 'did', 'doing', 'its', 'our', 'your', 'his', 'her', 'they', 'them', 'we',
  'efficient', 'efficiency', 'long', 'context', 'large', 'model', 'models'
]);

const CONSTRAINT_HINTS = [
  'ascend', 'npu', 'gpu', 'cpu', 'hardware', 'long-context', 'linear', 'attention',
  'memory', 'latency', 'throughput', 'efficient', 'efficiency', 'sparse', 'quant',
  'distributed', 'training', 'inference', 'benchmark', 'dataset', 'real-time', 'edge'
];

const CONTROL_RE = /[\u0000-\u0008\u000b\u000c\u000e-\u001f]/;

export function safeDirection(value) {
  return String(value ?? '')
    .replace(/\s+/g, ' ')
    .replace(CONTROL_RE, '')
    .trim();
}

/* ------------------------------------------------------------------ */
/* Problem anchor (deterministic + optional local LLM enrichment)      */
/* ------------------------------------------------------------------ */

export function extractAnchor(direction) {
  const normalized = safeDirection(direction);
  const terms = [];
  const seen = new Set();
  const latin = normalized.match(/[A-Za-z][A-Za-z0-9]*(?:[-/][A-Za-z0-9]+)*/g) || [];
  const cjk = normalized.match(/[一-鿿]{2,8}/g) || [];
  for (const raw of [...latin, ...cjk]) {
    const term = raw.trim();
    const key = term.toLowerCase();
    if (!term || seen.has(key)) continue;
    if (/^[A-Za-z0-9-]+$/.test(term) && term.length < 3) continue;
    if (TERM_STOPWORDS.has(key)) continue;
    seen.add(key);
    terms.push(term);
  }
  const keyTerms = terms.slice(0, 8);
  const constraints = keyTerms.filter((term) => {
    const lower = term.toLowerCase();
    return CONSTRAINT_HINTS.some((hint) => lower.includes(hint));
  });
  const zh = /[㐀-鿿]/.test(normalized);
  const short = normalized.length > 120 ? `${normalized.slice(0, 117)}…` : normalized;
  return {
    mode: 'deterministic-extractive',
    direction: normalized,
    normalized,
    key_terms: keyTerms,
    constraints: constraints.length ? constraints : keyTerms.slice(0, 3),
    // Kept for backward-compatible artifact fields; UI prefers structured fields.
    formal_question: zh
      ? `围绕「${short}」的证据缺口与可检验候选。`
      : `Evidence gaps and testable candidates for "${short}".`,
    problem_statement: zh
      ? `研究问题：${short}`
      : `Research question: ${short}`,
    core_hypothesis: zh
      ? '在给定文献证据下，可提出至少一条锚定缺口、可被后续实验否定的候选命题。'
      : 'Given the supplied evidence, at least one gap-anchored candidate can be stated that a later experiment could reject.',
    paradigm_contrast: '',
    evidence_substrate: 'literature',
    anchor_source: 'deterministic',
    scope: 'idea stage only — evidence-grounded problem framing and idea screening',
    boundary: zh ? [
      '仅做 idea stage：不执行实验、不绘图、不做方法设计、不写论文、不做 rebuttal。',
      '证据仅限随附论文集合；引用未做独立核验（verification: provided）。',
      '任何提案在用作科研主张前必须经过人工评审。'
    ] : [
      'Idea stage only: no experiments, plots, method design, paper writing, or rebuttal.',
      'Evidence is limited to the supplied paper set; citations are not independently verified.',
      'Human review is required before any proposal is treated as a research claim.'
    ],
    success_criteria: zh ? [
      '编号可回溯的 GAP-xx，含类型与证据 id',
      'Qwen 写出 1–3 个候选，每个至少两段逐字证据',
      '每个候选锚定 GAP，并经过 critic 审计'
    ] : [
      'Traceable GAP-xx ids with type and evidence ids',
      'Qwen writes 1–3 candidates, each with at least two verbatim spans',
      'Every candidate is GAP-anchored and critic-audited'
    ],
    generated_at: new Date().toISOString()
  };
}

/** Ask local Qwen for structured anchor fields (Plan B). Never invents papers. */
export async function enrichAnchorWithLLM(anchor, { baseUrl, model, timeoutMs = 45000 } = {}) {
  const base = String(baseUrl || '').replace(/\/+$/, '');
  if (!base) return { ...anchor, anchor_source: 'deterministic' };
  const zh = /[㐀-鿿]/.test(anchor.direction || '');
  const system = zh
    ? '你是问题锚定助手。把用户的科研设想收窄成可检验的表述。只输出 JSON，不要解释。字段：problem_statement（一段：在问什么、为何值得问）、core_hypothesis（一句可证伪假说，有方向）、paradigm_contrast（一段：主流做法 vs 不同进路；可为空字符串）。不要编造文献或 DOI。'
    : 'You formalize a research idea. Output JSON only. Fields: problem_statement (one paragraph: what is asked and why it matters now), core_hypothesis (one falsifiable directional claim), paradigm_contrast (mainstream vs alternative; may be empty string). Do not invent citations or DOIs.';
  const user = `Research idea:\n${anchor.direction}`;
  try {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    const res = await fetch(`${base}/chat/completions`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: 'Bearer local-placeholder'
      },
      body: JSON.stringify({
        model: model || 'qwen3.5-0.8b',
        messages: [
          { role: 'system', content: system },
          { role: 'user', content: user }
        ],
        max_tokens: 420,
        temperature: 0.2,
        stream: false
      }),
      signal: controller.signal
    });
    clearTimeout(timer);
    if (!res.ok) throw new Error(`LLM HTTP ${res.status}`);
    const data = await res.json();
    const raw = String(data?.choices?.[0]?.message?.content || '').trim();
    const match = raw.match(/\{[\s\S]*\}/);
    if (!match) throw new Error('no JSON in model output');
    const parsed = JSON.parse(match[0]);
    const statement = String(parsed.problem_statement || '').trim();
    const hypothesis = String(parsed.core_hypothesis || '').trim();
    if (!statement && !hypothesis) throw new Error('empty structured fields');
    return {
      ...anchor,
      mode: 'llm-anchored',
      anchor_source: 'local-llm',
      problem_statement: statement || anchor.problem_statement,
      core_hypothesis: hypothesis || anchor.core_hypothesis,
      paradigm_contrast: String(parsed.paradigm_contrast || '').trim(),
      evidence_substrate: 'literature',
      generated_at: new Date().toISOString()
    };
  } catch {
    return { ...anchor, anchor_source: 'deterministic' };
  }
}

/* ------------------------------------------------------------------ */
/* Subprocess helpers                                                  */
/* ------------------------------------------------------------------ */

export function runCommand(command, args, { cwd, timeoutMs = 120000, env = {} } = {}) {
  return new Promise((resolve) => {
    const started = Date.now();
    let child;
    try {
      child = spawn(command, args, {
        cwd,
        env: {
          ...process.env,
          PYTHONUNBUFFERED: '1',
          PYTHONIOENCODING: 'utf-8',
          PYTHONHASHSEED: '0',
          ...env
        },
        stdio: ['ignore', 'pipe', 'pipe']
      });
    } catch (error) {
      resolve({ code: -1, stdout: '', stderr: String(error), timedOut: false, ms: 0 });
      return;
    }
    let stdout = '';
    let stderr = '';
    let settled = false;
    let timedOut = false;
    const timer = setTimeout(() => {
      timedOut = true;
      try {
        child.kill('SIGKILL');
      } catch {
        /* ignore */
      }
    }, timeoutMs);
    child.stdout.on('data', (chunk) => {
      stdout += chunk.toString('utf8');
      if (stdout.length > 2_000_000) stdout = stdout.slice(-1_000_000);
    });
    child.stderr.on('data', (chunk) => {
      stderr += chunk.toString('utf8');
      if (stderr.length > 500_000) stderr = stderr.slice(-250_000);
    });
    child.on('error', (error) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      resolve({
        code: -1,
        stdout,
        stderr: `${stderr}${stderr ? '\n' : ''}${String(error)}`,
        timedOut,
        ms: Date.now() - started
      });
    });
    child.on('close', (code) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      resolve({ code: code ?? -1, stdout, stderr, timedOut, ms: Date.now() - started });
    });
  });
}

function parseJsonLoose(text) {
  const trimmed = String(text || '').trim();
  if (!trimmed) return null;
  try {
    return JSON.parse(trimmed);
  } catch {
    const first = trimmed.indexOf('{');
    const last = trimmed.lastIndexOf('}');
    if (first >= 0 && last > first) {
      try {
        return JSON.parse(trimmed.slice(first, last + 1));
      } catch {
        return null;
      }
    }
    return null;
  }
}

export function stageCommand(stageKey, { dir, direction, engine, papers }) {
  if (stageKey === 'literature') {
    return {
      args: [
        engine,
        'lit-survey',
        '--papers', papers,
        '--out', dir,
        '--direction', direction,
        '--dry-run'
      ],
      allowExit: [0]
    };
  }
  if (stageKey === 'evidence') {
    return {
      args: [engine, 'evidence', '--workspace', dir],
      allowExit: [0]
    };
  }
  if (stageKey === 'gap') {
    return {
      args: [engine, 'gap', '--workspace', dir, '--direction', direction],
      allowExit: [0]
    };
  }
  if (stageKey === 'matches') {
    return {
      args: [engine, 'matches', '--workspace', dir],
      allowExit: [0]
    };
  }
  if (stageKey === 'idea') {
    return {
      args: [engine, 'idea', '--workspace', dir, '--max-final', '3'],
      allowExit: [0]
    };
  }
  if (stageKey === 'critic') {
    return {
      args: [engine, 'critic', '--workspace', dir],
      allowExit: [0, 1]
    };
  }
  throw new Error(`unknown stage: ${stageKey}`);
}

export async function runDeterministicStage(stageKey, ctx) {
  const { args, allowExit } = stageCommand(stageKey, ctx);
  const result = await runCommand('python3', args, {
    cwd: ctx.repoRoot,
    timeoutMs: ctx.timeoutMs ?? 120000
  });
  const summary = parseJsonLoose(result.stdout);
  return {
    ok: allowExit.includes(result.code) && Boolean(summary),
    exitCode: result.code,
    timedOut: result.timedOut,
    durationMs: result.ms,
    summary,
    stdout: result.stdout,
    stderr: result.stderr
  };
}

/* ------------------------------------------------------------------ */
/* Model health                                                        */
/* ------------------------------------------------------------------ */

export async function probeModel(config) {
  const started = Date.now();
  if (!config.llm.enabled) {
    return {
      reachable: false,
      enabled: false,
      base_url: config.llm.baseUrl,
      model: config.llm.model,
      error: 'SCIFORGE_LLM_ENABLED=0',
      checked_at: new Date().toISOString(),
      latency_ms: 0
    };
  }
  try {
    const response = await fetch(`${config.llm.baseUrl}/models`, {
      method: 'GET',
      headers: { Authorization: `Bearer ${config.llm.apiKey}` },
      signal: AbortSignal.timeout(2500)
    });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    const ids = Array.isArray(data?.data) ? data.data.map((item) => item.id) : [];
    return {
      reachable: true,
      enabled: true,
      base_url: config.llm.baseUrl,
      model: config.llm.model,
      served_models: ids,
      model_match: ids.includes(config.llm.model),
      checked_at: new Date().toISOString(),
      latency_ms: Date.now() - started
    };
  } catch (error) {
    return {
      reachable: false,
      enabled: true,
      base_url: config.llm.baseUrl,
      model: config.llm.model,
      error: String(error?.message || error),
      checked_at: new Date().toISOString(),
      latency_ms: Date.now() - started
    };
  }
}

/* ------------------------------------------------------------------ */
/* Artifact parsing                                                    */
/* ------------------------------------------------------------------ */

async function readJson(file) {
  try {
    return JSON.parse(await fs.readFile(file, 'utf8'));
  } catch {
    return null;
  }
}

export async function parseRunArtifacts(dir, context) {
  const papersDoc = await readJson(path.join(dir, 'literature/verified_papers.json'));
  const gapsDoc = await readJson(path.join(dir, 'literature/gaps.json'));
  const anchorsDoc = await readJson(path.join(dir, 'literature/GAP_ANCHORS.json'));
  const dagDoc = await readJson(path.join(dir, 'refine-logs/IDEA_DAG.json'));
  const criticDoc = await readJson(path.join(dir, 'refine-logs/CRITIC_AUDIT.json'));
  const decisionDoc = await readJson(path.join(dir, 'refine-logs/DECISION.json'));
  const notesDoc = await readJson(path.join(dir, 'literature/paper_notes.json'));
  const evidenceDoc = await readJson(path.join(dir, 'literature/EVIDENCE_TABLE.json'));
  const matchesDoc = await readJson(path.join(dir, 'literature/MATCHES.json'));

  const papers = Array.isArray(papersDoc?.papers) ? papersDoc.papers : [];
  const gaps = Array.isArray(gapsDoc?.gaps) ? gapsDoc.gaps : [];
  const gapAnchors = Array.isArray(anchorsDoc?.gaps) ? anchorsDoc.gaps : gaps;
  const notesById = new Map((notesDoc?.papers || []).map((note) => [note.id, note]));
  const dag = dagDoc?.idea_dag || {};
  const nodes = Array.isArray(dag.nodes) ? dag.nodes : [];
  const edges = Array.isArray(dag.edges) ? dag.edges : [];

  const candidates = nodes
    .map((node) => {
      const low = node?.fidelity_scores?.low || {};
      const pre = node?.pre_screen || {};
      const axes = {};
      const verdicts = {};
      for (const axis of [
        'novelty',
        'feasibility',
        'relevance',
        'tractability',
        'data_readiness',
        'engineering_grounding'
      ]) {
        axes[axis] = Number(pre?.[axis]?.score ?? 0);
        verdicts[axis] = pre?.[axis]?.verdict || 'UNKNOWN';
      }
      return {
        id: node.id,
        title: node.idea_title || node.id,
        sketch: node.idea_sketch || '',
        perspective: node.perspective || 'unknown',
        gap_anchor: node.gap_anchor || 'unknown',
        state: node.state || 'unknown',
        score: Number(low.score ?? 0),
        verdict: low.verdict || 'unknown',
        ucb: Number(node.ucb_score ?? 0),
        visits: Number(node.visits ?? 0),
        composite: Number(pre?._composite?.score ?? 0),
        composite_verdict: pre?._composite?.verdict || 'UNKNOWN',
        axes,
        verdicts,
        insight: node.insight || '',
        proposal_text: node.proposal_text || '',
        novelty_delta: node.novelty_delta || '',
        falsifiable_claim: node.falsifiable_claim || '',
        mechanism: node.mechanism || '',
        boundary: node.boundary || '',
        minimal_experiment: node.minimal_experiment || '',
        expected_signal: node.expected_signal || '',
        evidence_ids: Array.isArray(node.evidence_ids) ? node.evidence_ids : [],
        pruned_reason: node.pruned_reason || null,
        exploratory: node.gap_anchor === 'exploratory',
        language: node.language || 'en',
        localized: node.localized || null,
        evidence_spans: Array.isArray(node.evidence_spans) ? node.evidence_spans : [],
        evidence_match_id: node.evidence_match_id || null,
        search_methods: node.search_methods || null,
        crossover_parents: Array.isArray(node.crossover_parents) ? node.crossover_parents : []
      };
    })
    .sort((a, b) => b.score - a.score || a.id.localeCompare(b.id));

  const proposals = candidates
    .filter((candidate) => candidate.state === 'promoted')
    .map((candidate, index) => ({
      ...candidate,
      rank: index + 1
    }));

  const critic = criticDoc
    ? {
        verdict: criticDoc.verdict,
        generated_at: criticDoc.generated_at,
        claim_boundary: criticDoc.claim_boundary,
        checks: criticDoc.checks || {},
        issues: criticDoc.issues || [],
        counts: criticDoc.counts || {},
        audited_input_hashes: criticDoc.audited_input_hashes || {},
        schema_version: criticDoc.schema_version
      }
    : null;

  const stageSummaries = context?.stages || {};
  const stats = {
    papers: papers.length,
    notes: notesDoc?.papers?.length || 0,
    gaps: gaps.length,
    candidates: nodes.length,
    roots: Number(stageSummaries.idea?.roots ?? nodes.length),
    passed_threshold: Number(stageSummaries.idea?.promoted ?? 0),
    final: proposals.length,
    recency_ratio: Number(papersDoc?.recency_ratio_last_2y ?? 0),
    critic_verdict: critic?.verdict || 'UNKNOWN',
    critic_errors: Number(critic?.counts?.errors ?? 0),
    critic_warnings: Number(critic?.counts?.warnings ?? 0)
  };

  return {
    generated_at: stageSummaries.finished_at || new Date().toISOString(),
    engine: {
      schema_version: papersDoc?.schema_version || 'unknown',
      dag_schema_version: dagDoc?.schema_version || 'unknown',
      mode: dagDoc?.generator?.type === 'qwen3.5-0.8b'
        ? 'Qwen proposals + verbatim evidence'
        : 'deterministic extraction',
      literature_mode: stageSummaries.literature?.mode || 'dry-run',
      capability_boundary:
        'Deterministic stages extract verbatim evidence; Qwen3.5-0.8B writes grounded ' +
        'proposals from it. This run produced idea-stage artifacts only: no experiments, ' +
        'plots, papers, or rebuttals. Human review is mandatory.'
    },
    anchor: context?.anchor || null,
    language: dagDoc?.language || dag.language || 'en',
    direction_language: dagDoc?.direction_language || null,
    corpus_language: dagDoc?.corpus_language || null,
    evidence: evidenceDoc ? {
      policy: evidenceDoc.extraction_policy || '',
      papers: Array.isArray(evidenceDoc.papers) ? evidenceDoc.papers : []
    } : null,
    matches: Array.isArray(matchesDoc?.matches) ? matchesDoc.matches : [],
    papers: papers.map((paper) => ({
      ...paper,
      note: notesById.get(paper.id) || null
    })),
    gaps,
    gap_anchors: gapAnchors,
    candidates,
    proposals,
    dag: {
      nodes,
      edges,
      root_ids: dag.root_ids || [],
      promoted_ids: dag.promoted_ids || [],
      pruned_ids: dag.pruned_ids || [],
      search_metadata: dag.search_metadata || {},
      acyclic: critic?.checks?.dag_structure?.acyclic ?? true
    },
    critic,
    decision: decisionDoc,
    stages: stageSummaries,
    stats
  };
}

/* ------------------------------------------------------------------ */
/* Artifact access                                                     */
/* ------------------------------------------------------------------ */

export function resolveArtifact(dir, relativePath) {
  if (!ARTIFACT_WHITELIST.has(relativePath)) return null;
  const resolved = path.resolve(dir, relativePath);
  const base = path.resolve(dir) + path.sep;
  if (!resolved.startsWith(base)) return null;
  return resolved;
}

export async function listArtifacts(dir) {
  const out = [];
  for (const def of ARTIFACT_DEFS) {
    const file = resolveArtifact(dir, def.path);
    if (!file) continue;
    try {
      const stat = await fs.stat(file);
      out.push({ ...def, size: stat.size, modified_at: stat.mtime.toISOString() });
    } catch {
      /* missing artifact is omitted, never fabricated */
    }
  }
  return out;
}

export async function readArtifact(dir, relativePath) {
  const file = resolveArtifact(dir, relativePath);
  if (!file) return null;
  try {
    const content = await fs.readFile(file, 'utf8');
    const def = ARTIFACT_DEFS.find((item) => item.path === relativePath);
    return { path: relativePath, kind: def?.kind || 'text', content };
  } catch {
    return null;
  }
}