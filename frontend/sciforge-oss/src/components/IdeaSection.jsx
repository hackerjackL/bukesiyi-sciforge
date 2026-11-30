import React, { useMemo, useState } from 'react';
import { ChevronDown, ChevronUp, GitBranch, Trophy, XCircle } from 'lucide-react';
import { Badge, AxisBars, ScoreRing, SectionHeader } from './ui.jsx';
import { PERSPECTIVE_LABELS } from '../format.js';

const FIELD_LABELS = {
  en: {
    insight: 'Insight',
    claim: 'Falsifiable claim',
    novelty: 'Novelty delta · unverified',
    experiment: 'Minimal experiment',
    signal: 'Expected signal',
    mechanism: 'Mechanism',
    boundary: 'Boundary',
    framing: 'Framing',
    evidence: 'Verbatim evidence'
  },
  zh: {
    insight: '洞察',
    claim: '可证伪断言',
    novelty: '新颖性增量 · 未验证',
    experiment: '最小实验',
    signal: '预期信号',
    mechanism: '机制',
    boundary: '边界',
    framing: '问题框架',
    evidence: '证据原文'
  }
};

function localized(proposal, field) {
  if (proposal.language === 'zh' && proposal.localized?.[field]) {
    return proposal.localized[field];
  }
  return proposal[field] || '';
}

function fieldLabels(proposal) {
  return FIELD_LABELS[proposal.language] || FIELD_LABELS.en;
}

function ProposalCard({ proposal, recommended = false, selected = false, onSelect }) {
  const [open, setOpen] = useState(false);
  const labels = fieldLabels(proposal);
  const title = localized(proposal, 'idea_title');
  const insight = localized(proposal, 'insight');
  const claim = localized(proposal, 'falsifiable_claim');
  const novelty = localized(proposal, 'novelty_delta');
  const experiment = localized(proposal, 'minimal_experiment');
  const signal = localized(proposal, 'expected_signal');
  const mechanism = localized(proposal, 'mechanism');
  const boundary = localized(proposal, 'boundary');
  const framing = localized(proposal, 'framing');
  const spans = proposal.evidence_spans || [];
  return (
    <article className={`proposal-card rank-${proposal.rank}`}>
      <div className="proposal-watermark">{String(proposal.rank).padStart(2, '0')}</div>
      <div className="proposal-head">
        <div className="proposal-title-block">
          <div className="proposal-kicker">
            <Trophy size={13} />
            RANK {proposal.rank} · FINAL PROPOSAL
          </div>
          <h3>{title || proposal.title}</h3>
          {proposal.language !== 'zh'
            && proposal.localized?.idea_title
            && /[㐀-鿿]/.test(proposal.localized.idea_title) && (
              <div className="proposal-title-zh">{proposal.localized.idea_title}</div>
            )}
          <div className="proposal-badges">
            <Badge tone="blue">{PERSPECTIVE_LABELS[proposal.perspective] || proposal.perspective}</Badge>
            <Badge tone="violet">{proposal.gap_anchor}</Badge>
            {(proposal.evidence_ids || []).map((id) => (
              <code className="evidence-code" key={id}>
                @{id}
              </code>
            ))}
            <Badge tone={proposal.composite_verdict === 'PASS' ? 'green' : 'amber'}>
              pre-screen {proposal.composite.toFixed(2)}
            </Badge>
            {recommended && <Badge tone="green">verifier 推荐</Badge>}
            {selected && <Badge tone="blue">已选择</Badge>}
          </div>
        </div>
        <div className="proposal-score">
          <ScoreRing score={proposal.score} label="evidence score" />
          {!proposal.proposal_text && (
            <div className="proposal-score-meta">
              <span>
                UCB <strong>{proposal.ucb.toFixed(2)}</strong>
              </span>
              <span>
                visits <strong>{proposal.visits}</strong>
              </span>
            </div>
          )}
        </div>
      </div>

      <div className="proposal-body">
        {proposal.proposal_text ? (
          <div className="proposal-field hero-field proposal-prose">
            <span>QWEN PROPOSAL</span>
            <p>{proposal.proposal_text}</p>
          </div>
        ) : (
          <>
            <div className="proposal-field hero-field">
              <span>{labels.insight}</span>
              <p>{insight}</p>
            </div>
            <div className="proposal-field">
              <span>{labels.claim}</span>
              <p>{claim}</p>
            </div>
            {experiment && (
              <div className="proposal-field">
                <span>{labels.experiment}</span>
                <p>{experiment}</p>
              </div>
            )}
            {signal && (
              <div className="proposal-field">
                <span>{labels.signal}</span>
                <p>{signal}</p>
              </div>
            )}
          </>
        )}
      </div>

      {proposal.language !== 'zh' && proposal.localized?.proposal_text && (
        <details className="proposal-translation">
          <summary>中文译述 · 模型翻译（以上方英文提案与逐字证据为准）</summary>
          <p>{proposal.localized.proposal_text}</p>
        </details>
      )}

      {spans.length > 0 && (
        <details className="proposal-evidence">
          <summary>
            {labels.evidence} · {spans.length} 条 · 来源
          </summary>
          {spans.slice(0, 2).map((span, index) => (
            <blockquote key={`${span.paper_id}-${index}`}>
              <em>{span.role} · {span.paper_id}</em>
              <p>“{span.text}”</p>
              {span.doi ? (
                <a href={`https://doi.org/${span.doi}`} target="_blank" rel="noreferrer">
                  DOI {span.doi}
                </a>
              ) : span.url ? (
                <a href={span.url} target="_blank" rel="noreferrer">
                  {span.url}
                </a>
              ) : (
                <span className="proposal-evidence-note">local document</span>
              )}
            </blockquote>
          ))}
        </details>
      )}

      <button
        type="button"
        className={`proposal-select ${selected ? 'is-selected' : ''}`}
        onClick={() => onSelect?.(proposal.id)}
        disabled={!onSelect}
      >
        {selected ? '已选择此方案做研究' : '选择此方案做研究'}
      </button>

      <button type="button" className="proposal-toggle" onClick={() => setOpen(!open)}>
        {open ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
        {open ? '收起方法与边界' : '展开方法、边界与证据详情'}
      </button>

      {open && (
        <div className="proposal-detail-grid">
          <div className="proposal-field">
            <span>{labels.mechanism}</span>
            <p>{mechanism}</p>
          </div>
          <div className="proposal-field">
            <span>{labels.boundary}</span>
            <p>{boundary}</p>
          </div>
          <div className="proposal-field">
            <span>{labels.framing}</span>
            <p>{framing || proposal.sketch}</p>
          </div>
          <div className="proposal-field">
            <span>{labels.novelty}</span>
            <p>{novelty}</p>
          </div>
          <div className="proposal-field proposal-axis-field">
            <span>6-axis pre-screen</span>
            <AxisBars axes={proposal.axes} verdicts={proposal.verdicts} />
          </div>
          <div className="proposal-field">
            <span>Search trace</span>
            <p>
              composite {proposal.composite.toFixed(3)} · evidence score=
              {proposal.score.toFixed(3)} · UCB={proposal.ucb.toFixed(3)} · visits{' '}
              {proposal.visits} · state {proposal.state}
            </p>
          </div>
        </div>
      )}
    </article>
  );
}

function DagLattice({ dag }) {
  const nodes = dag.nodes || [];
  const edges = dag.edges || [];
  const meta = dag.search_metadata || {};
  const layout = useMemo(() => {
    const byId = new Map(nodes.map((node) => [node.id, node]));
    const roots = nodes
      .filter((node) => !(node.parent_ids || []).length)
      .sort((a, b) => a.id.localeCompare(b.id));
    const children = nodes
      .filter((node) => (node.parent_ids || []).length)
      .sort((a, b) => a.id.localeCompare(b.id));
    const cols = Math.max(1, Math.min(6, roots.length));
    const rows = Math.max(1, Math.ceil(roots.length / cols));
    const width = 960;
    const nodeW = 128;
    const nodeH = 54;
    const gapX = 32;
    const gapY = 28;
    const startX = (width - (cols * nodeW + (cols - 1) * gapX)) / 2;
    const pos = new Map();
    roots.forEach((node, index) => {
      pos.set(node.id, {
        x: startX + (index % cols) * (nodeW + gapX),
        y: 34 + Math.floor(index / cols) * (nodeH + gapY)
      });
    });
    const childY = 34 + rows * (nodeH + gapY) + 46;
    const childStart = (width - (children.length * nodeW + Math.max(0, children.length - 1) * gapX)) / 2;
    children.forEach((node, index) => {
      pos.set(node.id, {
        x: childStart + index * (nodeW + gapX),
        y: childY
      });
    });
    return {
      byId,
      roots,
      children,
      pos,
      width,
      height: childY + nodeH + 34,
      nodeW,
      nodeH
    };
  }, [nodes]);

  const clip = (text, limit = 14) => {
    const value = String(text || '');
    return value.length > limit ? `${value.slice(0, limit - 1)}…` : value;
  };

  return (
    <div className="card dag-card">
      <div className="card-head">
        <h3>
          <GitBranch size={15} />
          IDEA DAG · Qwen 提案与证据锚点
        </h3>
        <div className="dag-meta">
          <span>{nodes.length} nodes</span>
          <span>{edges.length} crossover edges</span>
          <span>{meta.rounds_run ?? 1} generation round</span>
          <span>best {Number(meta.best_score || 0).toFixed(2)}</span>
        </div>
      </div>

      <svg
        className="dag-svg"
        viewBox={`0 0 ${layout.width} ${layout.height}`}
        role="img"
        aria-label="Idea search DAG"
      >
        <defs>
          <marker id="dag-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto">
            <path d="M0,0 L8,4 L0,8 z" className="dag-arrow-head" />
          </marker>
        </defs>
        {edges.map((edge) => {
          const from = layout.pos.get(edge.from);
          const to = layout.pos.get(edge.to);
          if (!from || !to) return null;
          const x1 = from.x + layout.nodeW / 2;
          const y1 = from.y + layout.nodeH;
          const x2 = to.x + layout.nodeW / 2;
          const y2 = to.y;
          return (
            <path
              key={`${edge.from}-${edge.to}`}
              className="dag-edge"
              d={`M${x1},${y1} C${x1},${y1 + 26} ${x2},${y2 - 26} ${x2},${y2}`}
              markerEnd="url(#dag-arrow)"
            />
          );
        })}
        {nodes.map((node) => {
          const point = layout.pos.get(node.id);
          if (!point) return null;
          const low = node.fidelity_scores?.low || {};
          const child = (node.parent_ids || []).length > 0;
          const metaText = child
            ? `child of ${node.parent_ids[0]}`
            : `root · ${node.gap_anchor}`;
          return (
            <g
              key={node.id}
              className={`dag-node node-${node.state}`}
              transform={`translate(${point.x},${point.y})`}
            >
              <title>{`${node.id} · ${node.idea_title} · score ${low.score ?? 0}`}</title>
              <rect width={layout.nodeW} height={layout.nodeH} rx="9" />
              <text x="9" y="16" className="dag-node-id">{node.id}</text>
              <text x={layout.nodeW - 9} y="16" textAnchor="end" className="dag-node-score">
                {Number(low.score ?? 0).toFixed(2)}
              </text>
              <text x="9" y="32" className="dag-node-title">{clip(node.idea_title)}</text>
              <text x="9" y="46" className="dag-node-meta">{metaText}</text>
            </g>
          );
        })}
      </svg>

      <div className="dag-edge-list">
        {edges.map((edge) => {
          const child = layout.byId.get(edge.to);
          return (
            <div className="dag-edge-row" key={`${edge.from}-${edge.to}`}>
              <code>{edge.from}</code>
              <span className="dag-arrow">→</span>
              <code>{edge.to}</code>
              <span className="dag-edge-label">
                crossover with {edge.partner} · score {Number(edge.weight ?? 0).toFixed(2)} ·{' '}
                {child?.pruned_reason || child?.state}
              </span>
            </div>
          );
        })}
      </div>

      <div className="lattice-legend">
        <span>
          <i className="lg-promoted" /> promoted (final)
        </span>
        <span>
          <i className="lg-pruned" /> pruned / deferred
        </span>
        <span className="lattice-note">
          Root UCB → crossover child (mean parent value − 0.03 composition risk) → top 1–3 by
          score with one proposal per gap anchor. No LLM rollout and no experiment.
        </span>
      </div>
    </div>
  );
}

export function IdeaSection({ result, runId, selection, onSelectIdea }) {
  const { proposals, dag, stats, language = 'en', decision } = result;
  return (
    <section id="section-ideas" className="result-section">
      <SectionHeader
        index="04"
        kicker="IDEA GENERATION"
        title="创意推演"
        subtitle="Qwen 提案 · 逐字证据 · 人工选择"
        right={
          <div className="header-badges">
            <Badge tone="blue" dot>
              {stats.candidates} candidates
            </Badge>
            <Badge tone="green">{stats.final} final</Badge>
            <Badge tone="violet">
              {language === 'zh'
                ? '中文输出'
                : proposals.some((p) => p.localized?.translation)
                  ? 'English + 中文译述'
                  : 'English output'}
            </Badge>
            {decision?.selected?.[0] && <Badge tone="green">verifier top: {decision.selected[0]}</Badge>}
          </div>
        }
      />

      <div className="idea-metrics">
        <div>
          <span>候选</span>
          <strong>{stats.roots}</strong>
        </div>
        <div>
          <span>最终</span>
          <strong>{stats.final}</strong>
        </div>
        <div>
          <span>过预筛</span>
          <strong>{stats.passed_threshold}</strong>
        </div>
      </div>

      {result.direction_language === 'zh' && language === 'en' && (
        <div className="language-note">
          中文问题 · 检索证据为英文：英文提案保留为证据语言原文，下方附模型中文译述（非逐字证据）；逐字证据与 DOI 不变。
        </div>
      )}

      <div className="proposal-list">
        {proposals.map((proposal) => (
          <ProposalCard
            proposal={proposal}
            key={proposal.id}
            recommended={proposal.id === decision?.selected?.[0]}
            selected={selection?.idea_id === proposal.id}
            onSelect={runId ? onSelectIdea : null}
          />
        ))}
      </div>

      <details className="dag-details">
        <summary>查看搜索轨迹（DAG）</summary>
        <DagLattice dag={dag} />
      </details>

      <div className="section-footnote">提案供人工筛选，不是可立项结论。</div>
    </section>
  );
}