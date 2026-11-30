import React from 'react';
import { BookOpenText, BrainCircuit, ScanSearch, Sparkles, Target } from 'lucide-react';
import { Badge, SectionHeader, StatTile } from './ui.jsx';
import { formatDateTime, formatMs } from '../format.js';

export function Overview({ run, result }) {
  const stats = result.stats;
  const criticOk = stats.critic_verdict === 'PASS';
  const anchor = result.anchor || run.anchor || {};
  const statement = anchor.problem_statement || run.direction;
  const hypothesis = anchor.core_hypothesis || '';
  const contrast = anchor.paradigm_contrast || '';
  const source = anchor.anchor_source || 'deterministic';

  return (
    <section id="section-overview" className="result-section">
      <SectionHeader
        index="00"
        kicker="RUN OVERVIEW"
        title="推演总览"
        subtitle={run.direction}
        right={
          <div className="header-badges">
            <Badge tone={criticOk ? 'green' : 'red'} dot>
              critic {stats.critic_verdict}
            </Badge>
            <Badge tone={run.degraded ? 'amber' : 'blue'} dot>
              {run.degraded ? '模型离线' : '证据提案'}
            </Badge>
          </div>
        }
      />

      <div className="overview-banner">
        <div className="overview-banner-main">
          <div className="banner-kicker">
            <Target size={14} />
            问题锚定
            <span className="banner-source">
              {source === 'local-llm' ? '本地模型' : '确定性'}
            </span>
          </div>
          {/* Prefer the user's direction as the headline — not a boilerplate question. */}
          <h3 className="anchor-title">{run.direction}</h3>
          {statement && statement !== run.direction && (
            <p className="anchor-statement">{statement}</p>
          )}
          {hypothesis && (
            <div className="anchor-block">
              <span className="anchor-label">核心假说</span>
              <p>{hypothesis}</p>
            </div>
          )}
          {contrast && (
            <div className="anchor-block">
              <span className="anchor-label">范式对比</span>
              <p>{contrast}</p>
            </div>
          )}
          <div className="banner-meta">
            <span>{run.id}</span>
            <span>{formatDateTime(run.created_at)}</span>
            <span>{formatMs(run.duration_ms)}</span>
          </div>
        </div>
      </div>

      <div className="stat-grid">
        <StatTile
          icon={BookOpenText}
          value={stats.papers}
          label="文献证据"
          sub={`近两年 ${Math.round(stats.recency_ratio * 100)}%`}
          tone="blue"
        />
        <StatTile icon={ScanSearch} value={stats.gaps} label="研究缺口" tone="violet" />
        <StatTile
          icon={BrainCircuit}
          value={stats.candidates}
          label="候选"
          sub={`${stats.passed_threshold} 条过预筛`}
          tone="teal"
        />
        <StatTile icon={Sparkles} value={stats.final} label="最终提案" tone="blue" />
      </div>
    </section>
  );
}
