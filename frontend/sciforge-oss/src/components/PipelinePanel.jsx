import React from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Circle,
  FileSearch,
  MinusCircle,
  ShieldCheck,
  Sparkles,
  Timer
} from 'lucide-react';
import { Spinner } from './ui.jsx';
import { formatMs } from '../format.js';

const GROUPS = [
  {
    key: 'prep',
    label: '证据准备',
    labelEn: 'EVIDENCE PREP',
    icon: FileSearch,
    stages: ['anchor', 'literature', 'evidence', 'gap', 'matches']
  },
  {
    key: 'idea',
    label: 'Qwen 提案',
    labelEn: 'QWEN PROPOSAL',
    icon: Sparkles,
    stages: ['idea']
  },
  {
    key: 'review',
    label: '评审与验证',
    labelEn: 'CRITIC + VERIFIER',
    icon: ShieldCheck,
    stages: ['critic', 'verifier']
  }
];

function StatusGlyph({ status }) {
  if (status === 'done') return <CheckCircle2 size={18} strokeWidth={2.4} />;
  if (status === 'running') return <Spinner size={16} />;
  if (status === 'error') return <AlertTriangle size={17} strokeWidth={2.4} />;
  if (status === 'skipped') return <MinusCircle size={16} strokeWidth={2.2} />;
  return <Circle size={14} strokeWidth={2} />;
}

function statusText(status) {
  if (status === 'done') return '完成';
  if (status === 'running') return '进行中';
  if (status === 'error') return '失败';
  if (status === 'skipped') return '跳过';
  return '等待';
}

function groupStatus(members) {
  if (!members.length) return 'pending';
  if (members.some((s) => s.status === 'error')) return 'error';
  if (members.some((s) => s.status === 'running')) return 'running';
  if (members.every((s) => s.status === 'skipped')) return 'skipped';
  if (members.every((s) => s.status === 'done' || s.status === 'skipped')) {
    // Mixed done + skipped: still "done" for the group, but detail must say so.
    return 'done';
  }
  return 'pending';
}

function groupDuration(members, now) {
  let ms = 0;
  for (const stage of members) {
    if (stage.status === 'running' && stage.started_at) {
      ms += Math.max(0, (now || Date.now()) - Date.parse(stage.started_at));
    } else if (stage.duration_ms) {
      ms += stage.duration_ms;
    }
  }
  return ms;
}

function groupDetail(key, members) {
  const find = (stageKey) => members.find((s) => s.key === stageKey);
  if (key === 'prep') {
    const lit = find('literature')?.summary || {};
    const ev = find('evidence')?.summary || {};
    const mat = find('matches')?.summary || {};
    const anchor = find('anchor');
    const anchorTag =
      anchor?.summary?.anchor_source === 'local-llm'
        ? ' · 锚定:LLM'
        : anchor?.summary?.anchor_source
          ? ' · 锚定:确定性'
          : '';
    return `${lit.papers ?? '—'} papers · ${ev.limitations ?? '—'} limitation spans · ${mat.matches ?? '—'} matches${anchorTag}`;
  }
  if (key === 'idea') {
    const idea = find('idea')?.summary || {};
    return `${idea.roots ?? '—'} proposals · ${idea.final ?? '—'} final`;
  }
  const critic = find('critic');
  const verifier = find('verifier');
  const criticVerdict = critic?.summary?.verdict ?? '—';
  const vStatus =
    verifier?.status === 'skipped' ||
    verifier?.summary?.status === 'unavailable' ||
    verifier?.model_status === 'skipped'
      ? 'verifier 跳过'
      : `verifier ${verifier?.summary?.scored ?? 0} scored`;
  return `critic ${criticVerdict} · ${vStatus}`;
}

export function PipelinePanel({ run, elapsedMs, now }) {
  const stages = run?.stages || [];
  const timerMs = run?.status === 'complete' ? (run.duration_ms || elapsedMs) : elapsedMs;
  const groups = GROUPS.map((def) => {
    const members = def.stages
      .map((key) => stages.find((stage) => stage.key === key))
      .filter(Boolean);
    const status = groupStatus(members);
    return {
      ...def,
      members,
      status,
      duration: groupDuration(members, now),
      detail: groupDetail(def.key, members)
    };
  });
  const active = groups.find((g) => g.status === 'running');
  const doneCount = stages.filter((s) => s.status === 'done').length;
  const skippedCount = stages.filter((s) => s.status === 'skipped').length;
  const totalStages = stages.length || 8;

  // Per-stage duration bar (makes idea bottleneck visible)
  const timed = stages.filter((s) => (s.duration_ms || 0) > 0);
  const totalTimed = timed.reduce((sum, s) => sum + (s.duration_ms || 0), 0) || 1;

  return (
    <section
      className={`panel pipeline-panel ${run ? 'has-run' : 'is-idle'} ${
        run?.status === 'complete' ? 'is-complete' : ''
      }`}
    >
      <div className="panel-head">
        <div className="panel-head-left">
          <span className={`panel-dot ${run?.status === 'running' ? 'pulse' : ''}`} />
          <div>
            <h2>推演流水线</h2>
            <p>
              {run
                ? `${doneCount}/${totalStages} 阶段` +
                  (skippedCount ? ` · ${skippedCount} 跳过` : '')
                : '证据 → 提案 → 评审'}
            </p>
          </div>
        </div>
        <div className="pipeline-head-right">
          <span className="timer-pill">
            <Timer size={13} />
            {run ? formatMs(timerMs) : '00:00'}
          </span>
          {run && (
            <span className={`run-state state-${run.status}`}>
              {run.status === 'complete'
                ? '已完成'
                : run.status === 'failed'
                  ? '已失败'
                  : run.status === 'running'
                    ? '运行中'
                    : '排队中'}
            </span>
          )}
        </div>
      </div>

      {!run ? (
        <div className="pipeline-idle">
          <h3>等待推演</h3>
          <p>左侧输入方向并「检索并推演」后，这里显示真实阶段状态。</p>
          <div className="idle-steps">
            {GROUPS.map((group) => (
              <span key={group.key}>
                <i />
                {group.label}
              </span>
            ))}
          </div>
        </div>
      ) : (
        <>
          {/* Compact path — replaces the old duplicated stepper + timeline */}
          <div className="pipeline-path">
            {groups.map((group, index) => {
              const Icon = group.icon;
              const state =
                group.status === 'error'
                  ? 'error'
                  : group.status === 'running'
                    ? 'active'
                    : group.status === 'skipped'
                      ? 'skipped'
                      : group.status === 'done'
                        ? 'done'
                        : 'pending';
              return (
                <React.Fragment key={group.key}>
                  {index > 0 && <span className={`path-line path-${state}`} />}
                  <div className={`path-step path-${state}`}>
                    <div className="path-circle">
                      {state === 'done' ? (
                        <CheckCircle2 size={16} />
                      ) : state === 'active' ? (
                        <Spinner size={14} />
                      ) : state === 'error' ? (
                        <AlertTriangle size={15} />
                      ) : state === 'skipped' ? (
                        <MinusCircle size={15} />
                      ) : (
                        <Icon size={15} />
                      )}
                    </div>
                    <div className="path-meta">
                      <strong>{group.label}</strong>
                      <span>
                        {statusText(group.status)} · {formatMs(group.duration)}
                      </span>
                    </div>
                  </div>
                </React.Fragment>
              );
            })}
          </div>

          {run.status === 'running' && active && (
            <div className="stage-now">
              当前：{active.label} · 已运行 {formatMs(active.duration)}
            </div>
          )}

          {/* Stage detail list — includes skipped honesty */}
          <div className="stage-timeline">
            {groups.map((group) => (
              <div className={`stage-row row-${group.status}`} key={group.key}>
                <div className="stage-row-icon">
                  <StatusGlyph status={group.status} />
                </div>
                <div className="stage-row-main">
                  <div className="stage-row-title">
                    <strong>{group.label}</strong>
                    <span className="stage-row-status">{statusText(group.status)}</span>
                  </div>
                  <div className="stage-row-detail">{group.detail}</div>
                </div>
                <div className="stage-row-time">{formatMs(group.duration)}</div>
              </div>
            ))}
          </div>

          {timed.length > 1 && (
            <div className="stage-bars" aria-hidden="true">
              {timed.map((stage) => {
                const pct = Math.max(2, Math.round(((stage.duration_ms || 0) / totalTimed) * 100));
                return (
                  <div className="stage-bar-row" key={`bar-${stage.key}`}>
                    <span className="stage-bar-label">{stage.label}</span>
                    <div className="stage-bar-track">
                      <i
                        className={stage.key === 'idea' ? 'is-hot' : ''}
                        style={{ width: `${pct}%` }}
                      />
                    </div>
                    <span className="stage-bar-pct">{pct}%</span>
                  </div>
                );
              })}
            </div>
          )}

          <details className="raw-stages">
            <summary>查看后端 8 个阶段</summary>
            {stages.map((stage) => (
              <div className={`stage-row row-${stage.status}`} key={stage.key}>
                <div className="stage-row-icon">
                  <StatusGlyph status={stage.status} />
                </div>
                <div className="stage-row-main">
                  <div className="stage-row-title">
                    <strong>{stage.label}</strong>
                    <span className="stage-row-status">{statusText(stage.status)}</span>
                  </div>
                  <div className="stage-row-detail">{stage.detail || '—'}</div>
                </div>
                <div className="stage-row-time">{formatMs(stage.duration_ms)}</div>
              </div>
            ))}
          </details>
        </>
      )}
    </section>
  );
}
