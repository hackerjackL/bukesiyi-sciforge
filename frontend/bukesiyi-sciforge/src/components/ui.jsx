import React from 'react';
import { AXES } from '../format.js';

export function Badge({ tone = 'slate', children, dot = false, className = '' }) {
  return (
    <span className={`badge badge-${tone} ${className}`}>
      {dot && <span className="badge-dot" />}
      {children}
    </span>
  );
}

export function StatTile({ icon: Icon, value, label, sub, tone = 'blue' }) {
  return (
    <div className={`stat-tile tone-${tone}`}>
      <div className="stat-icon">
        <Icon size={18} strokeWidth={2.2} />
      </div>
      <div className="stat-value">{value}</div>
      <div className="stat-label">{label}</div>
      {sub && <div className="stat-sub">{sub}</div>}
    </div>
  );
}

export function SectionHeader({ index, kicker, title, subtitle, right }) {
  return (
    <div className="section-header">
      <div className="section-heading">
        <div className="section-index">{index}</div>
        <div>
          <div className="section-kicker">{kicker}</div>
          <h2 className="section-title">{title}</h2>
          {subtitle && <p className="section-subtitle">{subtitle}</p>}
        </div>
      </div>
      {right && <div className="section-right">{right}</div>}
    </div>
  );
}

export function ScoreRing({ score, size = 68, label = 'search', tone = 'blue' }) {
  const pct = Math.max(0, Math.min(1, Number(score) || 0));
  const radius = (size - 8) / 2;
  const circumference = 2 * Math.PI * radius;
  const offset = circumference * (1 - pct);
  return (
    <div className={`score-ring score-ring-${tone}`} style={{ width: size, height: size }}>
      <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} aria-hidden="true">
        <circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke="rgba(120,150,200,.18)"
          strokeWidth="5"
        />
        <circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke="currentColor"
          strokeWidth="5"
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={offset}
          transform={`rotate(-90 ${size / 2} ${size / 2})`}
        />
      </svg>
      <div className="score-ring-inner">
        <strong>{pct.toFixed(2)}</strong>
        <span>{label}</span>
      </div>
    </div>
  );
}

function verdictTone(verdict) {
  if (verdict === 'PASS') return 'green';
  if (verdict === 'CONSTRAINED') return 'amber';
  if (verdict === 'BLOCKED' || verdict === 'FAIL') return 'red';
  return 'slate';
}

export function AxisBars({ axes = {}, verdicts = {}, compact = false }) {
  return (
    <div className={`axis-grid ${compact ? 'axis-compact' : ''}`}>
      {AXES.map(([key, label, labelZh]) => {
        const value = Math.max(0, Math.min(1, Number(axes[key]) || 0));
        const verdict = verdicts[key] || 'UNKNOWN';
        return (
          <div className="axis-row" key={key}>
            <div className="axis-meta">
              <span className="axis-label">
                {labelZh} <em>{label}</em>
              </span>
              <span className="axis-value">{value.toFixed(2)}</span>
            </div>
            <div className="axis-track">
              <div
                className={`axis-fill fill-${verdictTone(verdict)}`}
                style={{ width: `${Math.round(value * 100)}%` }}
              />
            </div>
            {!compact && (
              <span className={`axis-verdict v-${verdictTone(verdict)}`}>{verdict}</span>
            )}
          </div>
        );
      })}
    </div>
  );
}

export function Spinner({ size = 16 }) {
  return <span className="spinner" style={{ width: size, height: size }} aria-hidden="true" />;
}

export function CopyButton({ text, label = '复制' }) {
  const [copied, setCopied] = React.useState(false);
  return (
    <button
      type="button"
      className="btn btn-ghost btn-sm"
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(text);
          setCopied(true);
          setTimeout(() => setCopied(false), 1600);
        } catch {
          setCopied(false);
        }
      }}
    >
      {copied ? '已复制' : label}
    </button>
  );
}

export function EmptyPanel({ icon: Icon, title, children }) {
  return (
    <div className="empty-panel">
      {Icon && (
        <div className="empty-icon">
          <Icon size={24} strokeWidth={1.8} />
        </div>
      )}
      <h3>{title}</h3>
      {children && <p>{children}</p>}
    </div>
  );
}

export function Percent({ value }) {
  const pct = Math.round((Number(value) || 0) * 100);
  return <span className="mono">{pct}%</span>;
}