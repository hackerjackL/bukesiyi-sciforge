import React, { useEffect, useMemo, useState } from 'react';
import {
  Download,
  FileJson,
  FileText,
  FolderOpen,
  RefreshCw,
  ShieldCheck
} from 'lucide-react';
import { api } from '../api.js';
import { formatBytes, prettyJson } from '../format.js';
import { Badge, CopyButton, SectionHeader, Spinner } from './ui.jsx';
import { Markdown } from './Markdown.jsx';

const GROUPS = [
  ['literature', 'literature/', '文献产物'],
  ['ideas', 'refine-logs/', '创意产物'],
  ['critic', 'critic', '评审产物'],
  ['decision', 'decision', '决策与选择'],
  ['run', 'run', '运行元数据']
];

export function ArtifactBrowser({ run, onDownload }) {
  const [artifacts, setArtifacts] = useState([]);
  const [selected, setSelected] = useState(null);
  const [content, setContent] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [nonce, setNonce] = useState(0);

  useEffect(() => {
    let cancelled = false;
    setError(null);
    setArtifacts([]);
    setContent(null);
    api
      .artifacts(run.id)
      .then((data) => {
        if (cancelled) return;
        const list = data.artifacts || [];
        setArtifacts(list);
        const preferred =
          list.find((artifact) => artifact.path === 'refine-logs/FINAL_PROPOSAL.md') ||
          list.find((artifact) => artifact.path === 'RUN_SUMMARY.json') ||
          list[0];
        if (preferred) setSelected(preferred.path);
      })
      .catch((err) => {
        if (!cancelled) setError(err.message);
      });
    return () => {
      cancelled = true;
    };
  }, [run.id, nonce]);

  useEffect(() => {
    if (!selected) return undefined;
    let cancelled = false;
    setLoading(true);
    setError(null);
    api
      .artifact(run.id, selected)
      .then((data) => {
        if (!cancelled) setContent(data);
      })
      .catch((err) => {
        if (!cancelled) setError(err.message);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [run.id, selected]);

  const grouped = useMemo(() => {
    const map = new Map();
    for (const item of artifacts) {
      if (!map.has(item.group)) map.set(item.group, []);
      map.get(item.group).push(item);
    }
    return map;
  }, [artifacts]);

  const selectedMeta = artifacts.find((artifact) => artifact.path === selected);
  const raw = content?.content || '';
  const rendered = content?.kind === 'json' ? prettyJson(raw) : raw;

  return (
    <section id="section-artifacts" className="result-section">
      <SectionHeader
        index="06"
        kicker="ARTIFACTS"
        title="产物浏览"
        subtitle="原始 JSON / Markdown 产物，可直接复制或整包下载"
        right={
          <div className="header-badges">
            <Badge tone="slate">{artifacts.length} files</Badge>
            <button type="button" className="btn btn-ghost btn-sm" onClick={() => setNonce(nonce + 1)}>
              <RefreshCw size={13} />
              刷新
            </button>
            <button type="button" className="btn btn-primary btn-sm" onClick={onDownload}>
              <Download size={14} />
              下载 JSON
            </button>
          </div>
        }
      />

      <div className="artifact-shell">
        <aside className="artifact-list">
          <div className="artifact-list-head">
            <FolderOpen size={14} />
            <span>{run.id}</span>
          </div>
          {GROUPS.map(([key, prefix, label]) => {
            const items = grouped.get(key) || [];
            if (!items.length) return null;
            return (
              <div className="artifact-group" key={key}>
                <div className="artifact-group-label">
                  <span>{label}</span>
                  <code>{prefix}</code>
                </div>
                {items.map((artifact) => (
                  <button
                    type="button"
                    key={artifact.path}
                    className={`artifact-item ${selected === artifact.path ? 'active' : ''}`}
                    onClick={() => setSelected(artifact.path)}
                  >
                    {artifact.kind === 'json' ? <FileJson size={13} /> : <FileText size={13} />}
                    <span className="artifact-name">{artifact.label}</span>
                    <span className="artifact-size">{formatBytes(artifact.size)}</span>
                  </button>
                ))}
              </div>
            );
          })}
          {artifacts.length === 0 && !error && (
            <div className="artifact-empty">
              <Spinner size={14} /> 载入产物…
            </div>
          )}
        </aside>

        <div className="artifact-viewer">
          <div className="artifact-viewer-head">
            <div className="artifact-path">
              {selectedMeta?.kind === 'json' ? <FileJson size={15} /> : <FileText size={15} />}
              <code>{selected || '—'}</code>
              {selectedMeta && (
                <span className="artifact-meta">
                  {formatBytes(selectedMeta.size)} · {selectedMeta.kind}
                </span>
              )}
            </div>
            <div className="artifact-viewer-actions">
              {content && <CopyButton text={raw} label="复制" />}
              <button type="button" className="btn btn-ghost btn-sm" onClick={onDownload}>
                <Download size={13} />
                全部
              </button>
            </div>
          </div>

          <div className="artifact-content">
            {loading && (
              <div className="artifact-loading">
                <Spinner size={16} /> 读取产物…
              </div>
            )}
            {error && (
              <div className="artifact-error">
                <ShieldCheck size={15} />
                {error}
              </div>
            )}
            {!loading && !error && content && content.kind === 'markdown' && (
              <Markdown source={raw} />
            )}
            {!loading && !error && content && content.kind !== 'markdown' && (
              <pre className="json-view">{rendered}</pre>
            )}
            {!loading && !error && !content && selected && (
              <div className="artifact-loading">产物为空或尚未生成。</div>
            )}
          </div>
        </div>
      </div>

      <div className="section-footnote">
        <ShieldCheck size={13} />
        产物包含确定性证据、Qwen 提案与机械审计；<code>verified_papers.json</code>
        中每篇论文标记为 provided，未做独立外部核验。
      </div>
    </section>
  );
}