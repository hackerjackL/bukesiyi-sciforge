import React, { useRef } from 'react';
import {
  ArrowRight,
  Clock3,
  FileText,
  GraduationCap,
  History,
  Library,
  Sparkles,
  Upload,
  WifiOff
} from 'lucide-react';
import { Spinner } from './ui.jsx';
import { formatClock, formatMs } from '../format.js';

const MODES = [
  { key: 'research', icon: Sparkles, label: '科研选题', sub: 'arXiv 实时检索' },
  { key: 'lab', icon: Library, label: '本地知识库', sub: '上传 PDF / 文档' },
  { key: 'teaching', icon: GraduationCap, label: '教学 / 论文', sub: '课题范围与路径' }
];

const EXAMPLES = [
  ['英文检索更稳', 'Efficient long-context linear attention on Ascend NPU'],
  ['引用与幻觉', 'Retrieval-augmented generation with verifiable citations'],
  ['不确定性', 'Uncertainty quantification for open-vocabulary object detection']
];

const MODE_COPY = {
  research: {
    title: '研究命题',
    placeholder: '一句话描述研究方向（中英文均可）'
  },
  lab: {
    title: '知识库问题',
    placeholder: '针对本地文档提出一个可验证的问题'
  },
  teaching: {
    title: '教学 / 学位论文',
    placeholder: '输入课程主题或论文方向'
  }
};

export function InputPanel({
  value,
  mode,
  onModeChange,
  onChange,
  onSubmit,
  retrieval,
  retrieving,
  onRetrieve,
  onClearRetrieval,
  kb,
  uploading,
  onUpload,
  onClearKb,
  submitting,
  disabled,
  health,
  recent,
  onSelectRecent,
  run
}) {
  const fileInput = useRef(null);
  const chars = value.trim().length;
  const modelOk = Boolean(health?.model?.reachable);
  const copy = MODE_COPY[mode] || MODE_COPY.research;
  const localPapers = kb?.papers || [];
  const busy = submitting || retrieving || uploading || disabled;

  // research/teaching: arXiv runs in the background on submit — no manual gate UI.
  // lab: local files must be uploaded first (cannot invent a corpus).
  const canSubmit =
    chars >= 3 &&
    chars <= 600 &&
    modelOk &&
    !submitting &&
    !disabled &&
    !uploading &&
    (mode === 'lab' ? Boolean(kb?.path) : true);

  return (
    <section className="panel input-panel">
      <div className="panel-head">
        <div className="panel-head-left">
          <span className="panel-dot" />
          <div>
            <h2>{copy.title}</h2>
            <p>输入方向 → 开始推演（后台自动检索证据）</p>
          </div>
        </div>
      </div>

      <div className="mode-tabs" role="tablist" aria-label="工作模式">
        {MODES.map((item) => {
          const Icon = item.icon;
          return (
            <button
              type="button"
              key={item.key}
              role="tab"
              aria-selected={mode === item.key}
              className={`mode-tab ${mode === item.key ? 'active' : ''}`}
              onClick={() => onModeChange(item.key)}
              disabled={submitting || disabled || uploading}
            >
              <Icon size={14} />
              <span>
                <strong>{item.label}</strong>
                <em>{item.sub}</em>
              </span>
            </button>
          );
        })}
      </div>

      <form
        onSubmit={(event) => {
          event.preventDefault();
          if (canSubmit) onSubmit(value.trim());
        }}
      >
        <div className="input-shell">
          <textarea
            value={value}
            onChange={(event) => onChange(event.target.value)}
            rows={3}
            maxLength={600}
            disabled={busy}
            placeholder={copy.placeholder}
            className="direction-input"
          />
          <div className="input-footer">
            <span className={`char-count ${chars > 600 ? 'over' : ''}`}>{chars} / 600</span>
            <button type="submit" className="btn btn-primary btn-launch" disabled={!canSubmit}>
              {submitting ? (
                <>
                  <Spinner size={15} />
                  {retrieving ? '检索证据…' : '推演中…'}
                </>
              ) : !modelOk ? (
                <>
                  模型未连接
                  <WifiOff size={16} />
                </>
              ) : mode === 'lab' && !kb?.path ? (
                <>
                  先导入文档
                  <ArrowRight size={16} />
                </>
              ) : (
                <>
                  开始推演
                  <ArrowRight size={16} />
                </>
              )}
            </button>
          </div>
        </div>
      </form>

      <div className="example-row">
        <span className="example-label">示例</span>
        {EXAMPLES.map(([label, example]) => (
          <button
            type="button"
            key={label}
            className={`example-chip ${value === example ? 'active' : ''}`}
            onClick={() => onChange(example)}
            disabled={submitting || disabled}
            title={example}
          >
            <b>{label}</b>
          </button>
        ))}
      </div>

      {mode === 'lab' ? (
        <>
          <div className="retrieval-row">
            <label className={`btn btn-ghost btn-sm upload-btn ${uploading ? 'busy' : ''}`}>
              {uploading ? <Spinner size={13} /> : <Upload size={13} />}
              {uploading ? '解析中…' : '导入文档'}
              <input
                ref={fileInput}
                type="file"
                multiple
                accept=".pdf,.docx,.md,.txt,.html,.htm"
                onChange={(event) => {
                  const files = Array.from(event.target.files || []);
                  event.target.value = '';
                  if (files.length) onUpload(files);
                }}
                disabled={submitting || disabled || uploading}
              />
            </label>
            <span className="retrieval-status">PDF / DOCX / MD / TXT · 2–12 份</span>
            {kb?.path && (
              <button
                type="button"
                className="retrieval-clear"
                onClick={onClearKb}
                disabled={submitting || disabled}
              >
                清除
              </button>
            )}
          </div>
          {localPapers.length > 0 ? (
            <div className="retrieval-list">
              <div className="retrieval-provenance">
                本地 {localPapers.length} 份 · 已解析 · 不上传云端
              </div>
              {localPapers.slice(0, 3).map((paper) => (
                <div key={paper.id} className="retrieval-item">
                  <strong>
                    <FileText size={11} /> {paper.title}
                  </strong>
                  <span>{paper.doi ? `DOI ${paper.doi}` : '文档内无 DOI'}</span>
                </div>
              ))}
              {localPapers.length > 3 && (
                <div className="retrieval-more">+{localPapers.length - 3} 更多</div>
              )}
            </div>
          ) : (
            <div className="kb-empty">尚未导入文档。解析在本地完成。</div>
          )}
        </>
      ) : null}

      {!modelOk && (
        <div className="engine-box offline">
          <div className="engine-icon">
            <WifiOff size={16} />
          </div>
          <div className="engine-text">
            <strong>本地模型未连接</strong>
            <span>请启动旁路服务后刷新页面</span>
          </div>
        </div>
      )}

      {recent?.length > 0 && (
        <div className="recent-block">
          <div className="recent-head">
            <History size={13} />
            <span>最近推演</span>
          </div>
          <div className="recent-list">
            {recent.slice(0, 5).map((item) => (
              <button
                type="button"
                key={item.id}
                className={`recent-item ${run?.id === item.id ? 'active' : ''}`}
                onClick={() => onSelectRecent(item.id)}
              >
                <span className={`recent-dot status-${item.status}`} aria-label={item.status} />
                <span className="recent-direction">{item.direction}</span>
                <span className="recent-meta">
                  {item.status === 'complete' ? (
                    <>
                      <Clock3 size={11} />
                      {formatClock(item.created_at)}
                    </>
                  ) : (
                    item.status
                  )}
                </span>
              </button>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}
