import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AlertTriangle, ArrowDown, CheckCircle2, Download, X } from 'lucide-react';

import { api } from './api.js';
import { Header } from './components/Header.jsx';
import { InputPanel } from './components/InputPanel.jsx';
import { PipelinePanel } from './components/PipelinePanel.jsx';
import { Overview } from './components/Overview.jsx';
import { IdeaSection } from './components/IdeaSection.jsx';
import { ArtifactBrowser } from './components/ArtifactBrowser.jsx';
import { Spinner } from './components/ui.jsx';

const DEMO_DIRECTION = 'Efficient long-context linear attention on Ascend NPU';

const SECTION_NAV = [
  ['section-overview', '结果'],
  ['section-ideas', '提案'],
  ['section-artifacts', '产物']
];

export default function App() {
  const [health, setHealth] = useState(null);
  const [direction, setDirection] = useState(DEMO_DIRECTION);
  const [mode, setMode] = useState('research');
  const [retrieval, setRetrieval] = useState(null);
  const [retrieving, setRetrieving] = useState(false);
  const [kb, setKb] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [runId, setRunId] = useState(null);
  const [run, setRun] = useState(null);
  const [selection, setSelection] = useState(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState(null);
  const [recent, setRecent] = useState([]);
  const [now, setNow] = useState(Date.now());
  const [activeSection, setActiveSection] = useState('section-overview');
  const [toast, setToast] = useState(null);
  const previousStatus = useRef(null);

  const refreshRecent = useCallback(() => {
    api
      .recentRuns()
      .then((data) => setRecent(data.runs || []))
      .catch(() => setRecent([]));
  }, []);

  useEffect(() => {
    let cancelled = false;
    const loadHealth = () => {
      api
        .health()
        .then((data) => {
          if (!cancelled) setHealth(data);
        })
        .catch(() => {
          if (!cancelled) setHealth({ ok: false, model: { reachable: false } });
        });
    };
    loadHealth();
    refreshRecent();
    const healthTimer = setInterval(loadHealth, 15000);
    const recentTimer = setInterval(refreshRecent, 30000);
    return () => {
      cancelled = true;
      clearInterval(healthTimer);
      clearInterval(recentTimer);
    };
  }, [refreshRecent]);

  /* Poll the active run. One effect per run id. */
  useEffect(() => {
    if (!runId) return undefined;
    let cancelled = false;
    let timer = null;
    const tick = async () => {
      try {
        const data = await api.getRun(runId);
        if (cancelled) return;
        setRun(data.run);
        if (!['complete', 'failed'].includes(data.run.status)) {
          timer = setTimeout(tick, 700);
        } else {
          refreshRecent();
        }
      } catch (err) {
        if (cancelled) return;
        setError(`无法读取推演状态：${err.message}`);
      }
    };
    tick();
    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
    };
  }, [runId, refreshRecent]);

  /* Elapsed clock. */
  useEffect(() => {
    if (!run || run.status !== 'running') return undefined;
    const timer = setInterval(() => setNow(Date.now()), 250);
    return () => clearInterval(timer);
  }, [run?.status, run?.id]);

  /* Completion toast. */
  useEffect(() => {
    const previous = previousStatus.current;
    previousStatus.current = run?.status || null;
    if (run?.status === 'complete' && previous && previous !== 'complete') {
      setToast({ id: run.id, kind: 'complete' });
      const timer = setTimeout(() => setToast(null), 9000);
      return () => clearTimeout(timer);
    }
    if (run?.status === 'failed' && previous && previous !== 'failed') {
      setToast({ id: run.id, kind: 'failed' });
      return undefined;
    }
    return undefined;
  }, [run?.status, run?.id]);

  /* Scroll spy. */
  useEffect(() => {
    if (!run?.result) return undefined;
    const onScroll = () => {
      let current = SECTION_NAV[0][0];
      for (const [id] of SECTION_NAV) {
        const element = document.getElementById(id);
        if (element && element.getBoundingClientRect().top <= 250) current = id;
      }
      setActiveSection(current);
    };
    onScroll();
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => window.removeEventListener('scroll', onScroll);
  }, [run?.result]);

  const retrieve = async (query, { quiet = false } = {}) => {
    setRetrieving(true);
    if (!quiet) setError(null);
    try {
      const data = await api.retrieve(query);
      setRetrieval(data);
      const n = data?.papers?.length || 0;
      if (n === 0) {
        setError('未检索到论文。请改用英文关键词，例如 "linear attention long context"。');
        return null;
      }
      if (n < 2) {
        setError(`仅检索到 ${n} 篇论文（推演至少需要 2 篇）。请换更通用的英文关键词。`);
        return null;
      }
      return data;
    } catch (err) {
      setError(`检索失败：${err.message}`);
      return null;
    } finally {
      setRetrieving(false);
    }
  };

  const uploadKb = async (files) => {
    setUploading(true);
    setError(null);
    try {
      const data = await api.uploadKb(files);
      setKb(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setUploading(false);
    }
  };

  const submit = async (value) => {
    const direction = String(value || '').trim();
    if (direction.length < 3) {
      setError('研究命题至少 3 个字符');
      return;
    }
    setSubmitting(true);
    setError(null);
    setToast(null);
    previousStatus.current = null;
    setRun(null);
    setRunId(null);
    setSelection(null);
    try {
      let papersPath = mode === 'lab' ? kb?.path : retrieval?.path;
      let n = mode === 'lab' ? kb?.papers?.length || 0 : retrieval?.papers?.length || 0;

      // research/teaching: arXiv is automatic in the background (not a UI step).
      if (mode !== 'lab' && (!papersPath || n < 2)) {
        setRetrieving(true);
        try {
          const data = await api.retrieve(direction);
          setRetrieval(data);
          n = data?.papers?.length || 0;
          if (n < 2) {
            setError(
              n === 0
                ? '后台检索未找到论文。请换更通用的中/英文命题后重试。'
                : `后台检索仅得到 ${n} 篇论文（至少需 2 篇）。请换更通用的命题。`
            );
            return;
          }
          papersPath = data.path;
        } finally {
          setRetrieving(false);
        }
      }

      if (!papersPath) {
        setError('请先导入至少 2 份本地文档');
        return;
      }
      if (n < 2) {
        setError(`本地文档仅 ${n} 份，至少需要 2 份。`);
        return;
      }

      const data = await api.createRun(direction, papersPath, mode);
      setRun(data.run);
      setRunId(data.run.id);
    } catch (err) {
      setError(err.message);
    } finally {
      setSubmitting(false);
    }
  };

  const selectIdea = async (ideaId) => {
    if (!runId) return;
    try {
      const data = await api.selectIdea(runId, ideaId);
      setSelection(data.selection || { idea_id: ideaId });
    } catch (err) {
      setError(err.message);
    }
  };

  const selectRecent = async (id) => {
    setError(null);
    setToast(null);
    setDirection('');
    try {
      const data = await api.getRun(id);
      setRun(data.run);
      setRunId(id);
      setSelection(data.run?.selection || null);
      if (data.run?.direction) setDirection(data.run.direction);
      if (data.run?.mode) setMode(data.run.mode);
    } catch (err) {
      setError(err.message);
    }
  };

  const download = () => {
    if (!run) return;
    window.location.href = api.downloadUrl(run.id);
  };

  const elapsed = useMemo(() => {
    if (!run) return 0;
    if (run.status === 'complete' || run.status === 'failed') return run.duration_ms || 0;
    if (!run.started_at) return 0;
    return Math.max(0, now - Date.parse(run.started_at));
  }, [run, now]);

  const result = run?.result || null;
  const isRunning = run && (run.status === 'running' || run.status === 'queued');
  const scrollTo = (id) => {
    document.getElementById(id)?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  };

  return (
    <div className="app-shell">
      <Header health={health} run={run} onDownload={download} />

      <main className="page">
        <section className="hero">
          <div className="hero-copy">
            <h1>
              从一句话，到<span className="grad">可回溯</span>的研究提案。
            </h1>
            <p>检索真实论文 → 抽取证据与缺口 → 本地 Qwen 写提案 → critic 校验 → 你来选择。</p>
          </div>
        </section>

        {error && (
          <div className="banner-error">
            <AlertTriangle size={16} />
            <span>{error}</span>
            <button type="button" onClick={() => setError(null)} aria-label="dismiss">
              <X size={14} />
            </button>
          </div>
        )}

        <div className="workspace-grid">
          <InputPanel
            value={direction}
            mode={mode}
            onModeChange={setMode}
            retrieval={retrieval}
            retrieving={retrieving}
            onRetrieve={retrieve}
            onClearRetrieval={() => setRetrieval(null)}
            kb={kb}
            uploading={uploading}
            onUpload={uploadKb}
            onClearKb={() => setKb(null)}
            onChange={setDirection}
            onSubmit={submit}
            submitting={submitting}
            disabled={Boolean(isRunning)}
            health={health}
            recent={recent}
            onSelectRecent={selectRecent}
            run={run}
          />
          <PipelinePanel run={run} elapsedMs={elapsed} now={now} health={health} />
        </div>

        {result && (
          <>
            <nav className="section-nav">
              <div className="section-nav-inner">
                {SECTION_NAV.map(([id, label]) => (
                  <button
                    type="button"
                    key={id}
                    className={`section-nav-item ${activeSection === id ? 'active' : ''}`}
                    onClick={() => scrollTo(id)}
                  >
                    {label}
                  </button>
                ))}
                <span className="section-nav-spacer" />
                <button type="button" className="btn btn-ghost btn-sm" onClick={download}>
                  <Download size={13} />
                  下载 JSON
                </button>
              </div>
            </nav>

            <div className="results">
              <Overview run={run} result={result} />
              <IdeaSection
                result={result}
                runId={runId}
                selection={selection}
                onSelectIdea={selectIdea}
              />
              <ArtifactBrowser run={run} onDownload={download} />
            </div>
          </>
        )}

        <footer className="footer">
          <div className="footer-meta">
            <span>SciForge-OSS · 仅到 idea stage · 不跑实验 / 不写论文</span>
          </div>
        </footer>
      </main>

      {toast && (
        <div className={`toast toast-${toast.kind}`}>
          {toast.kind === 'complete' ? <CheckCircle2 size={17} /> : <AlertTriangle size={17} />}
          <div>
            <strong>{toast.kind === 'complete' ? '推演完成' : '推演失败'}</strong>
            <span>
              {toast.kind === 'complete'
                ? `${run?.result?.stats?.final ?? 0} 个最终提案已冻结`
                : '查看流水线错误，未生成伪造产物'}
            </span>
          </div>
          {toast.kind === 'complete' && (
            <button
              type="button"
              onClick={() => {
                scrollTo('section-overview');
                setToast(null);
              }}
            >
              查看产物 <ArrowDown size={13} />
            </button>
          )}
          <button type="button" className="toast-close" onClick={() => setToast(null)}>
            <X size={13} />
          </button>
        </div>
      )}
    </div>
  );
}