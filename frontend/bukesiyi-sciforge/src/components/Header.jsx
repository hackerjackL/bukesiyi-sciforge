import React from 'react';
import { Activity, Download, Wifi, WifiOff } from 'lucide-react';

export function Header({ health, run, onDownload }) {
  const modelOk = Boolean(health?.model?.reachable);
  const baseUrl = String(health?.model?.base_url || '');
  const isLocalSidecar = baseUrl.includes('18120');
  return (
    <header className="topbar">
      <div className="topbar-inner">
        <a className="brand" href="/" aria-label="不可思议sciforge home">
          <div className="brand-text">
            <div className="brand-title">
              不可思议 <span>sciforge</span>
            </div>
            <div className="brand-sub">证据优先 · 创意推演</div>
          </div>
        </a>

        <div className="topbar-center">
          <span className={`model-pill ${modelOk ? 'is-online' : 'is-offline'}`} title={baseUrl}>
            {modelOk ? <Wifi size={13} /> : <WifiOff size={13} />}
            {modelOk ? (
              <>
                <strong>{health?.model?.model || 'qwen3.5-0.8b'}</strong>
                <span>{isLocalSidecar ? '本地已连接' : '模型已连接'}</span>
              </>
            ) : (
              <span>模型未连接</span>
            )}
          </span>
        </div>

        <div className="topbar-actions">
          {run?.status === 'complete' && (
            <button type="button" className="btn btn-primary btn-sm" onClick={onDownload}>
              <Download size={14} />
              下载
            </button>
          )}
          <span className="health-dot" title={health?.ok ? 'API 正常' : 'API 异常'}>
            <Activity size={15} />
            <i className={health?.ok ? 'dot-ok' : 'dot-bad'} />
          </span>
        </div>
      </div>
    </header>
  );
}
