async function request(url, options = {}) {
  const response = await fetch(url, {
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options
  });
  const text = await response.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = { error: text.slice(0, 300) };
  }
  if (!response.ok) {
    const error = new Error(data?.error || `HTTP ${response.status}`);
    error.status = response.status;
    throw error;
  }
  return data;
}

function toBase64(buffer) {
  const bytes = new Uint8Array(buffer);
  let binary = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

export const api = {
  health: () => request('/api/health'),
  config: () => request('/api/config'),
  recentRuns: () => request('/api/runs'),
  selectIdea: (runId, ideaId) =>
    request(`/api/runs/${runId}/select`, {
      method: 'POST',
      body: JSON.stringify({ idea_id: ideaId })
    }),
  createRun: (direction, papersPath, mode = 'research') =>
    request('/api/runs', {
      method: 'POST',
      body: JSON.stringify({ direction, papers_path: papersPath, mode })
    }),
  retrieve: (query) =>
    request('/api/retrieve', { method: 'POST', body: JSON.stringify({ query }) }),
  uploadKb: async (files) => {
    const payload = [];
    let total = 0;
    for (const file of files) {
      if (file.size > 15 * 1024 * 1024) throw new Error(`${file.name} 超过 15 MB`);
      total += file.size;
      payload.push({ name: file.name, data_b64: toBase64(await file.arrayBuffer()) });
    }
    if (total > 20 * 1024 * 1024) throw new Error('本地文档总大小需 ≤ 20 MB');
    return request('/api/kb/upload', {
      method: 'POST',
      body: JSON.stringify({ files: payload })
    });
  },
  getRun: (id) => request(`/api/runs/${encodeURIComponent(id)}`),
  artifacts: (id) => request(`/api/runs/${encodeURIComponent(id)}/artifacts`),
  artifact: (id, artifactPath) =>
    request(
      `/api/runs/${encodeURIComponent(id)}/artifact?path=${encodeURIComponent(artifactPath)}`
    ),
  downloadUrl: (id) => `/api/runs/${encodeURIComponent(id)}/download`
};