import React, { useMemo } from 'react';
import { renderMarkdown } from '../format.js';

export function Markdown({ source, className = '' }) {
  const html = useMemo(() => renderMarkdown(source), [source]);
  return <div className={`markdown ${className}`} dangerouslySetInnerHTML={{ __html: html }} />;
}