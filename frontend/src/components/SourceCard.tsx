import React from 'react'
import { FileText } from 'lucide-react'

interface SourceCardProps {
  sources: string[]
  visible: boolean
}

export default function SourceCard({ sources, visible }: SourceCardProps) {
  const [expanded, setExpanded] = React.useState(false)

  if (!visible || sources.length === 0) return null

  return (
    <div className="source-card">
      <div
        className="source-header"
        onClick={() => setExpanded(!expanded)}
      >
        <FileText size={14} />
        <span>参考了 {sources.length} 个文档来源</span>
        <button className="source-toggle">
          {expanded ? '收起 ▲' : '展开 ▼'}
        </button>
      </div>
      {expanded && (
        <div className="source-list">
          {sources.map((source, i) => (
            <div key={i} className="source-item">
              <span className="source-num">{i + 1}</span>
              <span className="source-name">{source}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
