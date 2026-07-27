import React from 'react'

interface ThinkingBlockProps {
  isActive: boolean
  content?: string
}

export default function ThinkingBlock({ isActive, content }: ThinkingBlockProps) {
  const [expanded, setExpanded] = React.useState(true)

  if (!isActive && !content) return null

  return (
    <div className="thinking-block">
      <div
        className="thinking-header"
        onClick={() => setExpanded(!expanded)}
      >
        <span className="thinking-icon">{isActive ? '⏳' : '✅'}</span>
        <span className="thinking-label">
          {isActive ? '检索中...' : '检索完成'}
        </span>
        <button className="thinking-toggle">
          {expanded ? '收起' : '展开'}
        </button>
      </div>
      {expanded && content && (
        <div className="thinking-content">{content}</div>
      )}
      {expanded && isActive && (
        <div className="thinking-content">
          <span className="thinking-dots">正在检索知识库</span>
        </div>
      )}
    </div>
  )
}
