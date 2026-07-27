import React from 'react'
import { Send, Square } from 'lucide-react'

interface ChatInputProps {
  onSend: (message: string) => void
  onStop: () => void
  isStreaming: boolean
}

export default function ChatInput({ onSend, onStop, isStreaming }: ChatInputProps) {
  const [input, setInput] = React.useState('')
  const textareaRef = React.useRef<HTMLTextAreaElement>(null)

  const handleSubmit = () => {
    const trimmed = input.trim()
    if (!trimmed || isStreaming) return
    onSend(trimmed)
    setInput('')
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto'
    }
  }

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      handleSubmit()
    }
  }

  const handleInput = (e: React.ChangeEvent<HTMLTextAreaElement>) => {
    setInput(e.target.value)
    // auto-resize
    const el = e.target
    el.style.height = 'auto'
    el.style.height = Math.min(el.scrollHeight, 200) + 'px'
  }

  return (
    <div className="chat-input-container">
      <div className="chat-input-wrapper">
        <textarea
          ref={textareaRef}
          className="chat-input"
          value={input}
          onChange={handleInput}
          onKeyDown={handleKeyDown}
          placeholder="输入你的问题，例如：2023年秋季有哪些海外交流项目？"
          rows={1}
          disabled={isStreaming}
        />
        {isStreaming ? (
          <button className="btn-stop" onClick={onStop} title="停止生成">
            <Square size={18} />
          </button>
        ) : (
          <button
            className="btn-send"
            onClick={handleSubmit}
            disabled={!input.trim()}
            title="发送"
          >
            <Send size={18} />
          </button>
        )}
      </div>
      <p className="input-hint">
        按 Enter 发送，Shift + Enter 换行 · 回答基于学校官方文档
      </p>
    </div>
  )
}
