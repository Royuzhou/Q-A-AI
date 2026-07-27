import React, { useState } from 'react'
import ChatHistory from './components/ChatHistory'
import ChatMessage from './components/ChatMessage'
import ChatInput from './components/ChatInput'
import ThinkingBlock from './components/ThinkingBlock'
import SourceCard from './components/SourceCard'
import { useSSE } from './hooks/useSSE'
import { Sun, Moon, GraduationCap } from 'lucide-react'

interface Message {
  role: 'user' | 'assistant'
  content: string
}

export default function App() {
  const [messages, setMessages] = useState<Message[]>([])
  const [streamingContent, setStreamingContent] = useState('')
  const [isThinking, setIsThinking] = useState(false)
  const [showSources, setShowSources] = useState(false)
  const [lastSources, setLastSources] = useState<string[]>([])
  const [darkMode, setDarkMode] = useState(true)

  const { sendMessage, stopStreaming, isStreaming } = useSSE({
    onToken: (token) => {
      setIsThinking(false)
      setStreamingContent((prev) => prev + token)
    },
    onDone: (metadata) => {
      setStreamingContent((prev) => {
        setMessages((msgs) => [
          ...msgs,
          { role: 'assistant', content: prev },
        ])
        return ''
      })
      if (metadata.sources.length > 0) {
        setLastSources(metadata.sources)
        setShowSources(true)
      }
    },
    onError: (error) => {
      setIsThinking(false)
      setStreamingContent('')
      setMessages((msgs) => [
        ...msgs,
        { role: 'assistant', content: `❌ 出错了：${error}` },
      ])
    },
  })

  const handleSend = (message: string) => {
    setMessages((prev) => [...prev, { role: 'user', content: message }])
    setIsThinking(true)
    setShowSources(false)
    setStreamingContent('')
    sendMessage(message)
  }

  const handleReset = async () => {
    stopStreaming()
    setMessages([])
    setStreamingContent('')
    setShowSources(false)
    try {
      await fetch('/api/chat/reset', { method: 'POST' })
    } catch {
      // ignore
    }
  }

  return (
    <div className={`app ${darkMode ? 'dark' : 'light'}`}>
      {/* Sidebar */}
      <aside className="sidebar">
        <div className="sidebar-header">
          <GraduationCap size={28} />
          <h1>校园问答 AI</h1>
        </div>
        <button className="btn-new-chat" onClick={handleReset}>
          新对话
        </button>
        <div className="sidebar-info">
          <p>基于 Qwen2.5-3B</p>
          <p>华南理工大学知识库</p>
        </div>
        <button
          className="btn-theme"
          onClick={() => setDarkMode(!darkMode)}
        >
          {darkMode ? <Sun size={18} /> : <Moon size={18} />}
          {darkMode ? '浅色模式' : '深色模式'}
        </button>
      </aside>

      {/* Main */}
      <main className="main">
        <div className="chat-container">
          {messages.length === 0 && !isStreaming && (
            <div className="welcome">
              <h2>🎓 华南理工大学校园问答 AI</h2>
              <p>我可以回答关于海外交流、转专业、辅修、招生等信息</p>
              <div className="suggestions">
                {[
                  '2023年秋季有哪些美国交流项目？',
                  '申请转专业需要什么条件？',
                  '辅修专业怎么报名？',
                  '圣母大学雅思要求多少分？',
                ].map((q) => (
                  <button
                    key={q}
                    className="suggestion-chip"
                    onClick={() => handleSend(q)}
                  >
                    {q}
                  </button>
                ))}
              </div>
            </div>
          )}

          <ChatHistory>
            {messages.map((msg, i) => (
              <ChatMessage
                key={i}
                role={msg.role}
                content={msg.content}
              />
            ))}

            {/* 思考/检索中 */}
            <ThinkingBlock
              isActive={isThinking && !streamingContent}
            />

            {/* 流式输出中 */}
            {streamingContent && (
              <ChatMessage
                role="assistant"
                content={streamingContent}
                isStreaming
              />
            )}

            {/* 来源引用 */}
            <SourceCard
              sources={lastSources}
              visible={showSources && !isStreaming}
            />
          </ChatHistory>

          <ChatInput
            onSend={handleSend}
            onStop={stopStreaming}
            isStreaming={isStreaming}
          />
        </div>
      </main>
    </div>
  )
}
