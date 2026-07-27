import React, { useEffect, useRef } from 'react'

interface ChatHistoryProps {
  children: React.ReactNode
}

export default function ChatHistory({ children }: ChatHistoryProps) {
  const bottomRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [children])

  return (
    <div className="chat-history">
      <div className="chat-messages">
        {children}
        <div ref={bottomRef} />
      </div>
    </div>
  )
}
