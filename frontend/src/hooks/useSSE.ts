import React from 'react'

interface UseSSEOptions {
  onToken: (token: string) => void
  onDone: (metadata: { retrieval_used: boolean; sources: string[] }) => void
  onError: (error: string) => void
}

export function useSSE({ onToken, onDone, onError }: UseSSEOptions) {
  const [isStreaming, setIsStreaming] = React.useState(false)
  const abortRef = React.useRef<AbortController | null>(null)

  const sendMessage = async (message: string, params?: {
    temperature?: number
    top_p?: number
    max_new_tokens?: number
  }) => {
    setIsStreaming(true)
    const controller = new AbortController()
    abortRef.current = controller

    try {
      const response = await fetch('/api/chat/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          message,
          temperature: params?.temperature ?? 0.7,
          top_p: params?.top_p ?? 0.9,
          max_new_tokens: params?.max_new_tokens ?? 500,
        }),
        signal: controller.signal,
      })

      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`)
      }

      const reader = response.body!.getReader()
      const decoder = new TextDecoder()
      let buffer = ''

      while (true) {
        const { done, value } = await reader.read()
        if (done) break

        buffer += decoder.decode(value, { stream: true })
        const lines = buffer.split('\n')
        buffer = lines.pop() || ''

        for (const line of lines) {
          if (line.startsWith('data: ')) {
            try {
              const data = JSON.parse(line.slice(6))
              if (data.done) {
                if (data.error) {
                  onError(data.error)
                } else {
                  onDone({
                    retrieval_used: data.retrieval_used || false,
                    sources: data.sources || [],
                  })
                }
              } else if (data.token) {
                onToken(data.token)
              }
            } catch {
              // skip malformed JSON
            }
          }
        }
      }
    } catch (err: any) {
      if (err.name !== 'AbortError') {
        onError(err.message || '连接失败')
      }
    } finally {
      setIsStreaming(false)
      abortRef.current = null
    }
  }

  const stopStreaming = () => {
    abortRef.current?.abort()
    setIsStreaming(false)
  }

  return { sendMessage, stopStreaming, isStreaming }
}
