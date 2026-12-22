import { useEffect, useRef } from 'react';
import type { ChatMessageItem, ConnectionStatus } from '../types/chat';
import { ChatMessage } from './ChatMessage';
import { TypingIndicator } from './TypingIndicator';

export function ChatWindow({
  messages,
  isTyping,
  classificationLabels,
  status,
}: {
  messages: ChatMessageItem[];
  isTyping: boolean;
  classificationLabels: Record<string, string>;
  status: ConnectionStatus;
}) {
  const containerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const container = containerRef.current;
    if (container) container.scrollTop = container.scrollHeight;
  }, [messages, isTyping]);

  return (
    <div className="chat-window" ref={containerRef} role="log" aria-live="polite">
      {messages.length === 0 && (
        <p className="chat-window__empty">
          {status === 'open'
            ? 'Напишите сообщение, чтобы начать диалог.'
            : 'Подключение к помощнику…'}
        </p>
      )}
      {messages.map((message) => (
        <ChatMessage key={message.id} message={message} classificationLabels={classificationLabels} />
      ))}
      {isTyping && <TypingIndicator />}
    </div>
  );
}
