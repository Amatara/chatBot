import { useCallback, useEffect, useRef, useState } from 'react';
import type { ChatMessageItem, ConnectionStatus, SafetyAlertInfo, ServerEvent } from '../types/chat';
import { ChatSocket, getOrCreateSessionId, resetStoredSessionId } from '../services/websocket';

const CLASSIFICATION_LABELS: Record<string, string> = {
  flu_like: 'Симптомы могут быть похожи на грипп',
  not_flu_like: 'Явного сходства с гриппом не выявлено',
  uncertain: 'Недостаточно данных для оценки',
};

export function useChat() {
  const [messages, setMessages] = useState<ChatMessageItem[]>([]);
  const [status, setStatus] = useState<ConnectionStatus>('connecting');
  const [isWaiting, setIsWaiting] = useState(false);
  const [isTyping, setIsTyping] = useState(false);
  const [safetyAlert, setSafetyAlert] = useState<SafetyAlertInfo | null>(null);
  const [errorText, setErrorText] = useState<string | null>(null);
  const socketRef = useRef<ChatSocket | null>(null);
  const sessionIdRef = useRef<string>(getOrCreateSessionId());
  const streamingMessageIdRef = useRef<string | null>(null);
  const sendingRef = useRef(false);

  const dropStreamingPlaceholder = useCallback(() => {
    streamingMessageIdRef.current = null;
    setMessages((prev) => prev.filter((m) => !m.streaming));
  }, []);

  const handleEvent = useCallback((event: ServerEvent) => {
    switch (event.type) {
      case 'processing':
        setIsWaiting(true);
        setIsTyping(true);
        break;
      case 'assistant_delta': {
        // Дельты основного LLM — сырой JSON, который пользователю не
        // показываем: держим пустой плейсхолдер с точками печатания
        // (ChatMessage: streaming && !text), а финальный assistant_message
        // заменит его готовым текстом.
        setIsTyping(false);
        setMessages((prev) => {
          const streamingId = streamingMessageIdRef.current;
          if (streamingId && prev.some((m) => m.id === streamingId && m.streaming)) {
            return prev;
          }
          const id = event.message_id ?? crypto.randomUUID();
          streamingMessageIdRef.current = id;
          return [...prev, { id, role: 'assistant', text: '', streaming: true }];
        });
        break;
      }
      case 'assistant_message': {
        setIsWaiting(false);
        setIsTyping(false);
        const streamingId = streamingMessageIdRef.current;
        streamingMessageIdRef.current = null;
        setMessages((prev) => {
          const idx = streamingId
            ? prev.findIndex((m) => m.id === streamingId && m.streaming)
            : -1;
          if (idx >= 0) {
            const next = [...prev];
            next[idx] = {
              ...next[idx],
              text: event.reply,
              classification: event.classification ?? null,
              streaming: false,
            };
            return next;
          }
          return [
            ...prev,
            { id: event.message_id ?? crypto.randomUUID(), role: 'assistant', text: event.reply, classification: event.classification ?? null },
          ];
        });
        break;
      }
      case 'clarification_required':
        setIsWaiting(false);
        setIsTyping(false);
        dropStreamingPlaceholder();
        setMessages((prev) => [...prev, { id: crypto.randomUUID(), role: 'assistant', text: event.reply }]);
        break;
      case 'safety_alert':
        setIsWaiting(false);
        setIsTyping(false);
        dropStreamingPlaceholder();
        setSafetyAlert({
          reply: event.reply,
          dangerType: event.danger_type ?? null,
          emergencyNumbers: event.emergency_numbers?.length ? event.emergency_numbers : ['112', '103'],
          subject: event.danger_subject === 'other' ? 'other' : 'user',
        });
        setMessages((prev) => [...prev, { id: event.message_id ?? crypto.randomUUID(), role: 'assistant', text: event.reply }]);
        break;
      case 'error':
        setIsWaiting(false);
        setIsTyping(false);
        dropStreamingPlaceholder();
        setErrorText(event.detail);
        break;
      case 'session_reset':
        setMessages([]);
        setSafetyAlert(null);
        setErrorText(null);
        setIsWaiting(false);
        setIsTyping(false);
        break;
    }
  }, [dropStreamingPlaceholder]);

  const connect = useCallback(
    (sessionId: string) => {
      socketRef.current?.disconnect();
      const socket = new ChatSocket(sessionId, setStatus, handleEvent);
      socketRef.current = socket;
      socket.connect();
    },
    [handleEvent],
  );

  useEffect(() => {
    connect(sessionIdRef.current);
    return () => socketRef.current?.disconnect();
  }, [connect]);

  // Потеря соединения во время ожидания ответа: не оставляем UI зависшим.
  useEffect(() => {
    if (status === 'reconnecting' || status === 'closed') {
      setIsWaiting(false);
      setIsTyping(false);
      dropStreamingPlaceholder();
    }
  }, [status, dropStreamingPlaceholder]);

  const sendMessage = useCallback(
    (text: string): boolean => {
      const trimmed = text.trim();
      if (!trimmed || status !== 'open' || safetyAlert || isWaiting || sendingRef.current) return false;
      const messageId = crypto.randomUUID();
      // Сначала отправляем, и только при успехе показываем оптимистичное
      // сообщение: неудача не должна оставлять фантом в истории.
      if (!socketRef.current?.sendUserMessage(messageId, trimmed)) {
        setErrorText('Нет соединения с сервером. Попробуйте ещё раз через несколько секунд.');
        return false;
      }
      sendingRef.current = true;
      streamingMessageIdRef.current = null;
      setMessages((prev) => [...prev, { id: messageId, role: 'user', text: trimmed }]);
      setIsWaiting(true);
      setIsTyping(true);
      setErrorText(null);
      return true;
    },
    [status, safetyAlert, isWaiting],
  );

  // Сбрасываем синхронный гарард при любом завершении ожидания.
  useEffect(() => {
    if (!isWaiting) sendingRef.current = false;
  }, [isWaiting]);

  const restart = useCallback(() => {
    sessionIdRef.current = resetStoredSessionId();
    setMessages([]);
    setSafetyAlert(null);
    setErrorText(null);
    setIsWaiting(false);
    setIsTyping(false);
    connect(sessionIdRef.current);
  }, [connect]);

  const reconnect = useCallback(() => {
    setErrorText(null);
    setIsWaiting(false);
    setIsTyping(false);
    connect(sessionIdRef.current);
  }, [connect]);

  return {
    messages,
    status,
    isWaiting,
    isTyping,
    safetyAlert,
    errorText,
    sendMessage,
    restart,
    reconnect,
    classificationLabels: CLASSIFICATION_LABELS,
  };
}
