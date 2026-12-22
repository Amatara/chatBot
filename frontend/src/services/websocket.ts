import type { ConnectionStatus, ServerEvent } from '../types/chat';

const SESSION_STORAGE_KEY = 'flu-chatbot-session-id';
const MAX_RECONNECT_ATTEMPTS = 10;

export function getOrCreateSessionId(): string {
  try {
    const existing = localStorage.getItem(SESSION_STORAGE_KEY);
    if (existing) return existing;
    const created = crypto.randomUUID().replaceAll('-', '');
    localStorage.setItem(SESSION_STORAGE_KEY, created);
    return created;
  } catch {
    return crypto.randomUUID().replaceAll('-', '');
  }
}

export function resetStoredSessionId(): string {
  const created = crypto.randomUUID().replaceAll('-', '');
  try {
    localStorage.setItem(SESSION_STORAGE_KEY, created);
  } catch {
    /* localStorage недоступен — сессия живёт только в памяти */
  }
  return created;
}

export function resolveWebSocketUrl(sessionId: string): string {
  const configured = import.meta.env.VITE_WS_URL as string | undefined;
  if (configured) {
    return `${configured.replace(/\/$/, '')}/ws/chat/${sessionId}`;
  }
  // В dev-режиме Vite проксирует /ws на backend; в production nginx проксирует /ws.
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${protocol}//${window.location.host}/ws/chat/${sessionId}`;
}

export class ChatSocket {
  private socket: WebSocket | null = null;
  private sessionId: string;
  private reconnectAttempts = 0;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private manuallyClosed = false;
  private onStatusChange: (status: ConnectionStatus) => void;
  private onEvent: (event: ServerEvent) => void;

  constructor(sessionId: string, onStatusChange: (status: ConnectionStatus) => void, onEvent: (event: ServerEvent) => void) {
    this.sessionId = sessionId;
    this.onStatusChange = onStatusChange;
    this.onEvent = onEvent;
  }

  connect(): void {
    this.manuallyClosed = false;
    const status: ConnectionStatus = this.reconnectAttempts > 0 ? 'reconnecting' : 'connecting';
    this.onStatusChange(status);
    const socket = new WebSocket(resolveWebSocketUrl(this.sessionId));
    this.socket = socket;

    socket.onopen = () => {
      this.reconnectAttempts = 0;
      this.onStatusChange('open');
      // Запрашиваем восстановление: пустая сессия получит приветствие,
      // экстренная — повторное предупреждение и блокировку ввода.
      if (this.socket?.readyState === WebSocket.OPEN) {
        this.socket.send(JSON.stringify({ type: 'resync' }));
      }
    };

    socket.onmessage = (raw) => {
      try {
        const event = JSON.parse(raw.data) as ServerEvent;
        this.onEvent(event);
      } catch {
        // Некорректные данные от сервера игнорируем, соединение не разрываем.
      }
    };

    socket.onclose = () => {
      this.socket = null;
      if (this.manuallyClosed) {
        this.onStatusChange('closed');
        return;
      }
      this.onStatusChange('reconnecting');
      if (this.reconnectAttempts < MAX_RECONNECT_ATTEMPTS) {
        this.reconnectAttempts += 1;
        const delay = Math.min(1000 * 2 ** (this.reconnectAttempts - 1), 15000);
        this.reconnectTimer = setTimeout(() => this.connect(), delay);
      } else {
        this.onStatusChange('closed');
      }
    };

    socket.onerror = () => {
      // onclose обработает переподключение.
    };
  }

  sendUserMessage(messageId: string, text: string): boolean {
    if (!this.socket || this.socket.readyState !== WebSocket.OPEN) return false;
    this.socket.send(JSON.stringify({ type: 'user_message', message_id: messageId, message: text }));
    return true;
  }

  disconnect(): void {
    this.manuallyClosed = true;
    if (this.reconnectTimer) clearTimeout(this.reconnectTimer);
    this.socket?.close();
  }
}
