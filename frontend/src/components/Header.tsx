import type { ConnectionStatus } from '../types/chat';

const STATUS_TEXT: Record<ConnectionStatus, string> = {
  connecting: 'Подключение…',
  open: 'Соединение установлено',
  reconnecting: 'Переподключение…',
  closed: 'Соединение закрыто',
};

export function Header({ status }: { status: ConnectionStatus }) {
  return (
    <header className="app-header">
      <div className="app-header__brand">
        <div className="app-header__icon" aria-hidden="true">🩺</div>
        <div>
          <h1>Грипп — ИИ-помощник</h1>
          <p>Информационная оценка симптомов. Не заменяет врача.</p>
        </div>
      </div>
      <div className={`connection-status connection-status--${status}`} role="status">
        <span className="connection-status__dot" aria-hidden="true" />
        {STATUS_TEXT[status]}
      </div>
    </header>
  );
}
