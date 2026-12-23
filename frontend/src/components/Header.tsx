import type { ConnectionStatus } from '../types/chat';

const STATUS_TEXT: Partial<Record<ConnectionStatus, string>> = {
  connecting: 'Подключение…',
  reconnecting: 'Переподключение…',
  closed: 'Соединение закрыто',
};

export function Header({
  status,
  onShowInfo,
}: {
  status: ConnectionStatus;
  onShowInfo: () => void;
}) {
  return (
    <header className="app-header">
      <div className="app-header__brand">
        <div className="app-header__icon" aria-hidden="true">🩺</div>
        <div>
          <h1>Грипп — ИИ-помощник</h1>
          <p>Информационная оценка симптомов. Не заменяет врача.</p>
        </div>
      </div>
      <div className="app-header__aside">
        <button
          type="button"
          className="app-header__help"
          onClick={onShowInfo}
          aria-label="Как это работает: вопросы и ответы"
          title="Как это работает"
        >
          ?
        </button>
        {STATUS_TEXT[status] && (
          <div className={`connection-status connection-status--${status}`} role="status">
            <span className="connection-status__dot" aria-hidden="true" />
            {STATUS_TEXT[status]}
          </div>
        )}
      </div>
    </header>
  );
}
