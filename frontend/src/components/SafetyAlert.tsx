import type { SafetyAlertInfo } from '../types/chat';

export function SafetyAlert({ alert, onRestart }: { alert: SafetyAlertInfo; onRestart: () => void }) {
  return (
    <section className="safety-alert" role="alert" aria-live="assertive">
      <h2>⚠️ Экстренное предупреждение</h2>
      <p>{alert.reply}</p>
      <p className="safety-alert__number">
        Номера экстренной помощи: <strong>{alert.emergencyNumbers.join(' и ')}</strong>
      </p>
      <p className="safety-alert__note">
        Обычный сценарий диалога заблокирован. Новый диалог не отменяет рекомендацию обратиться за помощью.
      </p>
      <button type="button" onClick={onRestart} className="safety-alert__button">
        Начать заново
      </button>
    </section>
  );
}
