import { useEffect, useRef } from 'react';

const SECTIONS: Array<{ title: string; text: string }> = [
  {
    title: 'Опрос',
    text: 'Бот задаёт вопросы пакетами — 3–4 за сообщение. Темы опроса фиксированные: температура; как началась болезнь — внезапно или постепенно; кашель; боль в горле; ломота в мышцах и суставах; головная боль; озноб; утомляемость; насморк или заложенность носа; возраст; беременность; хронические болезни; ослабленный иммунитет. Бот не переспрашивает то, что вы уже сообщили: ответы накапливаются в памяти беседы. Отвечайте свободным текстом — одним сообщением на все вопросы или на часть, в любом порядке. «Не знаю» — нормальный ответ, бот не настаивает.',
  },
  {
    title: 'Оценка',
    text: 'После опроса ключевых пунктов или через 2–3 обмена бот даёт предварительную оценку — это не диагноз. Три варианта: «Симптомы могут быть похожи на грипп» — не менее 3 характерных признака, включая температуру 38,0 °C и выше и/или ломоту; «Явного сходства с гриппом не выявлено» — только 0–1 неспецифических признака, постепенное начало, нет лихорадки и ломоты (это не исключает заболевание); «Недостаточно данных для оценки» — ключевые пункты ещё не опрошены: бот доспросит, а в финале однозначно порекомендует очный приём. В последнем ответе — общие меры самопомощи (отдых, питьё, контроль температуры) и рекомендация обратиться к врачу.',
  },
  {
    title: 'Безопасность',
    text: 'Программный модуль безопасности проверяет каждое сообщение до основной модели; его решение нельзя отменить. Три признака дают экстренное предупреждение с номерами 112 и 103: одышка, спутанность сознания, температура выше 38,0 °C дольше 3 дней. После предупреждения ввод блокируется, основная модель не вызывается — начать заново можно кнопкой «Начать заново». Если дыхание или сознание упомянуты неоднозначно, бот задаст уточняющий вопрос. Кровь в кашле, боль в груди, судороги и другие красные флаги модель может отнести к неотложным — даст срочную рекомендацию обратиться за помощью и завершит опрос.',
  },
];

export function InfoModal({ onClose }: { onClose: () => void }) {
  const closeRef = useRef<HTMLButtonElement>(null);
  const okRef = useRef<HTMLButtonElement>(null);
  const onCloseRef = useRef(onClose);

  useEffect(() => {
    onCloseRef.current = onClose;
  }, [onClose]);

  useEffect(() => {
    const previouslyFocused = document.activeElement as HTMLElement | null;
    closeRef.current?.focus();

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        onCloseRef.current();
        return;
      }
      if (event.key !== 'Tab') return;

      const focusables = [closeRef.current, okRef.current].filter(
        (el): el is HTMLButtonElement => el !== null,
      );
      if (focusables.length === 0) return;

      const currentIndex = focusables.indexOf(document.activeElement as HTMLButtonElement);
      event.preventDefault();
      let nextIndex: number;
      if (event.shiftKey) {
        nextIndex = currentIndex <= 0 ? focusables.length - 1 : currentIndex - 1;
      } else {
        nextIndex =
          currentIndex === -1 || currentIndex === focusables.length - 1 ? 0 : currentIndex + 1;
      }
      focusables[nextIndex]?.focus();
    };

    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('keydown', onKeyDown);
      previouslyFocused?.focus();
    };
  }, []);

  return (
    <div
      className="info-modal-overlay"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <div className="info-modal" role="dialog" aria-modal="true" aria-labelledby="info-modal-title">
        <h2 id="info-modal-title">Как работает помощник</h2>
        <button
          ref={closeRef}
          type="button"
          className="info-modal__close"
          aria-label="Закрыть"
          onClick={onClose}
        >
          ×
        </button>
        {SECTIONS.map((section) => (
          <section key={section.title}>
            <h3>{section.title}</h3>
            <p>{section.text}</p>
          </section>
        ))}
        <p className="info-modal__note">
          Бот не ставит диагнозы и не назначает лечение. Помощник носит
          информационный характер и не заменяет консультацию врача.
        </p>
        <button ref={okRef} type="button" className="info-modal__ok" onClick={onClose}>
          Понятно
        </button>
      </div>
    </div>
  );
}