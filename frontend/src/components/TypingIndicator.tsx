export function TypingIndicator() {
  return (
    <div className="chat-message chat-message--assistant" aria-live="polite">
      <div className="typing-indicator" aria-label="Бот печатает">
        <span />
        <span />
        <span />
      </div>
    </div>
  );
}
