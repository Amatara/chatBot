import { useState } from 'react';

export function ChatInput({
  onSend,
  disabled,
  isWaiting,
}: {
  onSend: (text: string) => boolean;
  disabled: boolean;
  isWaiting: boolean;
}) {
  const [value, setValue] = useState('');

  const submit = () => {
    const trimmed = value.trim();
    if (!trimmed) return;
    // Черновик очищаем только если сообщение реально ушло.
    if (onSend(trimmed)) setValue('');
  };

  return (
    <form
      className="chat-input"
      onSubmit={(event) => {
        event.preventDefault();
        submit();
      }}
    >
      <input
        type="text"
        value={value}
        placeholder={disabled ? 'Диалог заблокирован экстренным предупреждением' : 'Опишите, как вы себя чувствуете…'}
        onChange={(event) => setValue(event.target.value)}
        disabled={disabled}
        maxLength={2000}
        aria-label="Сообщение"
      />
      <button type="submit" disabled={disabled || isWaiting || !value.trim()}>
        {isWaiting ? '…' : 'Отправить'}
      </button>
    </form>
  );
}
