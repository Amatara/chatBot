import type { ReactNode } from 'react';
import type { ChatMessageItem } from '../types/chat';

const NUMBERED_LINE_RE = /^\s*\d+[.)]\s+(.*)$/;

/**
 * Разбивает текст ответа на блоки: абзацы по пустым строкам и серии
 * пронумерованных строк («1. …», «2. …») — в <ol>. Одиночные переносы
 * внутри абзаца сохраняются через white-space: pre-wrap на пузыре.
 * Перед первым текстовым блоком, идущим сразу после списка, вставляется
 * разделительная черта <hr>: она отделяет пояснение бота от вопросов опроса.
 */
function renderMessageText(text: string): ReactNode[] {
  const blocks: ReactNode[] = [];
  const paragraphs = text.split(/\n\s*\n/);
  let prevBlockIsList = false;
  let dividerInserted = false;

  paragraphs.forEach((paragraph, paragraphIndex) => {
    const lines = paragraph.split('\n');
    let pendingText: string[] = [];
    let pendingList: string[] = [];

    const flushText = () => {
      if (pendingText.length > 0) {
        if (prevBlockIsList && !dividerInserted) {
          blocks.push(
            <hr key={`hr-${paragraphIndex}-${blocks.length}`} className="chat-message__divider" />,
          );
          dividerInserted = true;
        }
        blocks.push(<p key={`p-${paragraphIndex}-${blocks.length}`}>{pendingText.join('\n')}</p>);
        pendingText = [];
        prevBlockIsList = false;
      }
    };
    const flushList = () => {
      if (pendingList.length > 0) {
        blocks.push(
          <ol key={`ol-${paragraphIndex}-${blocks.length}`}>
            {pendingList.map((item, index) => (
              <li key={index}>{item}</li>
            ))}
          </ol>,
        );
        pendingList = [];
        prevBlockIsList = true;
      }
    };

    for (const line of lines) {
      const match = NUMBERED_LINE_RE.exec(line);
      if (match) {
        flushText();
        pendingList.push(match[1]);
      } else {
        flushList();
        pendingText.push(line);
      }
    }
    flushText();
    flushList();
  });
  return blocks;
}

export function ChatMessage({
  message,
  classificationLabels,
}: {
  message: ChatMessageItem;
  classificationLabels: Record<string, string>;
}) {
  const isUser = message.role === 'user';
  return (
    <div className={`chat-message chat-message--${isUser ? 'user' : 'assistant'}`}>
      <div className="chat-message__bubble">
        {message.streaming && !message.text ? (
          <span className="typing-indicator typing-indicator--inline" aria-label="Формируется ответ">
            <span />
            <span />
            <span />
          </span>
        ) : (
          renderMessageText(message.text)
        )}
        {message.classification && classificationLabels[message.classification] && (
          <span className="classification-badge">{classificationLabels[message.classification]}</span>
        )}
      </div>
    </div>
  );
}
