import { useState } from 'react';
import { ChatInput } from './components/ChatInput';
import { ChatWindow } from './components/ChatWindow';
import { Header } from './components/Header';
import { InfoModal } from './components/InfoModal';
import { SafetyAlert } from './components/SafetyAlert';
import { useChat } from './hooks/useChat';

export default function App() {
  const chat = useChat();
  const [showInfo, setShowInfo] = useState(false);

  return (
    <div className="app">
      <Header status={chat.status} onShowInfo={() => setShowInfo(true)} />
      <main className="app__main">
        {chat.safetyAlert && <SafetyAlert alert={chat.safetyAlert} onRestart={chat.restart} />}
        {chat.errorText && (
          <p className="app__error" role="alert">
            {chat.errorText}
          </p>
        )}
        {chat.status === 'closed' && (
          <p className="app__error" role="alert">
            Соединение с сервером потеряно.{' '}
            <button type="button" onClick={chat.reconnect}>
              Подключиться снова
            </button>
          </p>
        )}
        <ChatWindow
          messages={chat.messages}
          isTyping={chat.isTyping}
          classificationLabels={chat.classificationLabels}
          status={chat.status}
        />
        <ChatInput
          onSend={chat.sendMessage}
          disabled={Boolean(chat.safetyAlert) || chat.status !== 'open'}
          isWaiting={chat.isWaiting}
        />
      </main>
      {showInfo && <InfoModal onClose={() => setShowInfo(false)} />}
      <footer className="app-footer">
        <p>
          Информационный помощник: не ставит диагнозы, не назначает лечение и не заменяет
          консультацию врача.
        </p>
        <button type="button" onClick={chat.restart}>
          Начать заново
        </button>
      </footer>
    </div>
  );
}
