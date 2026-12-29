import React, { useEffect, useRef, useState } from 'react';
import {
  addDoc,
  collection,
  limit,
  onSnapshot,
  orderBy,
  query,
  serverTimestamp,
} from 'firebase/firestore';
import { db } from './firebase';
import {
  IconArrowUp,
  IconBarChart,
  IconBolt,
  IconFlag,
  IconSparkles,
  IconStar,
  IconTarget,
} from './Icons';
import type { ChatMessageRecord } from './types';

interface CoachChatProps {
  userEmail: string;
  bridgeOnline: boolean;
  refreshEpoch?: number;
}

const QUICK_PROMPTS = [
  { label: 'In or out?', prompt: 'Was that ball in or out?', icon: <IconTarget size={13} /> },
  { label: 'Mark Highlight', prompt: 'Mark highlight', icon: <IconStar size={13} /> },
  { label: 'Mark Lowlight', prompt: 'Mark lowlight', icon: <IconFlag size={13} /> },
  { label: 'Last match', prompt: 'Summarize my last recorded tennis match.', icon: <IconBarChart size={13} /> },
  { label: 'Priority drill', prompt: 'What is the #1 drill I should work on next based on my lowlights?', icon: <IconBolt size={13} /> },
];

export default function CoachChat({
  userEmail,
  bridgeOnline,
  refreshEpoch = 0,
}: CoachChatProps) {
  const [messages, setMessages] = useState<ChatMessageRecord[]>([]);
  const [input, setInput] = useState('');
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const q = query(
      collection(db, 'chat_messages'),
      orderBy('created_at', 'desc'),
      limit(30)
    );
    const unsub = onSnapshot(
      q,
      (snap) => {
        const list = snap.docs
          .map((d) => ({ id: d.id, ...(d.data() as Omit<ChatMessageRecord, 'id'>) }))
          .reverse();
        setMessages(list);
      },
      (err) => setError(err.message)
    );
    return unsub;
  }, [refreshEpoch]);

  useEffect(() => {
    if (messages.length === 0) return;
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages.length, messages[messages.length - 1]?.status]);

  const sendMessage = async (rawText: string) => {
    const text = rawText.trim();
    if (!text || !bridgeOnline || sending) return;
    setError(null);
    setSending(true);
    setInput('');
    try {
      await addDoc(collection(db, 'chat_messages'), {
        text,
        status: 'pending',
        requested_by: userEmail,
        channel: 'web',
        created_at: serverTimestamp(),
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not send message');
      setInput(text);
    } finally {
      setSending(false);
    }
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    void sendMessage(input);
  };

  return (
    <main className="chat-stage">
      <div className="chat-quick-bar" aria-label="Quick tennis coach prompts">
        {QUICK_PROMPTS.map((q) => (
          <button
            key={q.label}
            type="button"
            className="chat-chip"
            disabled={!bridgeOnline || sending}
            onClick={() => void sendMessage(q.prompt)}
          >
            {q.icon}
            <span>{q.label}</span>
          </button>
        ))}
      </div>

      <div className="chat-feed">
        {messages.length === 0 ? (
          <div className="chat-empty">
            <div className="chat-empty-icon">
              <IconSparkles size={20} />
            </div>
            <div className="chat-empty-title">LineJudge Coach</div>
            <p className="muted">
              Ask about close calls, mark highlights, or review your match stats — processed locally on DGX Spark.
            </p>
          </div>
        ) : (
          messages.map((msg) => (
            <div key={msg.id} className="chat-exchange">
              <div className="chat-bubble is-user">
                <div className="chat-bubble-text">{msg.text}</div>
              </div>
              <div
                className={`chat-bubble is-assistant ${msg.status === 'error' ? 'is-error' : ''}`}
              >
                {msg.status === 'pending' || msg.status === 'processing' ? (
                  <div className="chat-thinking">
                    <div className="spinner-sm" />
                    <span>LineJudge Coach is thinking on Spark...</span>
                  </div>
                ) : (
                  <>
                    <div className="chat-bubble-text">{msg.reply || 'Done.'}</div>
                    {msg.actions && msg.actions.length > 0 && (
                      <div className="chat-actions">
                        {msg.actions.map((act, idx) => (
                          <span key={idx} className="chat-action-pill">
                            {act}
                          </span>
                        ))}
                      </div>
                    )}
                    {msg.snapshot_data_url && (
                      <div className="chat-snapshot-wrap">
                        <img
                          src={msg.snapshot_data_url}
                          alt="Bounce call snapshot"
                          className="chat-snapshot-img"
                        />
                      </div>
                    )}
                    <div className="chat-meta">
                      Spark AI
                      {typeof msg.latency_ms === 'number'
                        ? ` • ${(msg.latency_ms / 1000).toFixed(1)}s`
                        : ''}
                      {msg.channel === 'telegram' ? ' • Synced from Watch/Telegram' : ''}
                    </div>
                  </>
                )}
              </div>
            </div>
          ))
        )}
        <div ref={bottomRef} />
      </div>

      {error && <div className="chat-error-bar">{error}</div>}

      <form className="chat-composer" onSubmit={handleSubmit}>
        <input
          type="text"
          className="chat-input"
          placeholder={
            !bridgeOnline
              ? 'Spark bridge offline — check DGX Spark'
              : 'Ask your Tennis Coach or call IN/OUT...'
          }
          value={input}
          onChange={(e) => setInput(e.target.value)}
          disabled={!bridgeOnline || sending}
          maxLength={1000}
        />
        <button
          type="submit"
          className="chat-send-btn"
          aria-label="Send message"
          disabled={!bridgeOnline || sending || !input.trim()}
        >
          <IconArrowUp size={18} />
        </button>
      </form>
    </main>
  );
}
