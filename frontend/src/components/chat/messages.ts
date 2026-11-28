// Turning API data into messages on screen.
import type { ChatReply, Message, SavedMessage } from './types';

export function formatTime(date: Date = new Date()): string {
  return date.toLocaleTimeString('en-US', { hour: '2-digit', minute: '2-digit' });
}

export function fromHistory(saved: SavedMessage): Message {
  const time = formatTime(saved.created_at ? new Date(saved.created_at) : new Date());
  if (saved.role === 'user') return { role: 'user', content: saved.content, time };
  if (saved.status === 'error') return { role: 'error', content: saved.content, time, saved: true };
  return {
    role: 'assistant', content: saved.content, time, messageId: saved.id,
    status: saved.status === 'abstained' ? 'abstained' : 'answered',
    confidence: saved.confidence, citations: saved.citations, feedback: saved.feedback ?? undefined,
  };
}

export function fromReply(reply: ChatReply): Message {
  return {
    role: 'assistant', content: reply.answer, time: formatTime(), messageId: reply.message_id,
    status: reply.status, confidence: reply.confidence, citations: reply.citations,
  };
}

const ARABIC_LETTERS = /[؀-ۿݐ-ݿࢠ-ࣿ]/g;
const LATIN_LETTERS = /[A-Za-zÀ-ÿ]/g;

/**
 * Right-to-left when most letters are Arabic. Unlike dir="auto", an Arabic answer that starts with an
 * acronym such as RNE stays right-to-left.
 */
export function textDirection(text: string): 'rtl' | 'ltr' {
  const arabic = text.match(ARABIC_LETTERS)?.length ?? 0;
  const latin = text.match(LATIN_LETTERS)?.length ?? 0;
  return arabic > latin ? 'rtl' : 'ltr';
}
