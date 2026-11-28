// Shapes shared by the chat page and the floating widget.
import type { Citation } from './citations';

export type Rating = 'up' | 'down';

export interface Conversation {
  id: number;
  title: string;
  lang: string;
  created_at: string;
  message_count: number;
}

/** A message as GET /ai/conversations/{id} returns it. */
export interface SavedMessage {
  id: number;
  role: 'user' | 'assistant';
  content: string;
  status: 'ok' | 'abstained' | 'error';
  error_code: string | null;
  citations: Citation[];
  confidence: number | null;
  feedback: Rating | null;
  created_at: string;
}

/** The reply of POST /chat. */
export interface ChatReply {
  answer: string;
  citations: Citation[];
  status: 'answered' | 'abstained';
  confidence: number | null;
  conversation_id: number;
  message_id: number;
}

/** A message on screen. */
export interface Message {
  role: 'user' | 'assistant' | 'error';
  content: string;
  time: string;
  messageId?: number;
  status?: 'answered' | 'abstained';
  confidence?: number | null;
  citations?: Citation[];
  feedback?: Rating;
  saved?: boolean; // an error read back from the history
}
