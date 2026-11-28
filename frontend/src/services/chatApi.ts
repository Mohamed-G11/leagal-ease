// Every call the chat page and the widget make.
import axios from 'axios';
import api from './api';
import type { ChatReply, Conversation, Message, Rating, SavedMessage } from '../components/chat/types';

/** A failed call, with a message fit to show. */
export class ChatError extends Error {
  status?: number;
  /** A failed question is still saved: the conversation it belongs to. */
  conversationId?: number;
}

interface ErrorBody {
  error?: { message?: string; details?: { conversation_id?: number } };
  detail?: unknown;
}

function toChatError(error: unknown): ChatError {
  if (!axios.isAxiosError<ErrorBody>(error)) return new ChatError('Something went wrong.');
  const body = error.response?.data;
  const detail = typeof body?.detail === 'string' ? body.detail : undefined;
  const failed = new ChatError(
    body?.error?.message ?? detail ?? (error.response ? `Error ${error.response.status}` : 'Cannot reach the server.'),
  );
  failed.status = error.response?.status;
  failed.conversationId = body?.error?.details?.conversation_id;
  return failed;
}

async function call<T>(request: Promise<{ data: T }>): Promise<T> {
  try {
    return (await request).data;
  } catch (error) {
    const failed = toChatError(error);
    if (failed.status === 401) {
      // The login lasts 30 minutes: back to the sign-in page rather than an error on every action
      localStorage.removeItem('access_token');
      window.location.assign('/login?expired=1');
    }
    throw failed;
  }
}

export const chatApi = {
  list: (limit = 20) => call(api.get<Conversation[]>('/ai/conversations', { params: { limit } })),
  get: (id: number) => call(api.get<{ id: number; title: string; messages: SavedMessage[] }>(`/ai/conversations/${id}`)),
  ask: (message: string, conversationId: number | null) =>
    call(api.post<ChatReply>('/chat', { message, conversation_id: conversationId })),
  rename: (id: number, title: string) => call(api.patch<{ title: string }>(`/ai/conversations/${id}`, { title })),
  remove: (id: number) => call(api.delete(`/ai/conversations/${id}`)),
};

/** Save a rating of the answer at `index`. False when nothing was saved. */
export async function rateAnswer(
  messages: Message[], index: number, rating: Rating, conversationId: number | null,
): Promise<boolean> {
  const answer = messages[index];
  const question = messages.slice(0, index).reverse().find(m => m.role === 'user');
  try {
    await call(api.post('/ai/feedback', {
      rating,
      message_id: answer.messageId,
      question: question?.content ?? '',
      answer: answer.content,
      message_index: index,
      conversation_id: conversationId,
    }));
    return true;
  } catch {
    return false;
  }
}
