// Full chat page: /chat (a new conversation) and /chat/:conversationId.
import { useCallback, useEffect, useRef, useState } from 'react';
import { useNavigate, useParams } from 'react-router-dom';
import { FiMenu, FiX } from 'react-icons/fi';
import ChatSidebar from '../components/chat/ChatSidebar';
import Composer from '../components/chat/Composer';
import MessageItem from '../components/chat/MessageItem';
import { formatTime, fromHistory, fromReply, textDirection } from '../components/chat/messages';
import type { Conversation, Message, Rating } from '../components/chat/types';
import { chatApi, rateAnswer, type ChatError } from '../services/chatApi';

/** What is on screen for one conversation. A conversation not yet saved has a "draft-n" key. */
interface Thread {
  messages: Message[];
  pendingSince: number | null;
  failed?: boolean;
}

const EXAMPLES = [
  'Quelle est la durée maximale du label Startup ?',
  'ما هي شروط الحصول على علامة المؤسسة الناشئة؟',
  'Who must register with the National Business Registry (RNE)?',
];

const isDraft = (key: string) => key.startsWith('draft-');
let drafts = 0;
const newDraft = () => `draft-${++drafts}`;

function Waiting({ since }: { since: number }) {
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    const timer = setInterval(() => setSeconds(Math.round((Date.now() - since) / 1000)), 500);
    return () => clearInterval(timer);
  }, [since]);
  return (
    <div role="status" className="flex items-center gap-2.5 text-sm text-muted">
      <span className="h-4 w-4 animate-spin rounded-full border-2 border-line border-t-navy" />
      Searching the documents and writing the answer… {seconds} s
    </div>
  );
}

export default function Chat() {
  const params = useParams();
  const navigate = useNavigate();
  const routeId = /^\d+$/.test(params.conversationId ?? '') ? Number(params.conversationId) : null;

  const [draft, setDraft] = useState(newDraft);
  const [threads, setThreads] = useState<Record<string, Thread>>({});
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [listLoading, setListLoading] = useState(true);
  const [input, setInput] = useState('');
  const [notice, setNotice] = useState('');
  const [drawer, setDrawer] = useState(false);

  const key = routeId === null ? draft : String(routeId);
  const thread: Thread | undefined = threads[key];

  // Read by callbacks that finish after the user may have moved elsewhere
  const keyRef = useRef(key);
  useEffect(() => { keyRef.current = key; }, [key]);
  const pending = useRef(new Set<string>());
  const bottom = useRef<HTMLDivElement>(null);

  const refreshList = useCallback(() => {
    chatApi.list(100)
      .then(list => { setConversations(list); setListLoading(false); })
      .catch((error: ChatError) => { setNotice(error.message); setListLoading(false); });
  }, []);

  useEffect(() => { refreshList(); }, [refreshList]);

  const load = useCallback((id: number) => {
    const target = String(id);
    return chatApi.get(id)
      .then(conversation => {
        if (pending.current.has(target)) return; // the question being answered is not saved yet
        setThreads(all => ({ ...all, [target]: { messages: conversation.messages.map(fromHistory), pendingSince: null } }));
      })
      .catch((error: ChatError) => {
        if (error.status === 404) {
          setNotice('That conversation does not exist any more.');
          navigate('/chat', { replace: true });
          return;
        }
        setThreads(all => ({ ...all, [target]: { messages: [], pendingSince: null, failed: true } }));
      });
  }, [navigate]);

  useEffect(() => {
    if (routeId !== null && !pending.current.has(String(routeId))) load(routeId);
  }, [routeId, load]);

  useEffect(() => {
    bottom.current?.scrollIntoView({ block: 'end' });
  }, [key, thread?.messages.length, thread?.pendingSince]);

  const send = async (text: string) => {
    const question = text.trim();
    const from = key;
    if (!question || pending.current.has(from)) return;
    pending.current.add(from);
    setInput('');
    setNotice('');
    setThreads(all => ({
      ...all,
      [from]: {
        messages: [...(all[from]?.messages ?? []), { role: 'user', content: question, time: formatTime() }],
        pendingSince: Date.now(),
      },
    }));

    let target = from;
    let message: Message;
    try {
      const reply = await chatApi.ask(question, isDraft(from) ? null : Number(from));
      target = String(reply.conversation_id);
      message = fromReply(reply);
    } catch (error) {
      const failed = error as ChatError;
      // A failed question is saved too: stay in its conversation so that a retry continues it
      if (failed.conversationId) target = String(failed.conversationId);
      message = { role: 'error', content: failed.message, time: formatTime() };
    }

    pending.current.delete(from);
    setThreads(all => {
      const { [from]: current, ...others } = all;
      return { ...others, [target]: { messages: [...(current?.messages ?? []), message], pendingSince: null } };
    });
    refreshList();
    if (target !== from) {
      setDraft(current => (current === from ? newDraft() : current));
      if (keyRef.current === from) navigate(`/chat/${target}`, { replace: true });
    }
  };

  const rate = async (index: number, rating: Rating) => {
    const target = key;
    const messages = thread?.messages ?? [];
    const setFeedback = (value: Rating | undefined) => setThreads(all => ({
      ...all,
      [target]: {
        ...all[target],
        messages: all[target].messages.map((m, i) => (i === index ? { ...m, feedback: value } : m)),
      },
    }));
    setFeedback(rating);
    if (!(await rateAnswer(messages, index, rating, routeId))) {
      setFeedback(undefined); // nothing was saved: give the buttons back
      setNotice('Your rating could not be saved.');
    }
  };

  const startNew = () => {
    setDraft(newDraft());
    setNotice('');
    setInput('');
    setDrawer(false);
    navigate('/chat');
  };

  const open = (id: number) => {
    setNotice('');
    setDrawer(false);
    navigate(`/chat/${id}`);
  };

  const rename = async (id: number, title: string) => {
    try {
      await chatApi.rename(id, title);
    } catch (error) {
      setNotice((error as ChatError).message);
    }
    refreshList();
  };

  const remove = async (id: number) => {
    try {
      await chatApi.remove(id);
      setThreads(all => Object.fromEntries(Object.entries(all).filter(([k]) => k !== String(id))));
      if (keyRef.current === String(id)) startNew();
    } catch (error) {
      setNotice((error as ChatError).message);
    }
    refreshList();
  };

  const busyIds = new Set(
    Object.entries(threads).filter(([k, t]) => !isDraft(k) && t.pendingSince !== null).map(([k]) => Number(k)),
  );
  const title = conversations.find(c => c.id === routeId)?.title ?? 'New conversation';
  const sidebar = (
    <ChatSidebar
      conversations={conversations}
      loading={listLoading}
      activeId={routeId}
      busyIds={busyIds}
      onOpen={open}
      onNew={startNew}
      onRename={rename}
      onDelete={remove}
    />
  );

  return (
    // 64px: the height of the navigation bar above
    <div className="relative flex h-[calc(100dvh-64px)] overflow-hidden bg-cream font-app text-ink">
      <aside className="hidden w-72 shrink-0 border-e border-line md:block">{sidebar}</aside>

      {drawer && (
        <div className="absolute inset-0 z-40 flex md:hidden">
          <aside className="w-72 max-w-[85%] border-e border-line shadow-lg">{sidebar}</aside>
          <button type="button" aria-label="Close conversations" onClick={() => setDrawer(false)} className="flex-1 border-0 bg-black/30" />
        </div>
      )}

      <main className="flex min-w-0 flex-1 flex-col">
        <div className="flex items-center gap-2 border-b border-line px-4 py-2.5">
          <button
            type="button"
            onClick={() => setDrawer(value => !value)}
            aria-label="Show conversations"
            aria-expanded={drawer}
            className="flex h-8 w-8 items-center justify-center rounded-md border border-line bg-white text-muted md:hidden"
          >
            {drawer ? <FiX size={16} /> : <FiMenu size={16} />}
          </button>
          <h1 dir={textDirection(title)} className="m-0 min-w-0 flex-1 truncate text-start text-sm font-semibold text-navy">
            {title}
          </h1>
        </div>

        <div className="flex-1 overflow-y-auto px-4 py-5">
          <div className="mx-auto flex max-w-3xl flex-col gap-5">
            {routeId !== null && !thread && <p className="text-sm text-soft">Loading the conversation…</p>}
            {thread?.failed && (
              <p className="text-sm text-red-700">
                This conversation could not be loaded.{' '}
                <button type="button" className="border-0 bg-transparent p-0 text-navy underline" onClick={() => routeId !== null && load(routeId)}>
                  Try again
                </button>
              </p>
            )}
            {routeId === null && !thread && (
              <div className="py-10 text-center">
                <h2 className="m-0 text-lg font-semibold text-navy">Ask about Tunisian startup procedures</h2>
                <p className="m-0 mt-2 text-sm text-muted">
                  Answers come from the indexed legal documents, with their sources.
                </p>
                <div className="mt-6 flex flex-col items-center gap-2">
                  {EXAMPLES.map(example => (
                    <button
                      key={example}
                      type="button"
                      dir={textDirection(example)}
                      onClick={() => send(example)}
                      className="w-full max-w-md rounded-md border border-line bg-white px-3 py-2 text-sm text-ink hover:border-navy/40"
                    >
                      {example}
                    </button>
                  ))}
                </div>
              </div>
            )}
            {thread?.messages.map((message, index) => (
              <MessageItem key={`${key}-${index}`} message={message} onRate={rating => rate(index, rating)} />
            ))}
            {thread?.pendingSince != null && <Waiting since={thread.pendingSince} />}
            <div ref={bottom} />
          </div>
        </div>

        {notice && (
          <p role="alert" className="m-0 border-t border-line bg-white px-4 py-2 text-center text-xs text-red-700">
            {notice}
          </p>
        )}
        <Composer value={input} onChange={setInput} onSend={() => send(input)} busy={thread?.pendingSince != null} />
      </main>
    </div>
  );
}
