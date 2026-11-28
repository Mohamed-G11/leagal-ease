// The user's conversations: search, new, rename, delete.
import { useState } from 'react';
import { FiCheck, FiEdit2, FiPlus, FiSearch, FiTrash2, FiX } from 'react-icons/fi';
import type { Conversation } from './types';

interface Props {
  conversations: Conversation[];
  loading: boolean;
  activeId: number | null;
  /** Conversations waiting for an answer: they cannot be deleted. */
  busyIds: Set<number>;
  onOpen: (id: number) => void;
  onNew: () => void;
  onRename: (id: number, title: string) => void;
  onDelete: (id: number) => void;
}

const ICON_BUTTON = 'flex h-7 w-7 shrink-0 items-center justify-center rounded-md border-0 bg-transparent '
  + 'text-soft hover:bg-white hover:text-ink disabled:cursor-not-allowed disabled:opacity-40';

/** Case and accent insensitive, so "duree" finds "Durée". */
const plain = (text: string) => text.normalize('NFD').replace(/\p{Diacritic}/gu, '').toLowerCase();

export default function ChatSidebar({
  conversations, loading, activeId, busyIds, onOpen, onNew, onRename, onDelete,
}: Props) {
  const [search, setSearch] = useState('');
  const [renaming, setRenaming] = useState<{ id: number; title: string } | null>(null);
  const [confirming, setConfirming] = useState<number | null>(null);

  const shown = conversations.filter(c => plain(c.title).includes(plain(search.trim())));

  const saveName = (event: React.FormEvent) => {
    event.preventDefault();
    if (renaming?.title.trim()) onRename(renaming.id, renaming.title.trim());
    setRenaming(null);
  };

  return (
    <div className="flex h-full w-full flex-col bg-surface">
      <div className="flex flex-col gap-2 p-3">
        <button
          type="button"
          onClick={onNew}
          className="flex items-center justify-center gap-2 rounded-md border-0 bg-navy px-3 py-2 text-sm font-medium text-white hover:bg-navy-light"
        >
          <FiPlus size={15} /> New conversation
        </button>
        <label className="flex items-center gap-2 rounded-md border border-line bg-white px-2.5 py-1.5">
          <FiSearch size={14} className="shrink-0 text-soft" />
          <input
            value={search}
            onChange={e => setSearch(e.target.value)}
            placeholder="Search titles"
            aria-label="Search conversation titles"
            dir="auto"
            className="w-full min-w-0 border-0 bg-transparent text-sm text-ink outline-none"
          />
        </label>
      </div>

      <nav aria-label="Conversations" className="flex-1 overflow-y-auto px-2 pb-3">
        {loading && <p className="px-2 text-xs text-soft">Loading conversations…</p>}
        {!loading && shown.length === 0 && (
          <p className="px-2 text-xs text-soft">{search ? 'No title matches.' : 'No conversation yet.'}</p>
        )}
        <ul className="m-0 flex list-none flex-col gap-0.5 p-0">
          {shown.map(c => {
            const active = c.id === activeId;
            if (renaming?.id === c.id) {
              return (
                <li key={c.id}>
                  <form onSubmit={saveName} className="flex items-center gap-1 rounded-md bg-white p-1">
                    <input
                      autoFocus
                      value={renaming.title}
                      maxLength={200}
                      dir="auto"
                      aria-label="Conversation title"
                      onChange={e => setRenaming({ id: c.id, title: e.target.value })}
                      onKeyDown={e => { if (e.key === 'Escape') setRenaming(null); }}
                      className="min-w-0 flex-1 rounded border border-line px-2 py-1 text-sm text-ink outline-none"
                    />
                    <button type="submit" className={ICON_BUTTON} aria-label="Save title"><FiCheck size={14} /></button>
                    <button type="button" className={ICON_BUTTON} aria-label="Cancel" onClick={() => setRenaming(null)}>
                      <FiX size={14} />
                    </button>
                  </form>
                </li>
              );
            }
            if (confirming === c.id) {
              return (
                <li key={c.id} className="rounded-md border border-red-200 bg-white p-2">
                  <p className="m-0 mb-2 text-xs text-ink">Delete this conversation? This cannot be undone.</p>
                  <div className="flex justify-end gap-2">
                    <button
                      type="button"
                      onClick={() => setConfirming(null)}
                      className="rounded border border-line bg-white px-2.5 py-1 text-xs text-muted hover:bg-surface"
                    >
                      Cancel
                    </button>
                    <button
                      type="button"
                      onClick={() => { setConfirming(null); onDelete(c.id); }}
                      className="rounded border-0 bg-brand px-2.5 py-1 text-xs font-medium text-white hover:opacity-90"
                    >
                      Delete
                    </button>
                  </div>
                </li>
              );
            }
            return (
              <li key={c.id} className={`group flex items-center rounded-md ${active ? 'bg-white shadow-sm' : 'hover:bg-white/70'}`}>
                <button
                  type="button"
                  onClick={() => onOpen(c.id)}
                  aria-current={active ? 'page' : undefined}
                  title={c.title}
                  dir="auto"
                  className={`min-w-0 flex-1 truncate border-0 bg-transparent px-2.5 py-2 text-start text-sm ${
                    active ? 'font-medium text-navy' : 'text-muted'
                  }`}
                >
                  {c.title}
                </button>
                {/* Always visible on touch screens, on hover or focus with a mouse */}
                <span className={`flex pe-1 md:opacity-0 md:group-focus-within:opacity-100 md:group-hover:opacity-100 ${active ? 'md:!opacity-100' : ''}`}>
                  <button
                    type="button"
                    className={ICON_BUTTON}
                    aria-label={`Rename ${c.title}`}
                    title="Rename"
                    onClick={() => { setConfirming(null); setRenaming({ id: c.id, title: c.title }); }}
                  >
                    <FiEdit2 size={13} />
                  </button>
                  <button
                    type="button"
                    className={ICON_BUTTON}
                    aria-label={`Delete ${c.title}`}
                    title="Delete"
                    disabled={busyIds.has(c.id)}
                    onClick={() => { setRenaming(null); setConfirming(c.id); }}
                  >
                    <FiTrash2 size={13} />
                  </button>
                </span>
              </li>
            );
          })}
        </ul>
      </nav>
    </div>
  );
}
