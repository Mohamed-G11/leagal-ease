// The question box: Enter sends, Shift+Enter adds a line.
import { useEffect, useRef } from 'react';
import { FiSend } from 'react-icons/fi';
import { textDirection } from './messages';

interface Props {
  value: string;
  onChange: (value: string) => void;
  onSend: () => void;
  /** An answer is being generated: typing stays possible, sending does not. */
  busy: boolean;
}

export default function Composer({ value, onChange, onSend, busy }: Props) {
  const box = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    const element = box.current;
    if (!element) return;
    element.style.height = 'auto';
    element.style.height = `${Math.min(element.scrollHeight, 160)}px`;
  }, [value]);

  const submit = () => { if (!busy && value.trim()) onSend(); };

  return (
    <div className="border-t border-line bg-cream px-4 py-3">
      <form
        onSubmit={e => { e.preventDefault(); submit(); }}
        className="mx-auto flex max-w-3xl items-end gap-2 rounded-lg border border-line bg-white p-2 focus-within:border-navy/50"
      >
        <textarea
          ref={box}
          rows={1}
          value={value}
          maxLength={4000}
          dir={value ? textDirection(value) : 'ltr'}
          aria-label="Your question"
          placeholder="Ask a question in French, Arabic or English"
          onChange={e => onChange(e.target.value)}
          onKeyDown={e => {
            // isComposing: Enter that only confirms an input method suggestion must not send
            if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault();
              submit();
            }
          }}
          className="max-h-40 min-w-0 flex-1 resize-none border-0 bg-transparent px-2 py-1.5 font-app text-sm leading-6 text-ink outline-none"
        />
        <button
          type="submit"
          disabled={busy || !value.trim()}
          aria-label="Send"
          title="Send"
          className="flex h-9 w-9 shrink-0 items-center justify-center rounded-md border-0 bg-navy text-white hover:bg-navy-light disabled:cursor-not-allowed disabled:bg-line"
        >
          <FiSend size={15} />
        </button>
      </form>
      <p className="m-0 mt-1.5 text-center text-[11px] text-soft">
        Enter to send, Shift+Enter for a new line. Legal information, not legal advice.
      </p>
    </div>
  );
}
