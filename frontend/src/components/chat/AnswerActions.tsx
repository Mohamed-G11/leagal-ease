// Thumbs up / down and copy, under an answer.
import { useState } from 'react';
import { FiCheck, FiCopy, FiThumbsDown, FiThumbsUp } from 'react-icons/fi';
import type { Rating } from './types';

interface Props {
  feedback?: Rating;
  onRate: (rating: Rating) => void;
  /** Text placed on the clipboard. */
  copyText: string;
}

const BUTTON = 'flex h-7 w-7 items-center justify-center rounded-md border border-transparent bg-transparent '
  + 'text-soft transition-colors hover:bg-surface hover:text-ink disabled:cursor-default';
const SELECTED = ' !border-line !bg-surface !text-navy';

export default function AnswerActions({ feedback, onRate, copyText }: Props) {
  const [copied, setCopied] = useState(false);

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(copyText);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch { /* the clipboard is not available on insecure origins */ }
  };

  return (
    <div className="mt-1 flex items-center gap-1">
      <button type="button" className={BUTTON} onClick={copy} title="Copy answer" aria-label="Copy answer">
        {copied ? <FiCheck size={14} /> : <FiCopy size={14} />}
      </button>
      {(['up', 'down'] as const).map(rating => {
        const Icon = rating === 'up' ? FiThumbsUp : FiThumbsDown;
        const label = rating === 'up' ? 'Helpful' : 'Not helpful';
        return (
          <button
            key={rating}
            type="button"
            className={BUTTON + (feedback === rating ? SELECTED : '')}
            onClick={() => onRate(rating)}
            disabled={!!feedback}
            title={label}
            aria-label={label}
            aria-pressed={feedback === rating}
          >
            <Icon size={14} />
          </button>
        );
      })}
    </div>
  );
}
