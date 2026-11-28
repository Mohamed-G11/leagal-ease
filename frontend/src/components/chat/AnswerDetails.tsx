// Under an answer: how well it is supported, and where it comes from.
import { sortCitations, type Citation } from './citations';
import { textDirection } from './messages';

interface Props {
  status?: 'answered' | 'abstained';
  /** 0 to 1: whether the quotes are found in the cited passages. */
  confidence?: number | null;
  citations?: Citation[];
}

function Confidence({ status, confidence }: Pick<Props, 'status' | 'confidence'>) {
  if (status === 'abstained') {
    return (
      <span className="inline-block rounded border border-line bg-surface px-2 py-0.5 text-xs font-medium text-muted">
        Not found in the documents
      </span>
    );
  }
  if (typeof confidence !== 'number') {
    return <span className="text-xs text-soft">Confidence: not provided</span>;
  }
  const percent = Math.round(Math.min(Math.max(confidence, 0), 1) * 100);
  const [level, colour] = percent >= 70 ? ['high', 'text-green-700'] : percent >= 40
    ? ['medium', 'text-amber-700'] : ['low', 'text-red-700'];
  return (
    <span className={`inline-flex items-center gap-2 text-xs ${colour}`}>
      <span className="h-1 w-12 overflow-hidden rounded bg-line">
        <span className="block h-full bg-current" style={{ width: `${percent}%` }} />
      </span>
      Confidence: {level} ({percent}%)
    </span>
  );
}

export default function AnswerDetails({ status, confidence, citations = [] }: Props) {
  return (
    <div className="mt-2 flex flex-col gap-2">
      <div><Confidence status={status} confidence={confidence} /></div>
      {citations.length > 0 && (
        <div className="flex flex-col gap-1">
          {sortCitations(citations).map(c => (
            <details key={c.chunk_id} className="rounded-md border border-line bg-white text-xs text-muted">
              <summary className="flex cursor-pointer list-none items-center gap-2 px-2.5 py-1.5" title={c.quote}>
                {c.number ? <span className="shrink-0 font-semibold text-navy">[{c.number}]</span> : null}
                <span className="min-w-0 flex-1 truncate" dir="auto">{c.doc_title}</span>
                <span className="shrink-0">p. {c.page}</span>
              </summary>
              <blockquote
                dir={textDirection(c.quote)}
                className="mx-2.5 mb-2 whitespace-pre-wrap border-s-2 border-navy/40 ps-2.5 text-start leading-relaxed text-ink"
              >
                {c.quote}
              </blockquote>
            </details>
          ))}
        </div>
      )}
    </div>
  );
}
