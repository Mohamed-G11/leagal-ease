// One message of the chat page.
import AnswerActions from './AnswerActions';
import AnswerDetails from './AnswerDetails';
import { cleanMarkers } from './citations';
import { textDirection } from './messages';
import type { Message, Rating } from './types';

export default function MessageItem({ message, onRate }: { message: Message; onRate: (rating: Rating) => void }) {
  const { role, content, time } = message;

  if (role === 'user') {
    return (
      <div className="flex flex-col items-end">
        <div
          dir={textDirection(content)}
          className="max-w-[85%] whitespace-pre-wrap break-words rounded-lg bg-navy px-4 py-2.5 text-start text-sm leading-relaxed text-white"
        >
          {content}
        </div>
        <span className="mt-1 text-[11px] text-soft">{time}</span>
      </div>
    );
  }

  if (role === 'error') {
    return (
      <div role="alert" className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800">
        <p className="m-0 font-semibold">{message.saved ? 'This question was not answered' : 'Something went wrong'}</p>
        <p className="m-0 mt-1">{content}</p>
      </div>
    );
  }

  const text = cleanMarkers(content, message.citations ?? []);
  const abstained = message.status === 'abstained';
  return (
    <div className="flex flex-col">
      <div
        dir={textDirection(text)}
        className={`whitespace-pre-wrap break-words text-start text-sm leading-7 ${
          abstained ? 'rounded-lg border border-dashed border-line bg-white px-4 py-3 text-muted' : 'text-ink'
        }`}
      >
        {text}
      </div>
      <AnswerDetails status={message.status} confidence={message.confidence} citations={message.citations} />
      <div className="flex items-center justify-between">
        {message.messageId !== undefined
          ? <AnswerActions feedback={message.feedback} onRate={onRate} copyText={text} />
          : <span />}
        <span className="text-[11px] text-soft">{time}</span>
      </div>
    </div>
  );
}
