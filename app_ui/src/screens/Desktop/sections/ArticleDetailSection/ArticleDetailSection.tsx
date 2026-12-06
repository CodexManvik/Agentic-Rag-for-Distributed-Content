import { useEffect, useRef } from "react";
import type { ChatMessage, StreamTraceEvent } from "../../../../api";
import { hasInlineMarkers } from "../../../../lib/citations";
import { AnswerBody } from "../../../../components/AnswerBody";
import { Details, nodeLabel } from "../../../../components/Details";
import { Icon } from "../../../../components/Icon";
import { Sources } from "../../../../components/Sources";

interface ActiveCitation {
  messageId: string;
  index: number;
}

interface ArticleDetailSectionProps {
  models: string[];
  selectedModel: string;
  onModelChange: (model: string) => void;
  query: string;
  onQueryChange: (value: string) => void;
  onSend: () => void;
  onStop: () => void;
  messages: ChatMessage[];
  streamingAnswer: string;
  liveTrace: StreamTraceEvent[];
  error: string | null;
  connected: boolean;
  onRetry: () => void;
  isStreaming: boolean;
  activeCitation: ActiveCitation | null;
  onOpenCitation: (messageId: string, index: number) => void;
  onOpenMenu: () => void;
  onGoUpload: () => void;
}

function Progress({ trace }: { trace: StreamTraceEvent[] }) {
  const latest = trace[trace.length - 1];
  const label = latest ? nodeLabel(latest.node) : "Starting";
  return (
    <div className="progress" role="status">
      <div className="progress-line">
        <span className="pulse" aria-hidden="true" />
        {label}
      </div>
      {latest?.detail && <div className="progress-detail">{latest.detail}</div>}
    </div>
  );
}

function AbstainCard({ msg }: { msg: ChatMessage }) {
  const rq = msg.retrieval_quality;
  return (
    <div className="abstain" role="note">
      <h3>Not enough evidence to answer</h3>
      <p>
        The retrieved documents do not support a reliable answer, so none is given. A guess here would look like a
        fact.
      </p>
      {msg.abstain_reason && <p className="why"><b>Reason reported:</b> {msg.abstain_reason}</p>}
      {rq && (
        <p className="why">
          Searched {rq.chunk_count} {rq.chunk_count === 1 ? "passage" : "passages"} across {rq.source_diversity}{" "}
          {rq.source_diversity === 1 ? "source" : "sources"}.
        </p>
      )}
      <p className="why">Try rephrasing with terms the documents use, or upload a document that covers this topic.</p>
    </div>
  );
}

export const ArticleDetailSection = ({
  models, selectedModel, onModelChange, query, onQueryChange, onSend, onStop, messages, streamingAnswer,
  liveTrace, error, connected, onRetry, isStreaming, activeCitation, onOpenCitation, onOpenMenu, onGoUpload,
}: ArticleDetailSectionProps): JSX.Element => {
  const scrollRef = useRef<HTMLDivElement>(null);
  const stickRef = useRef(true);
  const taRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    const el = scrollRef.current;
    if (el && stickRef.current) el.scrollTop = el.scrollHeight;
  }, [messages, streamingAnswer, liveTrace]);

  useEffect(() => {
    const ta = taRef.current;
    if (!ta) return;
    ta.style.height = "auto";
    ta.style.height = `${Math.min(ta.scrollHeight, 160)}px`;
  }, [query]);

  const isEmpty = messages.length === 0 && !isStreaming;
  const canSend = connected && !isStreaming && query.trim().length > 0;

  return (
    <main className="main" id="main">
      <div className="topbar">
        <button type="button" className="icon-btn menu-btn" aria-label="Open chats and uploads" onClick={onOpenMenu}>
          <Icon name="menu" />
        </button>
        <div style={{ display: "flex", alignItems: "center", gap: 8, font: "500 13px/1 var(--font-ui)", color: "var(--ink-2)" }}>
          <span className={`status-dot${connected ? "" : " off"}`} aria-hidden="true" />
          {connected ? "Backend connected" : "Backend unreachable"}
        </div>
        <div style={{ flex: 1 }} />
        <label htmlFor="model" style={{ font: "400 12.5px/1 var(--font-ui)", color: "var(--muted)" }}>Model</label>
        <select id="model" value={selectedModel} onChange={(e) => onModelChange(e.target.value)} disabled={models.length === 0 || isStreaming}>
          {models.length === 0 && <option value="">None available</option>}
          {models.map((m) => <option key={m} value={m}>{m}</option>)}
        </select>
      </div>

      <div
        ref={scrollRef}
        className="thread"
        onScroll={(e) => {
          const el = e.currentTarget;
          stickRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
        }}
      >
        {isEmpty ? (
          <div className="empty">
            <h2>Ask your documents. Check the answer against them.</h2>
            <p>
              Every answer comes with the passages it was built from. If the documents do not contain enough to
              answer, Aura says so instead of guessing.
            </p>
            <ol>
              <li><span>1</span><div>Add PDF, text or Markdown files so there is something to search.</div></li>
              <li><span>2</span><div>Ask a question in plain language.</div></li>
              <li><span>3</span><div>Open a source to read the exact passage behind the answer.</div></li>
            </ol>
            <button type="button" className="btn" onClick={onGoUpload}><Icon name="upload" size={16} />Add documents</button>
          </div>
        ) : (
          <div className="thread-inner">
            {messages.map((msg) => {
              if (msg.role === "user") return <div key={msg.id} className="q">{msg.content}</div>;
              if (msg.role !== "assistant") return null;
              const cites = msg.citations ?? [];
              const inline = hasInlineMarkers(msg.content, new Set(cites.map((c) => c.index)));
              const active = activeCitation?.messageId === msg.id ? activeCitation.index : null;
              return (
                <div key={msg.id} className="turn">
                  {msg.abstained ? (
                    <>
                      <AbstainCard msg={msg} />
                      {cites.length > 0 && <Sources citations={cites} inline={false} activeIndex={active} onOpen={(i) => onOpenCitation(msg.id, i)} />}
                    </>
                  ) : (
                    <>
                      <AnswerBody text={msg.content} citations={cites} activeIndex={active} onOpenCitation={(i) => onOpenCitation(msg.id, i)} />
                      {cites.length === 0 && msg.content && (
                        <div className="banner" style={{ background: "var(--surface)", border: "1px solid var(--line)" }}>
                          <span style={{ color: "var(--abstain)" }}><Icon name="alert" size={18} /></span>
                          <div><b>No sources attached.</b> Treat this answer as unverified.</div>
                        </div>
                      )}
                      <Sources citations={cites} inline={inline} activeIndex={active} onOpen={(i) => onOpenCitation(msg.id, i)} />
                    </>
                  )}
                  <Details msg={msg} />
                </div>
              );
            })}

            {isStreaming && (
              <div className="turn" aria-busy="true">
                <Progress trace={liveTrace} />
                {streamingAnswer ? (
                  <AnswerBody text={streamingAnswer} citations={[]} streaming />
                ) : (
                  <div style={{ display: "flex", flexDirection: "column", gap: 10, maxWidth: "66ch" }} aria-hidden="true">
                    <div className="skeleton" style={{ width: "92%" }} />
                    <div className="skeleton" style={{ width: "78%" }} />
                    <div className="skeleton" style={{ width: "55%" }} />
                  </div>
                )}
              </div>
            )}

            {error && (
              <div className="banner error" role="alert">
                <Icon name="alert" size={18} />
                <div style={{ flex: 1 }}>
                  <b>{connected ? "That request failed." : "Could not reach the backend."}</b> {error}
                </div>
                <button type="button" className="btn" onClick={onRetry}>Try again</button>
              </div>
            )}
          </div>
        )}
        {isEmpty && error && (
          <div className="thread-inner" style={{ paddingTop: 0 }}>
            <div className="banner error" role="alert">
              <Icon name="alert" size={18} />
              <div style={{ flex: 1 }}><b>{connected ? "That request failed." : "Could not reach the backend."}</b> {error}</div>
              <button type="button" className="btn" onClick={onRetry}>Try again</button>
            </div>
          </div>
        )}
      </div>

      <div className="composer-wrap">
        <form
          className="composer"
          onSubmit={(e) => {
            e.preventDefault();
            if (canSend) onSend();
          }}
        >
          <label htmlFor="q" className="sr-only-live">Your question</label>
          <textarea
            id="q"
            ref={taRef}
            rows={1}
            placeholder={isStreaming ? "Working on your last question…" : "Ask a question about your documents"}
            value={query}
            disabled={!connected || isStreaming}
            onChange={(e) => onQueryChange(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                e.preventDefault();
                if (canSend) onSend();
              }
            }}
          />
          {isStreaming ? (
            <button type="button" className="btn" onClick={onStop} aria-label="Stop generating"><Icon name="stop" size={14} />Stop</button>
          ) : (
            <button type="submit" className="btn btn-primary" disabled={!canSend}>Ask<Icon name="send" size={16} /></button>
          )}
        </form>
        <div className="hint">Enter to send, Shift+Enter for a new line.</div>
      </div>
    </main>
  );
};
