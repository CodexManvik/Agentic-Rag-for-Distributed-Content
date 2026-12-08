import { useState, useRef, useCallback, useEffect } from "react";
import type { ChatSession } from "../../../../api";
import { Icon } from "../../../../components/Icon";

interface NavigationSidebarSectionProps {
  sessions: ChatSession[];
  activeSessionId: string;
  sidebarTab: "history" | "upload";
  onTabChange: (tab: "history" | "upload") => void;
  onNewChat: () => void;
  onSelectSession: (session: ChatSession) => void;
  onDeleteSession: (id: string) => void;
  onUpload: (file: File) => Promise<{ chunks_added: number }>;
  onOpenSettings: () => void;
  onClose: () => void;
}

export const NavigationSidebarSection = ({
  sessions,
  activeSessionId,
  sidebarTab,
  onTabChange,
  onNewChat,
  onSelectSession,
  onDeleteSession,
  onUpload,
  onOpenSettings,
  onClose,
}: NavigationSidebarSectionProps): JSX.Element => {
  const [uploadState, setUploadState] = useState<"idle" | "uploading" | "done" | "error">("idle");
  const [uploadMessage, setUploadMessage] = useState("");
  const [isDragging, setIsDragging] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const uploadResetTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (uploadResetTimerRef.current !== null) {
        window.clearTimeout(uploadResetTimerRef.current);
      }
    };
  }, []);

  const handleFile = useCallback(
    async (file: File) => {
      const ext = file.name.split(".").pop()?.toLowerCase();
      if (!["pdf", "txt", "md"].includes(ext || "")) {
        setUploadState("error");
        setUploadMessage("Only PDF, TXT and MD files can be added.");
        return;
      }
      setUploadState("uploading");
      setUploadMessage(`Indexing ${file.name}…`);
      try {
        const result = await onUpload(file);
        setUploadState("done");
        setUploadMessage(`Added ${file.name}: ${result.chunks_added} passages indexed.`);
        if (uploadResetTimerRef.current !== null) {
          window.clearTimeout(uploadResetTimerRef.current);
        }
        uploadResetTimerRef.current = window.setTimeout(() => setUploadState("idle"), 4000);
      } catch (err) {
        setUploadState("error");
        setUploadMessage(err instanceof Error ? err.message : "Upload failed");
      }
    },
    [onUpload],
  );

  const onDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      setIsDragging(false);
      const file = e.dataTransfer.files[0];
      if (file) handleFile(file);
    },
    [handleFile],
  );

  const formatRelativeTime = (ts: number) => {
    const diff = Date.now() - ts;
    if (diff < 60000) return "just now";
    if (diff < 3600000) return `${Math.floor(diff / 60000)} min ago`;
    if (diff < 86400000) return `${Math.floor(diff / 3600000)} h ago`;
    return new Date(ts).toLocaleDateString();
  };

  return (
    <>
      <div className="p-4 flex items-start justify-between gap-2" style={{ borderBottom: "1px solid var(--line)" }}>
        <div className="brand">Aura<small>Answers you can check</small></div>
        <button type="button" className="icon-btn md-close" aria-label="Close menu" onClick={onClose}><Icon name="close" /></button>
      </div>
      <div className="p-3 flex flex-col gap-3">
        <button type="button" className="btn btn-primary" style={{ justifyContent: "center" }} onClick={onNewChat}>
          <Icon name="plus" size={16} />New chat
        </button>
        <div role="tablist" aria-label="Sidebar" className="flex gap-1 p-1" style={{ background: "var(--bg)", borderRadius: 10 }}>
          {(["history", "upload"] as const).map((tab) => (
            <button
              key={tab}
              role="tab"
              id={`tab-${tab}`}
              aria-selected={sidebarTab === tab}
              aria-controls={`panel-${tab}`}
              onClick={() => onTabChange(tab)}
              className="flex-1"
              style={{
                padding: "7px 0", borderRadius: 7, font: "600 13px/1 var(--font-ui)", cursor: "pointer",
                background: sidebarTab === tab ? "var(--surface)" : "transparent",
                color: sidebarTab === tab ? "var(--ink)" : "var(--muted)",
                boxShadow: sidebarTab === tab ? "0 0 0 1px var(--line)" : "none",
              }}
            >
              {tab === "history" ? "Chats" : "Documents"}
            </button>
          ))}
        </div>
      </div>

      {sidebarTab === "history" ? (
        <div id="panel-history" role="tabpanel" aria-labelledby="tab-history" className="flex-1 overflow-y-auto">
          {sessions.length === 0 ? (
            <p className="px-5 py-6" style={{ font: "400 13.5px/1.5 var(--font-ui)", color: "var(--muted)" }}>
              No chats yet. Your questions will be listed here.
            </p>
          ) : (
            <ul style={{ margin: 0, padding: 0, listStyle: "none" }}>
              {sessions.map((session) => (
                <li key={session.id} className="hist-item" aria-current={session.id === activeSessionId ? "true" : undefined}>
                  <button type="button" className="hist-btn" onClick={() => onSelectSession(session)}>
                    <div className="hist-title">{session.title || "Untitled"}</div>
                    <div className="hist-meta tnum">{session.messages.length} {session.messages.length === 1 ? "message" : "messages"}, {formatRelativeTime(session.updatedAt)}</div>
                  </button>
                  <button type="button" className="icon-btn" style={{ width: 32, height: 32 }} onClick={() => onDeleteSession(session.id)} aria-label={`Delete chat ${session.title || "Untitled"}`}>
                    <Icon name="trash" size={16} />
                  </button>
                </li>
              ))}
            </ul>
          )}
        </div>
      ) : (
        <div id="panel-upload" role="tabpanel" aria-labelledby="tab-upload" className="flex-1 overflow-y-auto p-4 flex flex-col gap-4">
          <button
            type="button"
            onDragOver={(e) => { e.preventDefault(); setIsDragging(true); }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={onDrop}
            onClick={() => fileInputRef.current?.click()}
            className="flex flex-col items-center gap-2 text-center"
            style={{
              padding: "24px 16px", borderRadius: 12, cursor: "pointer",
              border: `2px dashed ${isDragging ? "var(--accent)" : "var(--line-strong)"}`,
              background: isDragging ? "var(--accent-soft)" : "var(--surface-2)",
              color: "var(--ink)",
            }}
          >
            <span style={{ color: "var(--accent)" }}><Icon name="upload" size={24} /></span>
            <span style={{ font: "600 14px/1.3 var(--font-ui)" }}>Drop a file or click to choose</span>
            <span style={{ font: "400 12.5px/1.4 var(--font-ui)", color: "var(--muted)" }}>PDF, TXT or MD</span>
          </button>
          <input
            ref={fileInputRef}
            type="file"
            className="hidden"
            accept=".pdf,.txt,.md"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) handleFile(file);
              e.target.value = "";
            }}
          />
          <div role="status" aria-live="polite">
            {uploadState !== "idle" && (
              <div className={`banner ${uploadState === "error" ? "error" : ""}`} style={uploadState === "error" ? undefined : { background: uploadState === "done" ? "#e6f4ec" : "var(--accent-soft)", color: "var(--ink)" }}>
                {uploadState === "uploading" && <span className="pulse" style={{ marginTop: 6 }} aria-hidden="true" />}
                <div>{uploadMessage}</div>
              </div>
            )}
          </div>
          <p style={{ font: "400 12.5px/1.5 var(--font-ui)", color: "var(--muted)", margin: 0 }}>
            Files are split into passages and indexed. Answers can only draw on what has been added here.
          </p>
        </div>
      )}

      <div className="p-3" style={{ borderTop: "1px solid var(--line)" }}>
        <button type="button" className="btn" style={{ width: "100%", justifyContent: "center" }} onClick={onOpenSettings}>
          <Icon name="settings" size={16} />Retrieval settings
        </button>
      </div>
    </>
  );
};
