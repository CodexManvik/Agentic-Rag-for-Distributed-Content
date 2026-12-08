import { useEffect, useRef, useState, useCallback } from "react";
import {
  fetchModels,
  streamChat,
  fetchSettings,
  updateSettings,
  ingestFile,
  listSessions,
  getSession,
  createSession,
  deleteSession,
  type StreamCompletePayload,
  type StreamTraceEvent,
  type AppSettings,
  type ChatMessage,
  type ChatSession,
} from "../../api";
import { ArticleDetailSection } from "./sections/ArticleDetailSection";
import { NavigationSidebarSection } from "./sections/NavigationSidebarSection";
import { SettingsPanel } from "./sections/SettingsPanel";
import { EvidencePanel } from "../../components/EvidencePanel";

export const Desktop = (): JSX.Element => {
  const [models, setModels] = useState<string[]>([]);
  const [selectedModel, setSelectedModel] = useState("");
  const [query, setQuery] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showSettings, setShowSettings] = useState(false);
  const [appSettings, setAppSettings] = useState<AppSettings | null>(null);
  const [sidebarTab, setSidebarTab] = useState<"history" | "upload">("history");

  // Session management
  const [sessions, setSessions] = useState<ChatSession[]>([]);
  const [activeSession, setActiveSession] = useState<ChatSession | null>(null);

  // Live streaming state (pre-commit)
  const [streamingAnswer, setStreamingAnswer] = useState("");
  const [liveTrace, setLiveTrace] = useState<StreamTraceEvent[]>([]);

  const [connected, setConnected] = useState(true);
  const [navOpen, setNavOpen] = useState(false);
  const [activeCitation, setActiveCitation] = useState<{ messageId: string; index: number } | null>(null);
  const lastQueryRef = useRef<string>("");

  const streamRef = useRef<EventSource | null>(null);

  const messageKey = useCallback((message: ChatMessage): string => {
    if (message.id) return `id:${message.id}`;
    return `fallback:${message.role}:${message.ts}:${message.content}`;
  }, []);

  const mountedRef = useRef(true);
  const connect = useCallback(async () => {
    try {
      const [modelList, settingsData, sessionList] = await Promise.all([
        fetchModels(),
        fetchSettings(),
        listSessions(),
      ]);
      if (!mountedRef.current) return;
      setModels(modelList);
      setSelectedModel((prev) => prev || modelList[0]);
      setAppSettings(settingsData);
      setSessions(sessionList);
      if (sessionList.length > 0) {
        setActiveSession((prev) => prev ?? sessionList[0]);
      } else {
        const created = await createSession();
        if (!mountedRef.current) return;
        setSessions([created]);
        setActiveSession(created);
      }
      setConnected(true);
      setError(null);
    } catch (err) {
      if (!mountedRef.current) return;
      setConnected(false);
      setError(err instanceof TypeError ? "Check that it is running and that VITE_BACKEND_BASE_URL points to it." : err instanceof Error ? err.message : "Failed to connect to backend");
    }
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    void connect();
    return () => {
      mountedRef.current = false;
      streamRef.current?.close();
    };
  }, [connect]);

  const handleStreamComplete = useCallback(
    async (payload: StreamCompletePayload) => {
      if (!activeSession) return;
      const assistantMsg: ChatMessage = {
        id: `msg-${Date.now()}`,
        role: "assistant",
        content: payload.answer || "",
        citations: Array.isArray(payload.citations) ? payload.citations : [],
        trace: Array.isArray(payload.trace) ? payload.trace : [],
        stage_timings: payload.stage_timings || {},
        confidence: payload.confidence,
        abstained: payload.abstained,
        abstain_reason: payload.abstain_reason,
        retrieval_quality: payload.retrieval_quality ?? undefined,
        sub_queries: payload.sub_queries || [],
        short_circuited: payload.short_circuited,
        ts: Date.now(),
      };

      const current = await getSession(activeSession.id);
      const mergedMessages: ChatMessage[] = [];
      const seen = new Set<string>();
      const appendUnique = (messages: ChatMessage[]) => {
        for (const msg of messages) {
          const key = messageKey(msg);
          if (seen.has(key)) continue;
          seen.add(key);
          mergedMessages.push(msg);
        }
      };

      appendUnique(current.messages || []);
      appendUnique(activeSession.messages || []);
      appendUnique([assistantMsg]);

      const merged: ChatSession = {
        ...current,
        messages: mergedMessages,
      };

      setActiveSession(merged);
      setSessions((prev) => {
        const next = prev.filter((s) => s.id !== merged.id);
        return [merged, ...next];
      });

      setStreamingAnswer("");
      setLiveTrace([]);
      setIsStreaming(false);
      streamRef.current = null;
    },
    [activeSession, messageKey],
  );

  const handleSendQuery = useCallback((override?: string, isRetry = false) => {
    const text = (override ?? query).trim();
    if (!text) {
      setError("Enter a question before sending.");
      return;
    }
    if (!selectedModel) {
      setError("No model selected.");
      return;
    }

    streamRef.current?.close();
    streamRef.current = null;

    const userMsg: ChatMessage = {
      id: `msg-${Date.now()}`,
      role: "user",
      content: text,
      ts: Date.now(),
    };
    lastQueryRef.current = text;

    if (!activeSession) {
      setError("No active session. Create a new chat first.");
      return;
    }
    if (!isRetry) {
      setActiveSession((prev) =>
        prev
          ? {
              ...prev,
              updatedAt: Date.now(),
              messages: [...prev.messages, userMsg],
            }
          : prev,
      );
    }

    setError(null);
    setStreamingAnswer("");
    setLiveTrace([]);
    setIsStreaming(true);
    setQuery("");

    try {
      streamRef.current = streamChat(
        userMsg.content,
        {
          onChunk: (text) => setStreamingAnswer((prev) => prev + text),
          onTrace: (event) => setLiveTrace((prev) => [...prev, event]),
          onComplete: handleStreamComplete,
          onError: (err) => {
            setError(err.message);
            setIsStreaming(false);
            setStreamingAnswer("");
            setLiveTrace([]);
            streamRef.current?.close();
            streamRef.current = null;
          },
        },
        selectedModel,
        activeSession.id,
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start stream");
      setIsStreaming(false);
    }
  }, [query, selectedModel, handleStreamComplete, activeSession]);

  const handleStop = useCallback(() => {
    streamRef.current?.close();
    streamRef.current = null;
    setIsStreaming(false);
    setStreamingAnswer("");
    setLiveTrace([]);
  }, []);

  const handleRetry = useCallback(() => {
    if (!connected || !activeSession) {
      setError(null);
      void connect();
      return;
    }
    const last = lastQueryRef.current;
    if (last) handleSendQuery(last, true);
    else setError(null);
  }, [connected, activeSession, connect, handleSendQuery]);

  const handleNewChat = useCallback(async () => {
    streamRef.current?.close();
    streamRef.current = null;
    try {
      const session = await createSession();
      setStreamingAnswer("");
      setLiveTrace([]);
      setIsStreaming(false);
      setQuery("");
      setError(null);
      setActiveSession(session);
      setActiveCitation(null);
      setNavOpen(false);
      setSessions((prev) => [session, ...prev]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create a new chat session");
    }
  }, []);

  const handleSelectSession = useCallback(async (session: ChatSession) => {
    const prevActive = activeSession;
    streamRef.current?.close();
    streamRef.current = null;
    try {
      const full = await getSession(session.id);
      setStreamingAnswer("");
      setLiveTrace([]);
      setIsStreaming(false);
      setQuery("");
      setError(null);
      setActiveSession(full);
      setActiveCitation(null);
      setNavOpen(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load session");
      setActiveSession(prevActive);
    }
  }, [activeSession]);

  const handleDeleteSession = useCallback(
    async (id: string) => {
      try {
        await deleteSession(id);
        const refreshed = await listSessions();
        setSessions(refreshed);
        if (activeSession?.id === id) {
          if (refreshed.length > 0) setActiveSession(refreshed[0]);
          else {
            const created = await createSession();
            setActiveSession(created);
            setSessions([created]);
          }
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to delete session");
      }
    },
    [activeSession],
  );

  const handleSettingsSave = useCallback(async (patch: Partial<AppSettings>) => {
    try {
      await updateSettings(patch);
      const fresh = await fetchSettings();
      setAppSettings(fresh);
    } catch (err) {
      const message = err instanceof Error ? err.message : "Failed to save settings";
      setError(message);
      throw err;
    }
  }, []);

  const handleUpload = useCallback(async (file: File): Promise<{ chunks_added: number }> => {
    return ingestFile(file);
  }, []);

  const evidenceMessage = activeCitation
    ? activeSession?.messages.find((m) => m.id === activeCitation.messageId)
    : undefined;
  const evidenceCitations = evidenceMessage?.citations ?? [];
  const evidence = evidenceCitations.find((c) => c.index === activeCitation?.index);

  const stepEvidence = (delta: number) => {
    if (!activeCitation || evidenceCitations.length === 0) return;
    const pos = evidenceCitations.findIndex((c) => c.index === activeCitation.index);
    const next = evidenceCitations[(pos + delta + evidenceCitations.length) % evidenceCitations.length];
    setActiveCitation({ messageId: activeCitation.messageId, index: next.index });
  };

  return (
    <div className={`shell${evidence ? " has-evidence" : ""}`}>
      <a href="#main" className="skip-link">Skip to conversation</a>
      <div className={`scrim${navOpen ? " is-open" : ""}`} onClick={() => setNavOpen(false)} aria-hidden="true" />
      <nav className={`sidebar${navOpen ? " is-open" : ""}`} aria-label="Chats and documents">
        <NavigationSidebarSection
          sessions={sessions}
          activeSessionId={activeSession?.id || ""}
          sidebarTab={sidebarTab}
          onTabChange={setSidebarTab}
          onNewChat={handleNewChat}
          onSelectSession={handleSelectSession}
          onDeleteSession={handleDeleteSession}
          onUpload={handleUpload}
          onOpenSettings={() => { setShowSettings(true); setNavOpen(false); }}
          onClose={() => setNavOpen(false)}
        />
      </nav>

      <ArticleDetailSection
        models={models}
        selectedModel={selectedModel}
        onModelChange={setSelectedModel}
        query={query}
        onQueryChange={setQuery}
        onSend={() => handleSendQuery()}
        onStop={handleStop}
        messages={activeSession?.messages || []}
        streamingAnswer={streamingAnswer}
        liveTrace={liveTrace}
        error={error}
        connected={connected}
        onRetry={handleRetry}
        isStreaming={isStreaming}
        activeCitation={activeCitation}
        onOpenCitation={(messageId, index) => setActiveCitation({ messageId, index })}
        onOpenMenu={() => setNavOpen(true)}
        onGoUpload={() => { setSidebarTab("upload"); setNavOpen(true); }}
      />

      {evidence && (
        <EvidencePanel
          citation={evidence}
          total={evidenceCitations.length}
          onClose={() => setActiveCitation(null)}
          onStep={stepEvidence}
        />
      )}

      {showSettings && appSettings && (
        <SettingsPanel
          settings={appSettings}
          models={models}
          onSave={handleSettingsSave}
          onClose={() => setShowSettings(false)}
        />
      )}
    </div>
  );
};
