import React, { useCallback, useEffect, useRef, useState } from "react";
import { DEFAULT_CHAT_MAX_TOKENS, streamChatCompletion } from "../services/engineApi";
import { extractDocumentText, MAX_DOC_TEXT_CHARS } from "../utils/documentExtractor";
import {
  estimateTokenCount,
  extractCleanAssistantAnswer,
  formatNetworkSpeedSummary,
  formatTokenCount,
  parseThinkingContent,
  resolveConnectionTransportLabel,
} from "../utils/chatFormatting";
import MarkdownMessage, { copyTextToClipboard } from "./MarkdownMessage";
import type {
  ChatAttachmentItem,
  ChatAttachmentKind,
  ChatMessageItem,
  NetworkMode,
  NetworkStatus,
  OpenAIChatContentPart,
  OpenAIChatMessagePayload,
  P2PTransportKind,
} from "../types/node";

export interface ChatWindowProps {
  isOpen: boolean;
  isModelReady: boolean;
  coveragePercent: number;
  apiBaseUrl: string;
  sessionToken: string;
  modelId: string;
  roomId?: string;
  sharedRamGb?: number;
  roomTotalRamGb?: number;
  connectedPeersCount?: number;
  networkMode?: NetworkMode | null;
  networkStatus?: NetworkStatus | null;
  isSoloMode?: boolean;
  p2pQuicEnabled?: boolean;
  p2pDirectPeersCount?: number;
  relayConnected?: boolean;
  activeP2pTransport?: P2PTransportKind | null;
  p2pRttMs?: number | null;
  p2pThroughputMbps?: number | null;
  onClose: () => void;
}

const MAX_ATTACHMENT_BYTES = 50 * 1024 * 1024;

const IMAGE_EXTENSIONS = new Set([
  ".png",
  ".jpg",
  ".jpeg",
  ".webp",
  ".gif",
  ".bmp",
]);

const VIDEO_EXTENSIONS = new Set([
  ".mp4",
  ".webm",
  ".mov",
  ".mkv",
  ".avi",
]);

const TEXT_DOCUMENT_EXTENSIONS = new Set([
  ".txt",
  ".md",
  ".markdown",
  ".csv",
  ".json",
  ".xml",
  ".yaml",
  ".yml",
  ".log",
  ".py",
  ".ts",
  ".tsx",
  ".js",
  ".jsx",
  ".html",
  ".css",
  ".sql",
  ".sh",
  ".rs",
  ".go",
  ".java",
  ".c",
  ".cpp",
  ".h",
  ".hpp",
]);

const BINARY_DOCUMENT_EXTENSIONS = new Set([".pdf", ".doc", ".docx"]);

function getFileExtension(name: string): string {
  const dotIdx = name.lastIndexOf(".");
  return dotIdx >= 0 ? name.slice(dotIdx).toLowerCase() : "";
}

export function classifyAttachmentKind(file: File): ChatAttachmentKind | null {
  const mime = (file.type || "").toLowerCase();
  const ext = getFileExtension(file.name);

  if (mime.startsWith("image/") || IMAGE_EXTENSIONS.has(ext)) {
    return "image";
  }
  if (mime.startsWith("video/") || VIDEO_EXTENSIONS.has(ext)) {
    return "video";
  }
  if (
    mime.startsWith("text/") ||
    mime === "application/json" ||
    mime === "application/xml" ||
    mime === "application/pdf" ||
    mime === "application/msword" ||
    mime.startsWith("application/vnd.openxmlformats-officedocument.") ||
    TEXT_DOCUMENT_EXTENSIONS.has(ext) ||
    BINARY_DOCUMENT_EXTENSIONS.has(ext)
  ) {
    return "document";
  }
  return null;
}

function formatFileSize(bytes: number): string {
  if (bytes < 1024) {
    return `${bytes} B`;
  }
  if (bytes < 1024 * 1024) {
    return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function readFileAsDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string") {
        resolve(reader.result);
      } else {
        reject(new Error(`Unable to read "${file.name}" as data URL.`));
      }
    };
    reader.onerror = () => {
      reject(new Error(`Failed to read "${file.name}".`));
    };
    reader.readAsDataURL(file);
  });
}

async function optimizeImageDataUrl(file: File, rawDataUrl: string): Promise<string> {
  if (
    typeof window === "undefined" ||
    typeof document === "undefined" ||
    typeof Image === "undefined" ||
    (typeof navigator !== "undefined" && navigator.userAgent.toLowerCase().includes("jsdom"))
  ) {
    return rawDataUrl;
  }

  return new Promise<string>((resolve) => {
    const img = new Image();
    img.onload = () => {
      try {
        const srcW = img.naturalWidth || img.width || 1024;
        const srcH = img.naturalHeight || img.height || 1024;
        const maxSide = Math.max(srcW, srcH);
        if (maxSide <= 1024 && file.size <= 1_500_000) {
          resolve(rawDataUrl);
          return;
        }
        const scale = Math.min(1, 1024 / maxSide);
        const canvas = document.createElement("canvas");
        canvas.width = Math.max(1, Math.round(srcW * scale));
        canvas.height = Math.max(1, Math.round(srcH * scale));
        const ctx = canvas.getContext("2d");
        if (!ctx) {
          resolve(rawDataUrl);
          return;
        }
        ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
        resolve(canvas.toDataURL("image/jpeg", 0.88));
      } catch {
        resolve(rawDataUrl);
      }
    };
    img.onerror = () => resolve(rawDataUrl);
    img.src = rawDataUrl;
  });
}

async function extractVideoKeyframes(file: File, maxFrames = 4): Promise<string[]> {
  if (
    typeof window === "undefined" ||
    typeof document === "undefined" ||
    typeof URL === "undefined" ||
    typeof URL.createObjectURL !== "function" ||
    (typeof navigator !== "undefined" &&
      navigator.userAgent.toLowerCase().includes("jsdom"))
  ) {
    return [];
  }

  const objectUrl = URL.createObjectURL(file);
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.preload = "auto";

  try {
    return await new Promise<string[]>((resolve) => {
      let settled = false;
      const captured: string[] = [];
      const finish = (result: string[]): void => {
        if (settled) return;
        settled = true;
        window.clearTimeout(timerId);
        video.removeAttribute("src");
        video.load();
        resolve(result);
      };

      const timerId = window.setTimeout(() => finish(captured), 3500);

      const snapshotCurrentFrame = (): string | null => {
        try {
          const srcW = video.videoWidth || 640;
          const srcH = video.videoHeight || 360;
          const scale = Math.min(1, 768 / Math.max(srcW, srcH));
          const canvas = document.createElement("canvas");
          canvas.width = Math.max(1, Math.round(srcW * scale));
          canvas.height = Math.max(1, Math.round(srcH * scale));
          const ctx = canvas.getContext("2d");
          if (!ctx) return null;
          ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
          return canvas.toDataURL("image/jpeg", 0.84);
        } catch {
          return null;
        }
      };

      const onLoadedData = (): void => {
        const dur = video.duration;
        if (!Number.isFinite(dur) || dur <= 0.8 || maxFrames <= 1) {
          const single = snapshotCurrentFrame();
          finish(single ? [single] : []);
          return;
        }

        const ratios = [0.1, 0.37, 0.63, 0.9].slice(0, maxFrames);
        const targets = ratios.map((r) => Math.max(0, Math.min(dur - 0.05, dur * r)));
        let cursor = 0;

        const seekNext = (): void => {
          if (cursor >= targets.length) {
            finish(captured);
            return;
          }
          try {
            video.currentTime = targets[cursor];
          } catch {
            const fallback = snapshotCurrentFrame();
            if (fallback && captured.length === 0) captured.push(fallback);
            finish(captured);
          }
        };

        video.addEventListener("seeked", () => {
          const shot = snapshotCurrentFrame();
          if (shot) {
            captured.push(shot);
          }
          cursor += 1;
          seekNext();
        });

        seekNext();
      };

      video.addEventListener("loadeddata", onLoadedData, { once: true });
      video.addEventListener("error", () => finish(captured), { once: true });
      video.src = objectUrl;
    });
  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}

export function buildOpenAIMessagePayload(
  role: "user" | "assistant",
  text: string,
  attachments?: ChatAttachmentItem[]
): OpenAIChatMessagePayload {
  const sections: string[] = [];
  if (text.trim()) {
    sections.push(text.trim());
  }

  const imageParts: OpenAIChatContentPart[] = [];
  for (const att of attachments ?? []) {
    if (att.kind === "document") {
      if (att.textContent !== undefined) {
        sections.push(`[Attached document: ${att.name}]\n\`\`\`\n${att.textContent}\n\`\`\``);
      } else {
        sections.push(
          `[Attached document: ${att.name} (${formatFileSize(att.sizeBytes)})]`
        );
      }
    } else if (att.kind === "video") {
      sections.push(`[Attached video: ${att.name} (${formatFileSize(att.sizeBytes)})]`);
      if (att.frameDataUrls && att.frameDataUrls.length > 0) {
        for (const frameUrl of att.frameDataUrls) {
          imageParts.push({
            type: "image_url",
            image_url: { url: frameUrl, detail: "auto" },
          });
        }
      } else if (att.dataUrl) {
        imageParts.push({
          type: "image_url",
          image_url: { url: att.dataUrl, detail: "auto" },
        });
      }
    } else if (att.kind === "image" && att.dataUrl) {
      imageParts.push({
        type: "image_url",
        image_url: { url: att.dataUrl, detail: "auto" },
      });
    }
  }

  const combinedText = sections.join("\n\n").trim();
  if (imageParts.length > 0) {
    const contentParts: OpenAIChatContentPart[] = [];
    if (combinedText) {
      contentParts.push({ type: "text", text: combinedText });
    }
    contentParts.push(...imageParts);
    return { role, content: contentParts };
  }

  return { role, content: combinedText };
}

/**
 * Build OpenAI chat history while pruning visual attachments from earlier turns
 * so multi-turn chats do not re-encode historical images/videos on every prompt.
 */
export function buildConversationMessagesPayload(
  baseHistory: ChatMessageItem[],
  userMsg: ChatMessageItem
): OpenAIChatMessagePayload[] {
  const allMessages = [...baseHistory, userMsg];
  let lastVisualIdx = -1;
  for (let i = 0; i < allMessages.length; i += 1) {
    const hasVisual = allMessages[i].attachments?.some(
      (att) => att.kind === "image" || att.kind === "video"
    );
    if (hasVisual) {
      lastVisualIdx = i;
    }
  }

  return allMessages.map((msg, idx) => {
    const baseText =
      msg.role === "assistant" ? extractCleanAssistantAnswer(msg.content) : msg.content;
    if (idx === lastVisualIdx || !msg.attachments || msg.attachments.length === 0) {
      return buildOpenAIMessagePayload(msg.role, baseText, msg.attachments);
    }

    const docAttachments: ChatAttachmentItem[] = [];
    const omittedNotes: string[] = [];
    for (const att of msg.attachments) {
      if (att.kind === "image") {
        omittedNotes.push(`[Previous image attachment: ${att.name}]`);
      } else if (att.kind === "video") {
        omittedNotes.push(`[Previous video attachment: ${att.name}]`);
      } else {
        docAttachments.push(att);
      }
    }
    const mergedText = [baseText.trim(), ...omittedNotes].filter(Boolean).join("\n\n");
    return buildOpenAIMessagePayload(msg.role, mergedText, docAttachments);
  });
}

let messageSeq = 0;

function createMessageId(prefix: string): string {
  messageSeq += 1;
  return `${prefix}-${Date.now()}-${messageSeq}-${Math.random().toString(36).slice(2, 8)}`;
}

export const ChatWindow: React.FC<ChatWindowProps> = ({
  isOpen,
  isModelReady,
  coveragePercent,
  apiBaseUrl,
  sessionToken,
  modelId,
  roomId = "public",
  sharedRamGb,
  roomTotalRamGb,
  connectedPeersCount = 0,
  networkMode = null,
  networkStatus = null,
  isSoloMode = false,
  p2pQuicEnabled = false,
  p2pDirectPeersCount = 0,
  relayConnected = false,
  activeP2pTransport = null,
  p2pRttMs = null,
  p2pThroughputMbps = null,
  onClose,
}) => {
  const [messages, setMessages] = useState<ChatMessageItem[]>([]);
  const [inputValue, setInputValue] = useState<string>("");
  const [attachments, setAttachments] = useState<ChatAttachmentItem[]>([]);
  const [isDragOver, setIsDragOver] = useState<boolean>(false);
  const [isStreaming, setIsStreaming] = useState<boolean>(false);
  const [chatError, setChatError] = useState<string | null>(null);
  const [copiedMessageId, setCopiedMessageId] = useState<string | null>(null);
  const [editingMessageId, setEditingMessageId] = useState<string | null>(null);
  const [editingDraft, setEditingDraft] = useState<string>("");
  const [expandedThinkingIds, setExpandedThinkingIds] = useState<Set<string>>(
    () => new Set()
  );
  const [latestTokensPerSec, setLatestTokensPerSec] = useState<number | null>(null);
  const [streamProgressText, setStreamProgressText] = useState<string | null>(null);

  const isMountedRef = useRef<boolean>(true);
  const extractionSessionRef = useRef<number>(0);
  const abortControllerRef = useRef<AbortController | null>(null);
  const onCloseRef = useRef<() => void>(onClose);
  const editingMessageIdRef = useRef<string | null>(null);
  const copyResetTimerRef = useRef<number | null>(null);
  const messagesEndRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const dragCounterRef = useRef<number>(0);
  const prevModelSessionRef = useRef<{ modelId: string; sessionToken: string }>({
    modelId,
    sessionToken,
  });

  const clearCopyResetTimer = useCallback((): void => {
    if (copyResetTimerRef.current !== null) {
      window.clearTimeout(copyResetTimerRef.current);
      copyResetTimerRef.current = null;
    }
  }, []);

  const setEditingState = useCallback((id: string | null, draft = ""): void => {
    editingMessageIdRef.current = id;
    setEditingMessageId(id);
    setEditingDraft(draft);
  }, []);

  // Track mount lifecycle (StrictMode-safe) and abort active streams on unmount
  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
      extractionSessionRef.current += 1;
      clearCopyResetTimer();
      if (abortControllerRef.current) {
        abortControllerRef.current.abort();
        abortControllerRef.current = null;
      }
    };
  }, [clearCopyResetTimer]);

  // Keep latest onClose callback without re-triggering open-focus or keydown effects
  useEffect(() => {
    onCloseRef.current = onClose;
  }, [onClose]);

  useEffect(() => {
    editingMessageIdRef.current = editingMessageId;
  }, [editingMessageId]);

  // Reset chat history when switching active model or gateway session token
  useEffect(() => {
    const prev = prevModelSessionRef.current;
    if (prev.modelId === modelId && prev.sessionToken === sessionToken) {
      return;
    }
    prevModelSessionRef.current = { modelId, sessionToken };
    extractionSessionRef.current += 1;
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
      abortControllerRef.current = null;
    }
    clearCopyResetTimer();
    setCopiedMessageId(null);
    setEditingState(null, "");
    setExpandedThinkingIds(new Set());
    setLatestTokensPerSec(null);
    setStreamProgressText(null);
    setIsStreaming(false);
    setMessages([]);
    setAttachments([]);
    setIsDragOver(false);
    dragCounterRef.current = 0;
    setChatError(null);
    setInputValue("");
  }, [modelId, sessionToken, clearCopyResetTimer, setEditingState]);

  // Abort active streams and reset transient UI state when closing
  useEffect(() => {
    if (isOpen) {
      return;
    }
    extractionSessionRef.current += 1;
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
      abortControllerRef.current = null;
    }
    clearCopyResetTimer();
    setCopiedMessageId(null);
    setEditingState(null, "");
    setStreamProgressText(null);
    setIsStreaming(false);
    setIsDragOver(false);
    dragCounterRef.current = 0;
  }, [isOpen, clearCopyResetTimer, setEditingState]);

  // Focus composer textarea only when ChatWindow opens
  useEffect(() => {
    if (isOpen) {
      textareaRef.current?.focus();
    }
  }, [isOpen]);

  // Listen for Escape to cancel inline edit or close modal without tearing down on parent re-renders
  useEffect(() => {
    if (!isOpen) return;

    const handleKeyDown = (event: KeyboardEvent): void => {
      if (event.key === "Escape") {
        event.preventDefault();
        if (editingMessageIdRef.current !== null) {
          setEditingState(null, "");
          return;
        }
        onCloseRef.current();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => {
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [isOpen, setEditingState]);

  // Auto-scroll message list on updates
  useEffect(() => {
    if (messagesEndRef.current && typeof messagesEndRef.current.scrollIntoView === "function") {
      messagesEndRef.current.scrollIntoView({ behavior: "smooth" });
    }
  }, [messages, isStreaming]);

  if (!isOpen) {
    return null;
  }

  const canAttachFiles = isModelReady && !isStreaming;

  const processIncomingFiles = async (fileList: FileList | File[]): Promise<void> => {
    if (!canAttachFiles) {
      return;
    }
    const files = Array.from(fileList);
    if (files.length === 0) {
      return;
    }

    const sessionGen = extractionSessionRef.current;
    const isStaleSession = (): boolean =>
      !isMountedRef.current || extractionSessionRef.current !== sessionGen;

    const nextItems: ChatAttachmentItem[] = [];
    const errors: string[] = [];
    for (const file of files) {
      if (isStaleSession()) {
        return;
      }
      if (file.size > MAX_ATTACHMENT_BYTES) {
        errors.push(`File "${file.name}" exceeds the 50 MB attachment limit.`);
        continue;
      }
      const kind = classifyAttachmentKind(file);
      if (kind === null) {
        errors.push(
          `Unsupported file type for "${file.name}". Supported: documents, images, and videos.`
        );
        continue;
      }

      try {
        if (kind === "image") {
          const rawDataUrl = await readFileAsDataUrl(file);
          const dataUrl = await optimizeImageDataUrl(file, rawDataUrl);
          if (isStaleSession()) {
            return;
          }
          nextItems.push({
            id: createMessageId("att"),
            name: file.name,
            mimeType: file.type || "image/png",
            sizeBytes: file.size,
            kind,
            dataUrl,
          });
        } else if (kind === "video") {
          const keyframes = await extractVideoKeyframes(file, 4);
          if (isStaleSession()) {
            return;
          }
          nextItems.push({
            id: createMessageId("att"),
            name: file.name,
            mimeType: file.type || "video/mp4",
            sizeBytes: file.size,
            kind,
            ...(keyframes[0] ? { dataUrl: keyframes[0] } : {}),
            ...(keyframes.length > 0 ? { frameDataUrls: keyframes } : {}),
          });
        } else {
          const textContent = await extractDocumentText(file, MAX_DOC_TEXT_CHARS);
          if (isStaleSession()) {
            return;
          }
          nextItems.push({
            id: createMessageId("att"),
            name: file.name,
            mimeType: file.type || "application/octet-stream",
            sizeBytes: file.size,
            kind,
            textContent,
          });
        }
      } catch (err: unknown) {
        if (isStaleSession()) {
          return;
        }
        const detail = err instanceof Error ? err.message : String(err);
        errors.push(detail);
      }
    }

    if (isStaleSession()) {
      return;
    }

    if (nextItems.length > 0) {
      setAttachments((prev) => [...prev, ...nextItems]);
    }
    if (errors.length > 0) {
      setChatError(errors.join(" "));
    } else if (nextItems.length > 0) {
      setChatError(null);
    }
  };

  const handleRemoveAttachment = (attachmentId: string): void => {
    setAttachments((prev) => prev.filter((item) => item.id !== attachmentId));
  };

  const handleDragEnter = (event: React.DragEvent<HTMLDivElement>): void => {
    event.preventDefault();
    event.stopPropagation();
    if (!canAttachFiles) return;
    dragCounterRef.current += 1;
    setIsDragOver(true);
  };

  const handleDragOver = (event: React.DragEvent<HTMLDivElement>): void => {
    event.preventDefault();
    event.stopPropagation();
    if (!canAttachFiles) {
      if (event.dataTransfer) {
        event.dataTransfer.dropEffect = "none";
      }
      return;
    }
    if (event.dataTransfer) {
      event.dataTransfer.dropEffect = "copy";
    }
  };

  const handleDragLeave = (event: React.DragEvent<HTMLDivElement>): void => {
    event.preventDefault();
    event.stopPropagation();
    if (!canAttachFiles) return;
    dragCounterRef.current = Math.max(0, dragCounterRef.current - 1);
    if (dragCounterRef.current === 0) {
      setIsDragOver(false);
    }
  };

  const handleDrop = (event: React.DragEvent<HTMLDivElement>): void => {
    event.preventDefault();
    event.stopPropagation();
    dragCounterRef.current = 0;
    setIsDragOver(false);
    if (!canAttachFiles) {
      return;
    }
    const droppedFiles = event.dataTransfer?.files;
    if (droppedFiles && droppedFiles.length > 0) {
      void processIncomingFiles(droppedFiles);
    }
  };

  const handleStopGeneration = (): void => {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
      abortControllerRef.current = null;
    }
    setIsStreaming(false);
    setStreamProgressText(null);
    setMessages((prev) =>
      prev.filter((item) => !(item.role === "assistant" && item.content.trim() === ""))
    );
  };

  const handleClearChat = (): void => {
    extractionSessionRef.current += 1;
    clearCopyResetTimer();
    setCopiedMessageId(null);
    setEditingState(null, "");
    setExpandedThinkingIds(new Set());
    setLatestTokensPerSec(null);
    setStreamProgressText(null);
    handleStopGeneration();
    setMessages([]);
    setAttachments([]);
    setChatError(null);
  };

  const handleToggleThinking = (messageId: string): void => {
    setExpandedThinkingIds((prev) => {
      const next = new Set(prev);
      if (next.has(messageId)) {
        next.delete(messageId);
      } else {
        next.add(messageId);
      }
      return next;
    });
  };

  const handleCopyMessage = async (messageId: string, content: string): Promise<void> => {
    const copied = await copyTextToClipboard(content);
    if (!isMountedRef.current || !copied) {
      return;
    }
    clearCopyResetTimer();
    setCopiedMessageId(messageId);
    copyResetTimerRef.current = window.setTimeout(() => {
      if (isMountedRef.current) {
        setCopiedMessageId(null);
      }
      copyResetTimerRef.current = null;
    }, 1800);
  };

  const streamAssistantReply = async (
    baseHistory: ChatMessageItem[],
    userMsg: ChatMessageItem,
    options?: { preserveUserOnPreTokenError?: boolean }
  ): Promise<void> => {
    const assistantMsgId = createMessageId("assistant");
    const assistantPlaceholder: ChatMessageItem = {
      id: assistantMsgId,
      role: "assistant",
      content: "",
      createdAt: Date.now(),
    };

    const requestHistory: OpenAIChatMessagePayload[] = buildConversationMessagesPayload(
      baseHistory,
      userMsg
    );

    setMessages([...baseHistory, userMsg, assistantPlaceholder]);
    setStreamProgressText(null);
    setIsStreaming(true);

    const controller = new AbortController();
    abortControllerRef.current = controller;
    let receivedAnyToken = false;
    let streamedChunkCount = 0;
    let streamedContent = "";
    let reportedCompletionTokens: number | null = null;
    let reportedFinishReason: string | null = null;
    const streamStartedAt =
      typeof performance !== "undefined" ? performance.now() : Date.now();

    try {
      await streamChatCompletion({
        apiBaseUrl,
        apiKey: sessionToken,
        model: modelId,
        messages: requestHistory,
        maxTokens: DEFAULT_CHAT_MAX_TOKENS,
        signal: controller.signal,
        onProgress: (progress) => {
          if (!isMountedRef.current || abortControllerRef.current !== controller) {
            return;
          }
          if (progress.message.trim()) {
            setStreamProgressText(progress.message.trim());
          }
        },
        onFinishReason: (reason) => {
          if (!isMountedRef.current || abortControllerRef.current !== controller) {
            return;
          }
          reportedFinishReason = reason;
        },
        onUsage: (usage) => {
          if (!isMountedRef.current || abortControllerRef.current !== controller) {
            return;
          }
          if (usage.completionTokens > 0) {
            reportedCompletionTokens = usage.completionTokens;
          }
          setMessages((prev) =>
            prev.map((item) =>
              item.id === assistantMsgId && usage.completionTokens > 0
                ? { ...item, tokenCount: usage.completionTokens }
                : item
            )
          );
        },
        onToken: (token) => {
          if (!isMountedRef.current || abortControllerRef.current !== controller) {
            return;
          }
          if (!receivedAnyToken) {
            setStreamProgressText(null);
          }
          receivedAnyToken = true;
          streamedChunkCount += 1;
          streamedContent += token;
          const chunkCountSnapshot = streamedChunkCount;
          const reportedTokensSnapshot = reportedCompletionTokens;
          const elapsedSec = Math.max(
            0.05,
            ((typeof performance !== "undefined" ? performance.now() : Date.now()) -
              streamStartedAt) /
              1000
          );
          const instantTps = Math.round((chunkCountSnapshot / elapsedSec) * 10) / 10;
          setLatestTokensPerSec(instantTps);
          setMessages((prev) =>
            prev.map((item) => {
              if (item.id !== assistantMsgId) {
                return item;
              }
              const nextContent = `${item.content}${token}`;
              const parsed = parseThinkingContent(nextContent, true);
              const nextTokens =
                reportedTokensSnapshot ??
                Math.max(chunkCountSnapshot, estimateTokenCount(nextContent));
              return {
                ...item,
                content: nextContent,
                tokenCount: nextTokens,
                ...(parsed.hasThinking
                  ? { thinkingTokenCount: estimateTokenCount(parsed.thinking) }
                  : {}),
                tokensPerSec: instantTps,
              };
            })
          );
        },
      });
      if (isMountedRef.current && abortControllerRef.current === controller) {
        const finalElapsedSec = Math.max(
          0.05,
          ((typeof performance !== "undefined" ? performance.now() : Date.now()) -
            streamStartedAt) /
            1000
        );
        const finalCompletionTokens =
          reportedCompletionTokens ??
          (streamedChunkCount > 1
            ? streamedChunkCount
            : estimateTokenCount(streamedContent));
        const finalTps =
          streamedChunkCount > 0
            ? Math.round((finalCompletionTokens / finalElapsedSec) * 10) / 10
            : null;
        if (finalTps !== null && finalTps > 0) {
          setLatestTokensPerSec(finalTps);
        }
        const finalParsed = parseThinkingContent(streamedContent, false);
        const finalThinkingTokens = finalParsed.hasThinking
          ? estimateTokenCount(finalParsed.thinking)
          : undefined;
        setMessages((prev) =>
          prev.map((item) => {
            if (item.id !== assistantMsgId) {
              return item;
            }
            const resolvedTps =
              finalTps !== null && finalTps > 0 ? finalTps : item.tokensPerSec;
            return {
              ...item,
              tokenCount: finalCompletionTokens,
              ...(finalThinkingTokens !== undefined
                ? { thinkingTokenCount: finalThinkingTokens }
                : {}),
              ...(resolvedTps ? { tokensPerSec: resolvedTps } : {}),
              ...(reportedFinishReason ? { finishReason: reportedFinishReason } : {}),
            };
          })
        );
      }
    } catch (err) {
      if (!isMountedRef.current || abortControllerRef.current !== controller) {
        return;
      }
      const isAbortError =
        controller.signal.aborted ||
        (err instanceof DOMException && err.name === "AbortError") ||
        (err instanceof Error && err.name === "AbortError");
      if (!isAbortError) {
        const message =
          err instanceof Error
            ? err.message
            : "Failed to complete chat request against local gateway.";
        setChatError(message);
        const didReceiveToken = receivedAnyToken;
        // Remove empty assistant placeholder and, for new sends that failed before any token,
        // drop the failed user message so rejected attachments are not resent on subsequent prompts.
        setMessages((prev) =>
          prev.filter((item) => {
            if (item.id === assistantMsgId && item.content.trim() === "") {
              return false;
            }
            if (
              !options?.preserveUserOnPreTokenError &&
              !didReceiveToken &&
              item.id === userMsg.id
            ) {
              return false;
            }
            return true;
          })
        );
      }
    } finally {
      const isLatestController = abortControllerRef.current === controller;
      if (isLatestController) {
        abortControllerRef.current = null;
        if (isMountedRef.current) {
          setIsStreaming(false);
          setStreamProgressText(null);
        }
      }
      if (isMountedRef.current && (isLatestController || controller.signal.aborted)) {
        setMessages((prev) => {
          const hasEmptyPlaceholder = prev.some(
            (item) => item.id === assistantMsgId && item.content.trim() === ""
          );
          return hasEmptyPlaceholder
            ? prev.filter((item) => !(item.id === assistantMsgId && item.content.trim() === ""))
            : prev;
        });
      }
    }
  };

  const handleSendMessage = async (): Promise<void> => {
    const trimmed = inputValue.trim();
    const pendingAttachments = [...attachments];
    if ((!trimmed && pendingAttachments.length === 0) || isStreaming || !isModelReady) {
      return;
    }

    setChatError(null);
    setInputValue("");
    setAttachments([]);
    setEditingState(null, "");

    const userMsg: ChatMessageItem = {
      id: createMessageId("user"),
      role: "user",
      content: trimmed,
      tokenCount: estimateTokenCount(trimmed),
      ...(pendingAttachments.length > 0 ? { attachments: pendingAttachments } : {}),
      createdAt: Date.now(),
    };

    await streamAssistantReply(messages, userMsg);
  };

  const handleStartEdit = (msg: ChatMessageItem): void => {
    if (isStreaming || !isModelReady) {
      return;
    }
    setEditingState(msg.id, msg.content);
  };

  const handleCancelEdit = (): void => {
    setEditingState(null, "");
  };

  const handleSaveEdit = async (msg: ChatMessageItem, idx: number): Promise<void> => {
    const trimmed = editingDraft.trim();
    const hasAttachments = Boolean(msg.attachments && msg.attachments.length > 0);
    if (isStreaming || !isModelReady || (!trimmed && !hasAttachments)) {
      return;
    }

    const priorMessages = messages.slice(0, idx);
    const updatedUserMsg: ChatMessageItem = {
      ...msg,
      content: trimmed,
      tokenCount: estimateTokenCount(trimmed),
    };

    setChatError(null);
    setEditingState(null, "");
    await streamAssistantReply(priorMessages, updatedUserMsg, {
      preserveUserOnPreTokenError: true,
    });
  };

  const handleRetryAssistantMessage = async (assistantIdx: number): Promise<void> => {
    if (isStreaming || !isModelReady) {
      return;
    }
    let userIdx = -1;
    for (let i = assistantIdx - 1; i >= 0; i -= 1) {
      if (messages[i].role === "user") {
        userIdx = i;
        break;
      }
    }
    if (userIdx < 0) {
      return;
    }
    const targetUserMsg = messages[userIdx];
    const priorMessages = messages.slice(0, userIdx);
    setChatError(null);
    setEditingState(null, "");
    await streamAssistantReply(priorMessages, targetUserMsg, {
      preserveUserOnPreTokenError: true,
    });
  };

  const sessionPromptTokens = messages.reduce(
    (sum, item) =>
      item.role === "user"
        ? sum + (item.tokenCount ?? estimateTokenCount(item.content))
        : sum,
    0
  );
  const sessionCompletionTokens = messages.reduce(
    (sum, item) =>
      item.role === "assistant"
        ? sum + (item.tokenCount ?? estimateTokenCount(item.content))
        : sum,
    0
  );
  const sessionTotalTokens = sessionPromptTokens + sessionCompletionTokens;

  const normalizedRoomId = roomId.trim() || "public";
  const effectiveSharedRam =
    typeof sharedRamGb === "number" && Number.isFinite(sharedRamGb) && sharedRamGb > 0
      ? sharedRamGb
      : null;
  const effectiveRoomTotalRam =
    typeof roomTotalRamGb === "number" &&
    Number.isFinite(roomTotalRamGb) &&
    roomTotalRamGb > 0
      ? Math.max(effectiveSharedRam ?? 0, roomTotalRamGb)
      : effectiveSharedRam;
  const ramTelemetryLabel =
    effectiveSharedRam !== null && effectiveRoomTotalRam !== null
      ? `${effectiveSharedRam} / ${effectiveRoomTotalRam} GB`
      : effectiveSharedRam !== null
        ? `${effectiveSharedRam} GB`
        : "—";

  const roomStatusText =
    isModelReady && coveragePercent >= 100
      ? "Ready (100%)"
      : `Pooling (${Math.round(coveragePercent)}%)`;

  const transportLabel = resolveConnectionTransportLabel({
    activeTransport: activeP2pTransport,
    networkStatus,
    networkMode,
    isSoloMode,
    connectedPeersCount,
    p2pQuicEnabled,
    p2pDirectPeersCount,
    relayConnected,
  });

  const networkSpeedLabel = formatNetworkSpeedSummary({
    throughputMbps: p2pThroughputMbps,
    rttMs: p2pRttMs,
    tokensPerSec: latestTokensPerSec,
    isSolo: transportLabel === "Local (Solo)",
  });

  const handleSubmitForm = (event: React.FormEvent): void => {
    event.preventDefault();
    void handleSendMessage();
  };

  const handleTextareaKeyDown = (event: React.KeyboardEvent<HTMLTextAreaElement>): void => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      void handleSendMessage();
    }
  };

  return (
    <div
      className="chat-modal-backdrop"
      data-testid="ai-chat-backdrop"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) {
          onClose();
        }
      }}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label="AI Chat Window"
        data-testid="ai-chat-window"
        className="chat-modal-dialog"
        onDragEnter={handleDragEnter}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
      >
        {isDragOver && canAttachFiles && (
          <div className="chat-drop-overlay" data-testid="chat-drop-overlay">
            <div className="chat-drop-overlay-card">
              <div className="chat-drop-overlay-title">Drop files to attach</div>
              <div className="chat-drop-overlay-subtitle">
                Documents, images, and videos will be added to your prompt
              </div>
            </div>
          </div>
        )}

        <div className="chat-modal-header">
          <div className="chat-header-left">
            <span
              data-testid="chat-window-model"
              className="chat-header-model"
              title={modelId}
            >
              {modelId}
            </span>
            <span className="chat-meta-sep" aria-hidden="true">
              ·
            </span>
            <span
              data-testid="chat-window-endpoint"
              className="chat-header-endpoint"
              title={`API: ${apiBaseUrl} • Key: Active`}
            >
              <code>{apiBaseUrl}</code>
            </span>
            <span className="chat-meta-sep" aria-hidden="true">
              ·
            </span>
            <span
              data-testid="chat-window-readiness"
              className={`chat-readiness-pill${isModelReady ? " ready" : " standby"}`}
            >
              {isModelReady ? "Ready" : `${Math.round(coveragePercent)}%`}
            </span>
          </div>

          <div className="chat-header-right">
            <div className="chat-header-telemetry" data-testid="chat-header-telemetry">
              <span
                data-testid="chat-header-ram"
                className="chat-telemetry-chip"
                title={`RAM contributed / Total room RAM: ${ramTelemetryLabel}`}
                aria-label={`RAM ${ramTelemetryLabel}`}
              >
                <svg
                  width="12"
                  height="12"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                >
                  <rect x="4" y="4" width="16" height="16" rx="2" />
                  <rect x="9" y="9" width="6" height="6" />
                  <path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3" />
                </svg>
                <strong>{ramTelemetryLabel}</strong>
              </span>
              <span
                data-testid="chat-header-room-status"
                className={`chat-telemetry-chip ${
                  isModelReady && coveragePercent >= 100
                    ? "chat-telemetry-chip--ready"
                    : "chat-telemetry-chip--warn"
                }`}
                title={`Room ${normalizedRoomId} (${roomStatusText}${
                  connectedPeersCount > 0 ? ` • ${connectedPeersCount} peers` : ""
                })`}
                aria-label={`Room ${normalizedRoomId} ${roomStatusText}`}
              >
                <svg
                  width="12"
                  height="12"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                >
                  <path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2" />
                  <circle cx="9" cy="7" r="4" />
                  <path d="M23 21v-2a4 4 0 0 0-3-3.87" />
                  <path d="M16 3.13a4 4 0 0 1 0 7.75" />
                </svg>
                <strong>{normalizedRoomId}</strong>
                <span>
                  {isModelReady && coveragePercent >= 100
                    ? "Ready"
                    : `${Math.round(coveragePercent)}%`}
                  {connectedPeersCount > 0 ? ` · ${connectedPeersCount}p` : ""}
                </span>
              </span>
              <span
                data-testid="chat-header-transport"
                className="chat-telemetry-chip"
                title={`Connection transport: ${transportLabel}`}
                aria-label={`Transport ${transportLabel}`}
              >
                <svg
                  width="12"
                  height="12"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                >
                  <polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2" />
                </svg>
                <strong>{transportLabel}</strong>
              </span>
              <span
                data-testid="chat-header-net-speed"
                className="chat-telemetry-chip"
                title={`Network / inference speed: ${networkSpeedLabel}`}
                aria-label={`Speed ${networkSpeedLabel}`}
              >
                <svg
                  width="12"
                  height="12"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                >
                  <polyline points="22 12 18 12 15 21 9 3 6 12 2 12" />
                </svg>
                <strong>{networkSpeedLabel}</strong>
              </span>
              <span
                data-testid="chat-header-session-tokens"
                className="chat-telemetry-chip"
                title={`Session tokens: ${sessionPromptTokens} prompt + ${sessionCompletionTokens} completion`}
                aria-label={`Session ${formatTokenCount(sessionTotalTokens)}`}
              >
                <svg
                  width="12"
                  height="12"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                >
                  <line x1="4" y1="9" x2="20" y2="9" />
                  <line x1="4" y1="15" x2="20" y2="15" />
                  <line x1="10" y1="3" x2="8" y2="21" />
                  <line x1="16" y1="3" x2="14" y2="21" />
                </svg>
                <strong>{formatTokenCount(sessionTotalTokens)}</strong>
              </span>
            </div>

            <span className="chat-header-divider" aria-hidden="true" />

            <div className="chat-modal-actions">
              <button
                type="button"
                data-testid="chat-clear-btn"
                className="native-btn"
                onClick={handleClearChat}
                disabled={messages.length === 0 && attachments.length === 0 && !isStreaming}
              >
                Clear
              </button>
              <button
                type="button"
                data-testid="chat-close-btn"
                className="native-btn chat-window-ctrl-btn chat-window-close-btn"
                aria-label="Close chat window"
                title="Close (Esc)"
                onClick={onClose}
              >
                <svg
                  width="11"
                  height="11"
                  viewBox="0 0 12 12"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.35"
                  strokeLinecap="round"
                  aria-hidden="true"
                >
                  <line x1="2.5" y1="2.5" x2="9.5" y2="9.5" />
                  <line x1="9.5" y1="2.5" x2="2.5" y2="9.5" />
                </svg>
                <span>Close</span>
              </button>
            </div>
          </div>
        </div>

        {!isModelReady && (
          <div
            role="status"
            data-testid="chat-window-not-ready-banner"
            className="chat-standby-banner"
          >
            Model not ready — Waiting for 100% RAM coverage ({Math.round(coveragePercent)}%)
            before sending messages.
          </div>
        )}

        {chatError !== null && (
          <div role="alert" data-testid="chat-error-banner" className="chat-error-banner">
            {chatError}
          </div>
        )}

        <div className="chat-messages-viewport" data-testid="chat-messages-list">
          {messages.length === 0 ? (
            <div className="chat-empty-state" data-testid="chat-empty-state">
              <div className="chat-empty-title">Start a conversation with {modelId}</div>
              <div className="chat-empty-subtitle">
                Connected to <code>{apiBaseUrl}/chat/completions</code> with your active
                session API key. Drag and drop documents, images, or videos here when ready.
              </div>
            </div>
          ) : (
            messages.map((msg, idx) => {
              const isLastStreamingAssistant =
                isStreaming &&
                msg.role === "assistant" &&
                msg.id === messages[messages.length - 1]?.id;
              const isEditing = msg.role === "user" && editingMessageId === msg.id;
              const hasAttachments = Boolean(msg.attachments && msg.attachments.length > 0);
              const canSaveEdit =
                !isStreaming && isModelReady && (editingDraft.trim().length > 0 || hasAttachments);
              const isCopied = copiedMessageId === msg.id;
              const parsedAssistant =
                msg.role === "assistant"
                  ? parseThinkingContent(msg.content, isLastStreamingAssistant)
                  : null;
              const isThinkingExpanded = expandedThinkingIds.has(msg.id);
              const copyPayload = parsedAssistant
                ? parsedAssistant.answer || parsedAssistant.thinking
                : msg.content;
              const msgTokenCount =
                msg.tokenCount ?? estimateTokenCount(msg.content);

              return (
                <div
                  key={msg.id}
                  data-testid={`chat-message-${msg.role}`}
                  data-role={msg.role}
                  className={`chat-bubble-row ${msg.role}`}
                >
                  <div className="chat-bubble-column">
                    <div className={`chat-bubble ${msg.role}`}>
                      {msg.attachments && msg.attachments.length > 0 && (
                        <div
                          className="chat-bubble-attachments"
                          data-testid="chat-message-attachments"
                        >
                          {msg.attachments.map((att) =>
                            att.kind === "image" && att.dataUrl ? (
                              <img
                                key={att.id}
                                src={att.dataUrl}
                                alt={att.name}
                                className="chat-bubble-attachment-img"
                              />
                            ) : (
                              <span
                                key={att.id}
                                className="chat-bubble-attachment-pill"
                                title={att.name}
                              >
                                {att.kind === "video" ? "🎬" : "📄"} {att.name} (
                                {formatFileSize(att.sizeBytes)})
                              </span>
                            )
                          )}
                        </div>
                      )}
                      {isEditing ? (
                        <div className="chat-edit-box">
                          <textarea
                            data-testid="chat-edit-textarea"
                            className="native-input chat-edit-textarea"
                            rows={3}
                            autoFocus
                            aria-label="Edit message"
                            value={editingDraft}
                            onChange={(e) => setEditingDraft(e.target.value)}
                            onKeyDown={(e) => {
                              if (e.key === "Escape") {
                                e.preventDefault();
                                e.stopPropagation();
                                handleCancelEdit();
                                return;
                              }
                              if (e.key === "Enter" && !e.shiftKey) {
                                e.preventDefault();
                                void handleSaveEdit(msg, idx);
                              }
                            }}
                          />
                          <div className="chat-edit-controls">
                            <button
                              type="button"
                              data-testid="chat-edit-cancel-btn"
                              className="native-btn"
                              onClick={handleCancelEdit}
                            >
                              Cancel
                            </button>
                            <button
                              type="button"
                              data-testid="chat-edit-save-btn"
                              className="native-btn native-btn-primary"
                              disabled={!canSaveEdit}
                              onClick={() => void handleSaveEdit(msg, idx)}
                            >
                              Save & Send
                            </button>
                          </div>
                        </div>
                      ) : msg.role === "assistant" ? (
                        <div className="chat-bubble-content chat-bubble-content--markdown">
                          {parsedAssistant?.hasThinking && (
                            <div className="chat-thinking-block" data-testid="chat-thinking-block">
                              <button
                                type="button"
                                data-testid="chat-thinking-toggle"
                                className="chat-thinking-toggle"
                                aria-expanded={isThinkingExpanded}
                                onClick={() => handleToggleThinking(msg.id)}
                              >
                                <span className="chat-thinking-toggle-left">
                                  <svg
                                    width="12"
                                    height="12"
                                    viewBox="0 0 24 24"
                                    fill="none"
                                    stroke="currentColor"
                                    strokeWidth="2.2"
                                    strokeLinecap="round"
                                    strokeLinejoin="round"
                                    aria-hidden="true"
                                    className={`chat-thinking-chevron${
                                      isThinkingExpanded ? " expanded" : ""
                                    }`}
                                  >
                                    <polyline points="9 18 15 12 9 6" />
                                  </svg>
                                  <span>
                                    {parsedAssistant.isThinkingInProgress
                                      ? "Thinking..."
                                      : "Thought process"}
                                  </span>
                                </span>
                                <span className="chat-thinking-meta">
                                  {formatTokenCount(
                                    msg.thinkingTokenCount ??
                                      estimateTokenCount(parsedAssistant.thinking)
                                  )}
                                </span>
                              </button>
                              {isThinkingExpanded && (
                                <div
                                  className="chat-thinking-body"
                                  data-testid="chat-thinking-content"
                                >
                                  <MarkdownMessage
                                    content={parsedAssistant.thinking || "..."}
                                    isStreaming={parsedAssistant.isThinkingInProgress}
                                  />
                                </div>
                              )}
                            </div>
                          )}

                          {isLastStreamingAssistant && !msg.content ? (
                            <>
                              <span
                                className="chat-thinking-indicator"
                                data-testid="chat-thinking-indicator"
                                aria-label="AI is thinking"
                              >
                                <span className="chat-thinking-dot" />
                                <span className="chat-thinking-dot" />
                                <span className="chat-thinking-dot" />
                              </span>
                              {streamProgressText && (
                                <span
                                  className="chat-stream-progress-label"
                                  data-testid="chat-stream-progress"
                                >
                                  {streamProgressText}
                                </span>
                              )}
                            </>
                          ) : parsedAssistant?.hasThinking ? (
                            parsedAssistant.answer ? (
                              <MarkdownMessage
                                content={parsedAssistant.answer}
                                isStreaming={
                                  isLastStreamingAssistant &&
                                  !parsedAssistant.isThinkingInProgress
                                }
                              />
                            ) : isLastStreamingAssistant ? (
                              <span
                                className="chat-thinking-indicator"
                                data-testid="chat-thinking-indicator"
                                aria-label="AI is thinking"
                              >
                                <span className="chat-thinking-dot" />
                                <span className="chat-thinking-dot" />
                                <span className="chat-thinking-dot" />
                              </span>
                            ) : null
                          ) : isLastStreamingAssistant && !(parsedAssistant?.answer ?? msg.content) ? (
                            <span
                              className="chat-thinking-indicator"
                              data-testid="chat-thinking-indicator"
                              aria-label="AI is thinking"
                            >
                              <span className="chat-thinking-dot" />
                              <span className="chat-thinking-dot" />
                              <span className="chat-thinking-dot" />
                            </span>
                          ) : (
                            <MarkdownMessage
                              content={parsedAssistant ? parsedAssistant.answer : msg.content}
                              isStreaming={isLastStreamingAssistant}
                            />
                          )}
                        </div>
                      ) : (
                        <div className="chat-bubble-content chat-bubble-content--markdown">
                          <MarkdownMessage content={msg.content} />
                        </div>
                      )}
                    </div>

                    {!isLastStreamingAssistant && !isEditing && (
                      <div className="chat-bubble-actions" data-testid="chat-message-actions">
                        <button
                          type="button"
                          data-testid="chat-copy-msg-btn"
                          data-copied={isCopied ? "true" : "false"}
                          className={`chat-msg-action-btn chat-msg-action-btn--icon${
                            isCopied ? " copied" : ""
                          }`}
                          aria-label={isCopied ? "Copied message" : "Copy message"}
                          title={isCopied ? "Copied" : "Copy"}
                          onClick={() => void handleCopyMessage(msg.id, copyPayload)}
                        >
                          {isCopied ? (
                            <svg
                              width="13"
                              height="13"
                              viewBox="0 0 24 24"
                              fill="none"
                              stroke="currentColor"
                              strokeWidth="2.2"
                              strokeLinecap="round"
                              strokeLinejoin="round"
                              aria-hidden="true"
                            >
                              <polyline points="20 6 9 17 4 12" />
                            </svg>
                          ) : (
                            <svg
                              width="13"
                              height="13"
                              viewBox="0 0 24 24"
                              fill="none"
                              stroke="currentColor"
                              strokeWidth="2"
                              strokeLinecap="round"
                              strokeLinejoin="round"
                              aria-hidden="true"
                            >
                              <rect x="9" y="9" width="13" height="13" rx="2" ry="2" />
                              <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" />
                            </svg>
                          )}
                        </button>
                        {msg.role === "user" && (
                          <button
                            type="button"
                            data-testid="chat-edit-msg-btn"
                            className="chat-msg-action-btn chat-msg-action-btn--icon"
                            aria-label="Edit message"
                            title="Edit"
                            disabled={isStreaming || !isModelReady}
                            onClick={() => handleStartEdit(msg)}
                          >
                            <svg
                              width="13"
                              height="13"
                              viewBox="0 0 24 24"
                              fill="none"
                              stroke="currentColor"
                              strokeWidth="2"
                              strokeLinecap="round"
                              strokeLinejoin="round"
                              aria-hidden="true"
                            >
                              <path d="M12 20h9" />
                              <path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z" />
                            </svg>
                          </button>
                        )}
                        {msg.role === "assistant" && (
                          <button
                            type="button"
                            data-testid="chat-retry-msg-btn"
                            className="chat-msg-action-btn chat-msg-action-btn--icon"
                            aria-label="Retry response"
                            title="Retry"
                            disabled={isStreaming || !isModelReady}
                            onClick={() => void handleRetryAssistantMessage(idx)}
                          >
                            <svg
                              width="13"
                              height="13"
                              viewBox="0 0 24 24"
                              fill="none"
                              stroke="currentColor"
                              strokeWidth="2"
                              strokeLinecap="round"
                              strokeLinejoin="round"
                              aria-hidden="true"
                            >
                              <polyline points="1 4 1 10 7 10" />
                              <path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10" />
                            </svg>
                          </button>
                        )}
                        <span data-testid="chat-msg-tokens" className="chat-msg-tokens">
                          {formatTokenCount(msgTokenCount)}
                          {msg.role === "assistant" && msg.tokensPerSec
                            ? ` • ${msg.tokensPerSec.toFixed(1)} tok/s`
                            : ""}
                        </span>
                        {msg.role === "assistant" && msg.finishReason === "length" && (
                          <span
                            data-testid="chat-length-limit-note"
                            className="chat-length-limit-note"
                          >
                            (Stopped: max token limit reached)
                          </span>
                        )}
                      </div>
                    )}
                  </div>
                </div>
              );
            })
          )}
          <div ref={messagesEndRef} />
        </div>

        {attachments.length > 0 && (
          <div className="chat-attachments-bar" data-testid="chat-attachments-bar">
            {attachments.map((att, idx) => (
              <div key={att.id} className="chat-attachment-chip">
                {att.dataUrl ? (
                  <img
                    src={att.dataUrl}
                    alt={att.name}
                    className="chat-attachment-thumb"
                  />
                ) : (
                  <span className="chat-attachment-icon" aria-hidden="true">
                    {att.kind === "video" ? "🎬" : "📄"}
                  </span>
                )}
                <div className="chat-attachment-meta">
                  <span className="chat-attachment-name" title={att.name}>
                    {att.name}
                  </span>
                  <span className="chat-attachment-size">{formatFileSize(att.sizeBytes)}</span>
                </div>
                <button
                  type="button"
                  data-testid={`chat-remove-attachment-${idx}`}
                  aria-label={`Remove ${att.name}`}
                  className="chat-attachment-remove"
                  onClick={() => handleRemoveAttachment(att.id)}
                  disabled={isStreaming}
                >
                  ×
                </button>
              </div>
            ))}
          </div>
        )}

        <form className="chat-composer" onSubmit={handleSubmitForm}>
          <input
            ref={fileInputRef}
            type="file"
            multiple
            data-testid="chat-file-input"
            accept="image/*,video/*,.pdf,.doc,.docx,.txt,.md,.csv,.json,.xml,.yaml,.yml,.log,.py,.ts,.tsx,.js,.jsx,.html,.css,.sql,.sh,.rs,.go,.java,.c,.cpp"
            style={{ display: "none" }}
            onChange={(e) => {
              if (e.target.files && e.target.files.length > 0) {
                void processIncomingFiles(e.target.files);
              }
              e.target.value = "";
            }}
          />
          <button
            type="button"
            data-testid="chat-attach-btn"
            className="native-btn chat-attach-btn"
            aria-label="Attach document, image, or video"
            title="Attach document, image, or video"
            disabled={!canAttachFiles}
            onClick={() => fileInputRef.current?.click()}
          >
            <svg
              width="14"
              height="14"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <path d="M21.44 11.05l-9.19 9.19a6 6 0 0 1-8.49-8.49l9.19-9.19a4 4 0 0 1 5.66 5.66l-9.2 9.19a2 2 0 0 1-2.83-2.83l8.49-8.48" />
            </svg>
          </button>
          <textarea
            ref={textareaRef}
            data-testid="chat-input"
            className="native-input chat-textarea"
            rows={2}
            value={inputValue}
            disabled={!isModelReady || isStreaming}
            style={{ opacity: isStreaming ? 0.6 : 1 }}
            onChange={(e) => setInputValue(e.target.value)}
            onKeyDown={handleTextareaKeyDown}
            placeholder={
              isStreaming
                ? "AI is generating a response..."
                : isModelReady
                  ? `Message ${modelId} or drop documents, images, videos... (Enter to send)`
                  : "Model not ready — waiting for 100% RAM coverage..."
            }
          />
          <div className="chat-composer-actions">
            {isStreaming ? (
              <button
                type="button"
                data-testid="chat-stop-btn"
                className="native-btn native-btn-danger"
                onClick={handleStopGeneration}
                style={{ display: "inline-flex", alignItems: "center", gap: "4px" }}
              >
                <svg
                  width="14"
                  height="14"
                  viewBox="0 0 24 24"
                  fill="currentColor"
                  aria-hidden="true"
                >
                  <rect x="4" y="4" width="16" height="16" rx="2" />
                </svg>
                <span>Stop</span>
              </button>
            ) : (
              <button
                type="submit"
                data-testid="chat-send-btn"
                className="native-btn native-btn-primary"
                disabled={!isModelReady || (!inputValue.trim() && attachments.length === 0)}
                style={{ display: "inline-flex", alignItems: "center", gap: "4px" }}
              >
                <svg
                  width="14"
                  height="14"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                >
                  <line x1="12" y1="19" x2="12" y2="5" />
                  <polyline points="5 12 12 5 19 12" />
                </svg>
                <span>Send</span>
              </button>
            )}
          </div>
        </form>
      </div>
    </div>
  );
};

export default ChatWindow;
