/**
 * Formatting helpers for reasoning/thinking blocks, token counting, and live chat header telemetry.
 */
import type { NetworkMode, NetworkStatus, P2PTransportKind } from "../types/node";

export interface ParsedThinkingContent {
  hasThinking: boolean;
  thinking: string;
  answer: string;
  isThinkingInProgress: boolean;
}

const CODE_SEGMENT_RE = /(```[\s\S]*?(?:```|$)|~~~[\s\S]*?(?:~~~|$)|`[^`\n]+`)/g;

const LEADING_ROLE_PREFIX_RE =
  /^\s*(?:<extra_id_1>\s*Assistant\s*:?\s*|<extra_id_2>[^\n]*\n|<\|im_start\|>\s*assistant\b[^\n]*\n?|<\|start_header_id\|>\s*assistant\s*<\|end_header_id\|>\s*|<start_of_turn>\s*model\s*|<\|assistant\|>\s*|<\|CHATBOT_TOKEN\|>\s*|<\|start\|>\s*assistant\s*(?:<\|channel\|>(?:final|response)<\|message\|>\s*)?|<｜Assistant｜>\s*)+/i;

const POSSIBLE_LEADING_PREFIXES = [
  "<extra_id_1>",
  "<extra_id_2>",
  "<|im_start|>",
  "<|start_header_id|>",
  "<start_of_turn>",
  "<|assistant|>",
  "<|chatbot_token|>",
  "<|start|>",
  "<｜assistant｜>",
];

const REASONING_TAG_REPLACEMENTS: ReadonlyArray<readonly [RegExp, string]> = [
  [/<(?:thought|thinking|reasoning)\s*>/gi, "<think>"],
  [/<\/(?:thought|thinking|reasoning)\s*>/gi, "</think>"],
  [/<\|START_THINKING\|>/gi, "<think>"],
  [/<\|END_THINKING\|>/gi, "</think>"],
  [/\[THINK\]/gi, "<think>"],
  [/\[\/THINK\]/gi, "</think>"],
  [
    /(?:<\|start\|>\s*assistant\s*)?<\|channel\|>\s*(?:analysis|thought|commentary)\s*<\|message\|>/gi,
    "<think>",
  ],
  [
    /<\|end\|>\s*(?:<\|start\|>\s*assistant\s*)?<\|channel\|>\s*(?:final|response)\s*<\|message\|>/gi,
    "</think>\n\n",
  ],
  [
    /(?:<\|start\|>\s*assistant\s*)?<\|channel\|>\s*(?:final|response)\s*<\|message\|>/gi,
    "",
  ],
];

const TURN_STOP_RE =
  /(?:<extra_id_0>|<extra_id_1>|\n\s*<extra_id_2>|<\|im_end\|>|<\|im_start\|>\s*(?:user|system|tool)\b|<\|endoftext\|>|<\|eot_id\|>|<\|eom_id\|>|<\|end_of_text\|>|<\|start_header_id\|>\s*(?:user|system|ipython)\b|<end_of_turn>|<start_of_turn>\s*user\b|<eos>|<\|END_OF_TURN_TOKEN\|>|<\|USER_TOKEN\|>|<\|return\|>|<｜User｜>|<｜end▁of▁sentence｜>)/i;

const INLINE_CONTROL_TOKENS_RE =
  /(?:<extra_id_\d+>|<SPECIAL_\d+>|<\/?s>|<pad>|<unk>|<\|pad\|>|<\|end\|>|<\|assistant\|>|<\|user\|>)/gi;

const STREAMING_PARTIAL_TAG_PREFIXES = [
  "<extra_id_",
  "<special_",
  "<|",
  "<｜",
  "<s>",
  "</s>",
  "<pad>",
  "<unk>",
  "<eos>",
  "<end_of_turn>",
  "<start_of_turn>",
  "<think>",
  "</think>",
  "<thought>",
  "</thought>",
  "<thinking>",
  "</thinking>",
  "<reasoning>",
  "</reasoning>",
];

function isIncompleteLeadingHeader(text: string): boolean {
  if (text.length >= 96) {
    return false;
  }
  const stripped = text.trimStart();
  if (!stripped) {
    return true;
  }
  const lowered = stripped.toLowerCase();
  if (
    lowered.startsWith("<extra_id_2>") ||
    lowered.startsWith("<|im_start|>") ||
    lowered.startsWith("<|start|>")
  ) {
    return !stripped.includes("\n") && !lowered.includes("<|message|>");
  }
  if (lowered.startsWith("<extra_id_1>")) {
    const after = stripped.slice("<extra_id_1>".length).trimStart().toLowerCase();
    if (!after) {
      return true;
    }
    if ("assistant".startsWith(after) || after.startsWith("assistant")) {
      return after.length < "assistant\n".length && !after.includes("\n");
    }
    return false;
  }
  return POSSIBLE_LEADING_PREFIXES.some(
    (prefix) =>
      (prefix.startsWith(lowered) || lowered.startsWith(prefix)) &&
      stripped.length < prefix.length + 16 &&
      !stripped.includes("\n")
  );
}

function stripStreamingTrailingPartialTag(prose: string): string {
  if (!prose) {
    return prose;
  }
  const lastLt = prose.lastIndexOf("<");
  if (lastLt !== -1 && prose.length - lastLt <= 64) {
    const afterLt = prose.slice(lastLt);
    if (!afterLt.includes(">") && !afterLt.includes("\n")) {
      const afterLower = afterLt.toLowerCase();
      if (
        STREAMING_PARTIAL_TAG_PREFIXES.some(
          (prefix) => prefix.startsWith(afterLower) || afterLower.startsWith(prefix)
        )
      ) {
        return prose.slice(0, lastLt);
      }
    }
  }
  const lastBr = prose.lastIndexOf("[");
  if (lastBr !== -1 && prose.length - lastBr <= 16) {
    const afterBr = prose.slice(lastBr);
    if (!afterBr.includes("]") && !afterBr.includes("\n") && afterBr.length >= 2) {
      const afterUpper = afterBr.toUpperCase();
      if ("[THINK]".startsWith(afterUpper) || "[/THINK]".startsWith(afterUpper)) {
        return prose.slice(0, lastBr);
      }
    }
  }
  return prose;
}

interface NormalizedBodyResult {
  segments: Array<{ text: string; isCode: boolean }>;
  modified: boolean;
}

function normalizeUniversalSegments(
  rawContent: string,
  isStreaming: boolean
): NormalizedBodyResult {
  let modified = false;
  let body = rawContent.replace(LEADING_ROLE_PREFIX_RE, () => {
    modified = true;
    return "";
  });

  if (isStreaming && isIncompleteLeadingHeader(body)) {
    return { segments: [], modified: true };
  }

  const rawParts = body.split(CODE_SEGMENT_RE);
  const segments: Array<{ text: string; isCode: boolean }> = [];

  for (let i = 0; i < rawParts.length; i += 1) {
    const part = rawParts[i];
    if (!part) {
      continue;
    }
    const isCode = i % 2 === 1;
    if (isCode) {
      segments.push({ text: part, isCode: true });
      continue;
    }

    let prose = part;
    for (const [pattern, replacement] of REASONING_TAG_REPLACEMENTS) {
      const next = prose.replace(pattern, replacement);
      if (next !== prose) {
        modified = true;
        prose = next;
      }
    }

    const stopMatch = TURN_STOP_RE.exec(prose);
    if (stopMatch !== null) {
      prose = prose.slice(0, stopMatch.index);
      modified = true;
      const cleanedStopped = prose.replace(INLINE_CONTROL_TOKENS_RE, () => {
        modified = true;
        return "";
      });
      if (cleanedStopped) {
        segments.push({ text: cleanedStopped, isCode: false });
      }
      break;
    }

    const cleanedProse = prose.replace(INLINE_CONTROL_TOKENS_RE, () => {
      modified = true;
      return "";
    });
    segments.push({ text: cleanedProse, isCode: false });
  }

  if (isStreaming && segments.length > 0) {
    const lastSeg = segments[segments.length - 1];
    if (!lastSeg.isCode) {
      const trimmedTail = stripStreamingTrailingPartialTag(lastSeg.text);
      if (trimmedTail !== lastSeg.text) {
        lastSeg.text = trimmedTail;
        modified = true;
      }
    }
  }

  // Handle orphan closing `</think>` when `<think>` was part of the model prompt template
  let sawOpenThink = false;
  for (let i = 0; i < segments.length; i += 1) {
    const seg = segments[i];
    if (seg.isCode) {
      continue;
    }
    const openIdx = seg.text.search(/<think\s*>/i);
    const closeIdx = seg.text.search(/<\/think\s*>/i);
    if (openIdx !== -1 && (closeIdx === -1 || openIdx < closeIdx)) {
      sawOpenThink = true;
      break;
    }
    if (closeIdx !== -1 && !sawOpenThink) {
      segments.unshift({ text: "<think>", isCode: false });
      modified = true;
      break;
    }
  }

  return { segments, modified };
}

const PROSE_THINK_TOKEN_RE = /<(\/?)think\s*>/gi;

/**
 * Normalize model-specific control/turn tags (`<extra_id_*>`, ChatML, Llama, Gemma, Cohere,
 * OpenAI Harmony) and separate reasoning blocks (`<think>`, `<thought>`, `<thinking>`,
 * `<reasoning>`, `[THINK]`, `<|START_THINKING|>`, Harmony `analysis` channel, or orphan `</think>`)
 * from the final Markdown answer while preserving code blocks and inline backticks.
 */
function isInlineGeneratedMediaMarkdown(rawContent: string): boolean {
  if (rawContent.length < 32 || !rawContent.startsWith("![")) {
    return false;
  }
  const head = rawContent.slice(0, 256);
  return head.includes("](data:image/") || head.includes("](data:video/");
}

export function parseThinkingContent(
  rawContent: string,
  isStreaming: boolean = false
): ParsedThinkingContent {
  if (!rawContent) {
    return {
      hasThinking: false,
      thinking: "",
      answer: "",
      isThinkingInProgress: false,
    };
  }

  if (isInlineGeneratedMediaMarkdown(rawContent)) {
    return {
      hasThinking: false,
      thinking: "",
      answer: rawContent,
      isThinkingInProgress: false,
    };
  }

  const { segments, modified } = normalizeUniversalSegments(rawContent, isStreaming);
  if (segments.length === 0) {
    return {
      hasThinking: false,
      thinking: "",
      answer: "",
      isThinkingInProgress: false,
    };
  }

  const thinkingChunks: string[] = [];
  let currentThinking: string[] = [];
  const answerParts: string[] = [];
  let inThinking = false;
  let sawAnyThinkTag = false;

  for (const seg of segments) {
    if (seg.isCode) {
      if (inThinking) {
        currentThinking.push(seg.text);
      } else {
        answerParts.push(seg.text);
      }
      continue;
    }

    let cursor = 0;
    PROSE_THINK_TOKEN_RE.lastIndex = 0;
    let match = PROSE_THINK_TOKEN_RE.exec(seg.text);
    while (match !== null) {
      sawAnyThinkTag = true;
      const isClosing = match[1] === "/";
      const before = seg.text.slice(cursor, match.index);
      if (before) {
        if (inThinking) {
          currentThinking.push(before);
        } else {
          answerParts.push(before);
        }
      }
      if (!isClosing && !inThinking) {
        inThinking = true;
        currentThinking = [];
      } else if (isClosing && inThinking) {
        const block = currentThinking.join("").trim();
        if (block) {
          thinkingChunks.push(block);
        }
        currentThinking = [];
        inThinking = false;
      }
      cursor = PROSE_THINK_TOKEN_RE.lastIndex;
      match = PROSE_THINK_TOKEN_RE.exec(seg.text);
    }

    if (cursor < seg.text.length) {
      const tail = seg.text.slice(cursor);
      if (inThinking) {
        currentThinking.push(tail);
      } else {
        answerParts.push(tail);
      }
    }
  }

  let isThinkingInProgress = false;
  if (inThinking) {
    const partial = currentThinking.join("").trim();
    if (partial) {
      thinkingChunks.push(partial);
    }
    if (isStreaming) {
      isThinkingInProgress = true;
    }
  }

  const hasAnyTag = sawAnyThinkTag || thinkingChunks.length > 0 || isThinkingInProgress;
  const joinedAnswer = answerParts.join("");

  if (!hasAnyTag) {
    return {
      hasThinking: false,
      thinking: "",
      answer: modified ? joinedAnswer.trim() : joinedAnswer,
      isThinkingInProgress: false,
    };
  }

  return {
    hasThinking: true,
    thinking: thinkingChunks.join("\n\n").trim(),
    answer: joinedAnswer.replace(/^\s*\n{2,}/, "").trim(),
    isThinkingInProgress,
  };
}

/** Extract clean final assistant Markdown answer without reasoning or control tags (for history/copy). */
export function extractCleanAssistantAnswer(rawContent: string): string {
  if (!rawContent) {
    return "";
  }
  const clean = parseThinkingContent(rawContent, false).answer.trim();
  return clean.replace(
    /!\[([^\]]*)\]\(data:(?:image|video)\/[^)]+\)/gi,
    (_m, label: string) => `[Generated media: ${label || "media"}]`
  );
}

/** Deterministic fallback token estimate when exact SSE usage metadata is absent. */
export function estimateTokenCount(text: string): number {
  if (isInlineGeneratedMediaMarkdown(text)) {
    return 1;
  }
  const cleaned = text.trim();
  if (!cleaned) {
    return 0;
  }
  return Math.max(1, Math.ceil(cleaned.length / 4));
}

/** Format token count compactly for message badges and session telemetry. */
export function formatTokenCount(count: number): string {
  const safe = Math.max(0, Math.round(count));
  return `${safe.toLocaleString("en-US")} tok`;
}

export interface TransportLabelParams {
  activeTransport?: P2PTransportKind | null;
  networkStatus?: NetworkStatus | null;
  networkMode?: NetworkMode | null;
  isSoloMode?: boolean;
  connectedPeersCount?: number;
  p2pQuicEnabled?: boolean;
  p2pDirectPeersCount?: number;
  relayConnected?: boolean;
}

/** Resolve a crisp human-readable label describing the active peer transport path. */
export function resolveConnectionTransportLabel(params: TransportLabelParams): string {
  const {
    activeTransport,
    networkStatus,
    networkMode,
    isSoloMode,
    connectedPeersCount = 0,
    p2pQuicEnabled = false,
    p2pDirectPeersCount = 0,
    relayConnected = false,
  } = params;

  switch (activeTransport) {
    case "solo":
      return "Local (Solo)";
    case "lan_direct":
      return "LAN Direct (TCP)";
    case "quic_direct":
      return "QUIC P2P (Direct)";
    case "quic_relay":
      return "QUIC P2P (Relay)";
    case "ws_relay":
      return "WebSocket Relay";
    case "tcp_direct":
      return "TCP Direct";
    default:
      break;
  }

  if (isSoloMode || networkStatus === "offline_solo" || connectedPeersCount === 0) {
    return "Local (Solo)";
  }
  if (p2pQuicEnabled) {
    return p2pDirectPeersCount > 0 ? "QUIC P2P (Direct)" : "QUIC P2P (Relay)";
  }
  if (networkStatus === "lan_only" || networkMode === "lan") {
    return "LAN Direct (TCP)";
  }
  if (relayConnected) {
    return "WebSocket Relay";
  }
  return "TCP Direct";
}

export interface NetworkSpeedParams {
  throughputMbps?: number | null;
  rttMs?: number | null;
  tokensPerSec?: number | null;
  isSolo?: boolean;
}

/** Format live network link throughput/RTT and inference speed cleanly for the chat header. */
export function formatNetworkSpeedSummary(params: NetworkSpeedParams): string {
  const parts: string[] = [];
  const { throughputMbps, rttMs, tokensPerSec, isSolo = false } = params;

  if (typeof throughputMbps === "number" && Number.isFinite(throughputMbps) && throughputMbps > 0) {
    parts.push(`${throughputMbps >= 100 ? throughputMbps.toFixed(0) : throughputMbps.toFixed(1)} Mbps`);
  }
  if (typeof rttMs === "number" && Number.isFinite(rttMs) && rttMs > 0) {
    parts.push(`${Math.round(rttMs)} ms`);
  }
  if (typeof tokensPerSec === "number" && Number.isFinite(tokensPerSec) && tokensPerSec > 0) {
    parts.push(`${tokensPerSec.toFixed(1)} tok/s`);
  }

  if (parts.length > 0) {
    return parts.join(" • ");
  }
  return isSolo ? "Local memory" : "Standby";
}
