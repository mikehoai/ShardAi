import { describe, expect, it } from "vitest";
import {
  estimateTokenCount,
  extractCleanAssistantAnswer,
  formatNetworkSpeedSummary,
  formatTokenCount,
  parseThinkingContent,
  resolveConnectionTransportLabel,
} from "../utils/chatFormatting";

describe("chatFormatting helpers", () => {
  it("parses completed and streaming DeepSeek <think> blocks cleanly", () => {
    const plain = parseThinkingContent("Hello **world**!");
    expect(plain).toEqual({
      hasThinking: false,
      thinking: "",
      answer: "Hello **world**!",
      isThinkingInProgress: false,
    });

    const completed = parseThinkingContent(
      "<think>\nStep 1: analyze\nStep 2: verify\n</think>\n\nThe final answer is **42**."
    );
    expect(completed.hasThinking).toBe(true);
    expect(completed.thinking).toBe("Step 1: analyze\nStep 2: verify");
    expect(completed.answer).toBe("The final answer is **42**.");
    expect(completed.isThinkingInProgress).toBe(false);

    const streaming = parseThinkingContent("<thought>Working on partial thought", true);
    expect(streaming.hasThinking).toBe(true);
    expect(streaming.thinking).toBe("Working on partial thought");
    expect(streaming.answer).toBe("");
    expect(streaming.isThinkingInProgress).toBe(true);
  });

  it("estimates and formats token counts", () => {
    expect(estimateTokenCount("")).toBe(0);
    expect(estimateTokenCount("Hi")).toBe(1);
    expect(estimateTokenCount("12345678")).toBe(2);
    expect(formatTokenCount(1250)).toBe("1,250 tok");
  });

  it("resolves connection transport labels and network speed summaries", () => {
    expect(
      resolveConnectionTransportLabel({
        activeTransport: "quic_direct",
        connectedPeersCount: 2,
      })
    ).toBe("QUIC P2P (Direct)");

    expect(
      resolveConnectionTransportLabel({
        networkStatus: "offline_solo",
        connectedPeersCount: 0,
      })
    ).toBe("Local (Solo)");

    expect(
      resolveConnectionTransportLabel({
        networkStatus: "online",
        connectedPeersCount: 1,
        p2pQuicEnabled: true,
        p2pDirectPeersCount: 0,
      })
    ).toBe("QUIC P2P (Relay)");

    expect(
      formatNetworkSpeedSummary({
        throughputMbps: 24.5,
        rttMs: 19,
        tokensPerSec: 18.2,
      })
    ).toBe("24.5 Mbps • 19 ms • 18.2 tok/s");

    expect(formatNetworkSpeedSummary({ isSolo: true })).toBe("Local memory");
  });

  it("normalizes NVIDIA <extra_id_*>, orphan </think>, Harmony, Gemma, and preserves code spans", () => {
    const nvidia = parseThinkingContent(
      "<extra_id_1>Assistant\n<extra_id_2>quality:4,helpfulness:4\nClean **NVIDIA** output.<extra_id_3>\n<extra_id_1>User\nHallucinated turn"
    );
    expect(nvidia).toEqual({
      hasThinking: false,
      thinking: "",
      answer: "Clean **NVIDIA** output.",
      isThinkingInProgress: false,
    });

    // Streaming partial `<extra_id_` tail is hidden so partial control tags never flash
    const nvidiaStreaming = parseThinkingContent("Streaming reply<extra_id_1", true);
    expect(nvidiaStreaming.answer).toBe("Streaming reply");

    // Orphan closing `</think>` when `<think>` was part of the prompt template
    const orphanThink = parseThinkingContent(
      "Step A: inspect prompt\nStep B: conclude</think>\n\nUniversal **answer**."
    );
    expect(orphanThink.hasThinking).toBe(true);
    expect(orphanThink.thinking).toBe("Step A: inspect prompt\nStep B: conclude");
    expect(orphanThink.answer).toBe("Universal **answer**.");

    // OpenAI Harmony + Cohere + Gemma variants
    const harmony = parseThinkingContent(
      "<|start|>assistant<|channel|>analysis<|message|>Hidden chain<|end|><|start|>assistant<|channel|>final<|message|>Harmony result<|return|>"
    );
    expect(harmony.hasThinking).toBe(true);
    expect(harmony.thinking).toBe("Hidden chain");
    expect(harmony.answer).toBe("Harmony result");

    // Preserves `<extra_id_0>` and `<think>` inside inline code and fenced code blocks
    const withCode = parseThinkingContent(
      "<think>Internal note</think>\n\nExplain `<extra_id_0>` and `<think>demo</think>`:\n```txt\n<extra_id_1>User\n```"
    );
    expect(withCode.hasThinking).toBe(true);
    expect(withCode.thinking).toBe("Internal note");
    expect(withCode.answer).toContain("`<extra_id_0>`");
    expect(withCode.answer).toContain("`<think>demo</think>`");
    expect(withCode.answer).toContain("<extra_id_1>User");

    expect(
      extractCleanAssistantAnswer(
        "<extra_id_1>Assistant\n<think>secret</think>\n\nClean history payload<extra_id_0>"
      )
    ).toBe("Clean history payload");
  });
});
