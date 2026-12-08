import { StrictMode } from "react";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  buildConversationMessagesPayload,
  ChatWindow,
} from "../components/ChatWindow";
import type { ChatMessageItem } from "../types/node";

describe("Phase 0 Stabilization UI: Visual History Pruning & SSE Progress", () => {
  afterEach(() => {
    vi.clearAllMocks();
    vi.restoreAllMocks();
  });

  it("prunes historical image/video attachments while preserving document attachments and latest visual turn", () => {
    const history: ChatMessageItem[] = [
      {
        id: "u1",
        role: "user",
        content: "Analyze this older photo and doc",
        createdAt: 1,
        attachments: [
          {
            id: "att-old-img",
            name: "old.png",
            mimeType: "image/png",
            sizeBytes: 2048,
            kind: "image",
            dataUrl: "data:image/png;base64,OLD",
          },
          {
            id: "att-old-doc",
            name: "notes.txt",
            mimeType: "text/plain",
            sizeBytes: 120,
            kind: "document",
            textContent: "important doc context",
          },
        ],
      },
      {
        id: "a1",
        role: "assistant",
        content: "Looked at old.png",
        createdAt: 2,
      },
    ];
    const newestTurn: ChatMessageItem = {
      id: "u2",
      role: "user",
      content: "Now inspect this new photo",
      createdAt: 3,
      attachments: [
        {
          id: "att-new-img",
          name: "new.png",
          mimeType: "image/png",
          sizeBytes: 4096,
          kind: "image",
          dataUrl: "data:image/png;base64,NEW",
        },
      ],
    };

    const payload = buildConversationMessagesPayload(history, newestTurn);
    expect(payload).toHaveLength(3);
    expect(typeof payload[0].content).toBe("string");
    expect(payload[0].content).toContain("[Previous image attachment: old.png]");
    expect(payload[0].content).toContain("important doc context");
    expect(Array.isArray(payload[2].content)).toBe(true);
    if (Array.isArray(payload[2].content)) {
      expect(payload[2].content[1]).toEqual({
        type: "image_url",
        image_url: { url: "data:image/png;base64,NEW", detail: "auto" },
      });
    }
  });

  it("renders : shardai_progress SSE comments in StrictMode and clears when tokens arrive", async () => {
    let sseController: ReadableStreamDefaultController<Uint8Array> | null = null;
    const encoder = new TextEncoder();

    vi.spyOn(globalThis, "fetch").mockImplementationOnce(async () => {
      const stream = new ReadableStream<Uint8Array>({
        start(controller) {
          sseController = controller;
        },
      });
      return new Response(stream, {
        status: 200,
        headers: { "Content-Type": "text/event-stream" },
      });
    });

    render(
      <StrictMode>
        <ChatWindow
          isOpen={true}
          isModelReady={true}
          coveragePercent={100}
          apiBaseUrl="http://127.0.0.1:8000/v1"
          sessionToken="sk-phase0-progress"
          modelId="black-forest-labs/FLUX.1-schnell"
          isSoloMode={true}
          onClose={vi.fn()}
        />
      </StrictMode>
    );

    fireEvent.change(screen.getByTestId("chat-input"), {
      target: { value: "Draw a snowy forest" },
    });
    fireEvent.click(screen.getByTestId("chat-send-btn"));

    await waitFor(() => {
      expect(sseController).not.toBeNull();
    });

    await act(async () => {
      sseController?.enqueue(
        encoder.encode(
          `: shardai_progress ${JSON.stringify({
            stage: "media_denoise",
            message: "Generating image — step 2/4 (~2.5s remaining)",
            step: 2,
            total_steps: 4,
            eta_seconds: 2.5,
          })}\n\n`
        )
      );
    });

    await waitFor(() => {
      expect(screen.getByTestId("chat-stream-progress").textContent).toBe(
        "Generating image — step 2/4 (~2.5s remaining)"
      );
    });

    await act(async () => {
      sseController?.enqueue(
        encoder.encode(
          `data: ${JSON.stringify({
            choices: [{ delta: { content: "Done!" }, finish_reason: "stop" }],
          })}\n\n`
        )
      );
      sseController?.enqueue(encoder.encode("data: [DONE]\n\n"));
      sseController?.close();
    });

    await waitFor(() => {
      expect(screen.queryByTestId("chat-stream-progress")).toBeNull();
      expect(screen.getByTestId("chat-message-assistant").textContent).toContain("Done!");
    });
  });
});
