import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { buildOpenAIMessagePayload } from "../components/ChatWindow";
import {
  classifySafeMediaEmbedUrl,
  isSafeLoopbackMediaUrl,
  MarkdownMessage,
  parseBlocks,
  parseHeadingLine,
  triggerMediaDownload,
} from "../components/MarkdownMessage";
import { streamChatCompletion } from "../services/engineApi";
import { estimateTokenCount, parseThinkingContent } from "../utils/chatFormatting";

describe("MarkdownMessage linear O(N) ATX heading parser (Issue #84)", () => {
  it("parses and renders standard # through ###### headings", () => {
    const markdown = [
      "# Heading Level 1",
      " ## Heading Level 2",
      "  ### Heading Level 3",
      "   #### Heading Level 4",
      "#####\tHeading Level 5",
      "######   Heading Level 6   ",
    ].join("\n");

    const blocks = parseBlocks(markdown);
    expect(blocks).toEqual([
      { type: "heading", level: 1, text: "Heading Level 1" },
      { type: "heading", level: 2, text: "Heading Level 2" },
      { type: "heading", level: 3, text: "Heading Level 3" },
      { type: "heading", level: 4, text: "Heading Level 4" },
      { type: "heading", level: 5, text: "Heading Level 5" },
      { type: "heading", level: 6, text: "Heading Level 6" },
    ]);

    const { container } = render(<MarkdownMessage content={markdown} />);
    for (let level = 1; level <= 6; level += 1) {
      const el = container.querySelector(`h${level}.chat-md-heading.chat-md-h${level}`);
      expect(el).not.toBeNull();
      expect(el?.textContent).toBe(`Heading Level ${level}`);
    }
  });

  it("strips optional closing ### sequences while preserving literal # in '# C#' and '# Issue #84'", () => {
    expect(parseHeadingLine("# Heading ###   ")).toEqual({
      level: 1,
      text: "Heading",
    });
    expect(parseHeadingLine("## Sub Heading\t##\t\r")).toEqual({
      level: 2,
      text: "Sub Heading",
    });
    expect(parseHeadingLine("# C#")).toEqual({
      level: 1,
      text: "C#",
    });
    expect(parseHeadingLine("# C#   ")).toEqual({
      level: 1,
      text: "C#",
    });
    expect(parseHeadingLine("# C# ###   ")).toEqual({
      level: 1,
      text: "C#",
    });
    expect(parseHeadingLine("# Issue #84")).toEqual({
      level: 1,
      text: "Issue #84",
    });
    expect(parseHeadingLine("### Escaped \\#")).toEqual({
      level: 3,
      text: "Escaped \\#",
    });

    const { container } = render(
      <MarkdownMessage content={"# C#\n## Issue #84\n### Escaped \\# ###   "} />
    );
    expect(container.querySelector("h1")?.textContent).toBe("C#");
    expect(container.querySelector("h2")?.textContent).toBe("Issue #84");
    expect(container.querySelector("h3")?.textContent).toBe("Escaped #");
  });

  it("renders inline formatting inside headings and handles table/blockquote boundaries", () => {
    const markdown = [
      "## Release **v1.2**, *linear* `O(N)` & [Guide](https://shardai.online/docs) ###   ",
      "",
      "> ### Quoted **Heading** ##",
      "",
      "| Col A | Col B |",
      "| :--- | :--- |",
      "| 1 | 2 |",
      "# Heading | After Table",
    ].join("\n");

    const { container } = render(<MarkdownMessage content={markdown} />);

    const h2 = container.querySelector("h2.chat-md-heading");
    expect(h2).not.toBeNull();
    expect(h2?.querySelector("strong")?.textContent).toBe("v1.2");
    expect(h2?.querySelector("em")?.textContent).toBe("linear");
    expect(h2?.querySelector("code.chat-md-inline-code")?.textContent).toBe("O(N)");
    expect(h2?.querySelector("a.chat-md-link")?.getAttribute("href")).toBe(
      "https://shardai.online/docs"
    );
    expect(h2?.textContent).toBe("Release v1.2, linear O(N) & Guide");

    const quotedH3 = container.querySelector("blockquote h3.chat-md-heading");
    expect(quotedH3?.textContent).toBe("Quoted Heading");

    expect(container.querySelectorAll("table.chat-md-table tbody tr")).toHaveLength(1);
    const trailingH1 = container.querySelector("h1.chat-md-heading");
    expect(trailingH1?.textContent).toBe("Heading | After Table");
  });

  it("treats '#   ' and empty-after-stripping lines consistently as non-headings across isBlockStarter and parseBlocks", () => {
    expect(parseHeadingLine("#   ")).toBeNull();
    expect(parseHeadingLine("#\t\t\r")).toBeNull();
    expect(parseHeadingLine("# ###")).toBeNull();
    expect(parseHeadingLine("# ###   ")).toBeNull();
    expect(parseHeadingLine("    # Four leading spaces")).toBeNull();
    expect(parseHeadingLine("####### Seven hashes")).toBeNull();
    expect(parseHeadingLine("#NoSpaceAfterHash")).toBeNull();
    expect(parseHeadingLine("# Multi\nLine")).toBeNull();

    expect(parseBlocks("#   ")).toEqual([{ type: "paragraph", lines: ["#   "] }]);
    expect(parseBlocks("First paragraph line\n#   \n# ###   ")).toEqual([
      {
        type: "paragraph",
        lines: ["First paragraph line", "#   ", "# ###   "],
      },
    ]);

    const { container } = render(<MarkdownMessage content="#   " />);
    expect(container.querySelector("h1")).toBeNull();
    expect(container.querySelector("p.chat-md-paragraph")?.textContent).toBe("#   ");
  });

  it("parses and renders pathological ReDoS heading input in linear time (< 50 ms)", () => {
    const line = "# " + " ".repeat(15000) + "x\t" + "#".repeat(15000) + "!";
    const expectedText = "x\t" + "#".repeat(15000) + "!";

    const parseStart = performance.now();
    const blocks = parseBlocks(line);
    const parseElapsedMs = performance.now() - parseStart;

    expect(parseElapsedMs).toBeLessThan(50);
    expect(blocks).toEqual([
      {
        type: "heading",
        level: 1,
        text: expectedText,
      },
    ]);

    const renderStart = performance.now();
    const { container } = render(<MarkdownMessage content={line} isStreaming={true} />);
    const renderElapsedMs = performance.now() - renderStart;

    expect(renderElapsedMs).toBeLessThan(50);
    const h1 = container.querySelector("h1.chat-md-heading");
    expect(h1?.textContent).toBe(expectedText);
    expect(screen.getByTestId("chat-streaming-cursor")).toBeTruthy();
  });

  it("handles trailing-hash pathological input in linear time (< 50 ms)", () => {
    const closingLine = "# " + " ".repeat(15000) + "Streaming Title " + "#".repeat(15000) + "   ";

    const start = performance.now();
    const parsed = parseHeadingLine(closingLine);
    const elapsedMs = performance.now() - start;

    expect(elapsedMs).toBeLessThan(50);
    expect(parsed).toEqual({
      level: 1,
      text: "Streaming Title",
    });
  });

  it("renders generated images and videos cleanly with Download buttons while blocking unsafe SVG/JS URLs", () => {
    const md = [
      "![Generated Image (512x512)](http://127.0.0.1:8000/v1/media/gen_abcdef1234567890.png)",
      "![Generated Video (384x256, 12 frames)](data:video/mp4;base64,AAAAIGZ0eXBpc29t)",
      "![Blocked SVG](data:image/svg+xml;base64,PHN2Zz48L3N2Zz4=)",
      "![Blocked JS](javascript:alert(1))",
    ].join("\n\n");

    const { container } = render(<MarkdownMessage content={md} />);
    const imgEl = screen.getByTestId("chat-generated-image") as HTMLImageElement;
    expect(imgEl.getAttribute("src")).toBe(
      "http://127.0.0.1:8000/v1/media/gen_abcdef1234567890.png"
    );
    const vidEl = screen.getByTestId("chat-generated-video") as HTMLVideoElement;
    expect(vidEl.getAttribute("src")).toBe("data:video/mp4;base64,AAAAIGZ0eXBpc29t");
    expect(vidEl.controls).toBe(true);

    // Download buttons rendered without unsafe `<a href="data:...">` anchors
    expect(screen.getAllByTestId("chat-media-download-btn")).toHaveLength(2);
    expect(container.querySelector('a[href^="data:"]')).toBeNull();
    expect(container.querySelectorAll("img")).toHaveLength(1);
    expect(container.querySelectorAll("video")).toHaveLength(1);
  });

  it("packs multiple extracted video keyframes as ordered OpenAI image_url blocks", () => {
    const payload = buildOpenAIMessagePayload("user", "Analyze this video clip", [
      {
        id: "att-vid-1",
        name: "demo.mp4",
        mimeType: "video/mp4",
        sizeBytes: 2_048_000,
        kind: "video",
        dataUrl: "data:image/jpeg;base64,FRAME1",
        frameDataUrls: [
          "data:image/jpeg;base64,FRAME1",
          "data:image/jpeg;base64,FRAME2",
          "data:image/jpeg;base64,FRAME3",
        ],
      },
    ]);

    expect(Array.isArray(payload.content)).toBe(true);
    expect(payload.content).toEqual([
      {
        type: "text",
        text: "Analyze this video clip\n\n[Attached video: demo.mp4 (2.0 MB)]",
      },
      { type: "image_url", image_url: { url: "data:image/jpeg;base64,FRAME1", detail: "auto" } },
      { type: "image_url", image_url: { url: "data:image/jpeg;base64,FRAME2", detail: "auto" } },
      { type: "image_url", image_url: { url: "data:image/jpeg;base64,FRAME3", detail: "auto" } },
    ]);
  });
});

describe("MarkdownMessage loopback media allowlist & safe download (Issue #116)", () => {
  it("accepts only credential-free loopback /v1/media/ URLs in isSafeLoopbackMediaUrl", () => {
    expect(isSafeLoopbackMediaUrl("http://127.0.0.1:8000/v1/media/gen_abc123.png")).toBe(true);
    expect(isSafeLoopbackMediaUrl("http://localhost:8000/v1/media/gen_abc123.mp4")).toBe(true);
    expect(isSafeLoopbackMediaUrl("http://[::1]:8000/v1/media/gen_abc123.webm")).toBe(true);
    expect(isSafeLoopbackMediaUrl("https://127.0.0.1:8443/v1/media/frame-1.JPG")).toBe(true);

    // Reject external/LAN hosts, credentials, traversal, non-media paths, and bad schemes
    expect(isSafeLoopbackMediaUrl("https://evil.example/track.png")).toBe(false);
    expect(isSafeLoopbackMediaUrl("https://evil.example/v1/media/gen_abc123.png")).toBe(false);
    expect(isSafeLoopbackMediaUrl("http://192.168.1.10/x.png")).toBe(false);
    expect(isSafeLoopbackMediaUrl("http://192.168.1.10:8000/v1/media/gen_abc123.png")).toBe(false);
    expect(isSafeLoopbackMediaUrl("http://user:pass@127.0.0.1:8000/v1/media/gen_abc123.png")).toBe(
      false
    );
    expect(isSafeLoopbackMediaUrl("http://user@localhost:8000/v1/media/gen_abc123.png")).toBe(false);
    expect(isSafeLoopbackMediaUrl("http://127.0.0.1:8000/other/gen_abc123.png")).toBe(false);
    expect(isSafeLoopbackMediaUrl("http://127.0.0.1:8000/v1/media/sub/gen_abc123.png")).toBe(false);
    expect(isSafeLoopbackMediaUrl("http://127.0.0.1:8000/v1/media/../secret.png")).toBe(false);
    expect(isSafeLoopbackMediaUrl("http://127.0.0.1:8000/v1/media/gen..png")).toBe(false);
    expect(isSafeLoopbackMediaUrl("http://127.0.0.1:8000/v1/media/payload.svg")).toBe(false);
    expect(isSafeLoopbackMediaUrl("ftp://127.0.0.1:8000/v1/media/gen_abc123.png")).toBe(false);
    expect(isSafeLoopbackMediaUrl("file:///v1/media/gen_abc123.png")).toBe(false);
  });

  it("mounts loopback /v1/media/ images and videos while keeping external/LAN embeds as plain text", () => {
    expect(
      classifySafeMediaEmbedUrl("http://127.0.0.1:8000/v1/media/gen_01.png", "Generated Image")
    ).toBe("image");
    expect(
      classifySafeMediaEmbedUrl("http://localhost:8000/v1/media/gen_02.mp4", "Generated Video")
    ).toBe("video");
    expect(
      classifySafeMediaEmbedUrl("http://[::1]:8000/v1/media/gen_03.webm", "Clip")
    ).toBe("video");
    expect(classifySafeMediaEmbedUrl("https://evil.example/track.png", "Tracking Pixel")).toBeNull();
    expect(classifySafeMediaEmbedUrl("http://192.168.1.10/x.png", "LAN Probe")).toBeNull();
    expect(
      classifySafeMediaEmbedUrl("https://evil.example/video.mp4", "Generated Video")
    ).toBeNull();

    const md = [
      "![Loopback Img](http://127.0.0.1:8000/v1/media/gen_img_01.png)",
      "![Loopback Vid](http://localhost:8000/v1/media/gen_vid_01.mp4)",
      "![External Tracker](https://evil.example/track.png)",
      "![LAN Probe](http://192.168.1.10/x.png)",
    ].join("\n\n");

    const { container } = render(<MarkdownMessage content={md} />);
    const imgs = container.querySelectorAll("img");
    const vids = container.querySelectorAll("video");
    expect(imgs).toHaveLength(1);
    expect(imgs[0].getAttribute("src")).toBe("http://127.0.0.1:8000/v1/media/gen_img_01.png");
    expect(vids).toHaveLength(1);
    expect(vids[0].getAttribute("src")).toBe("http://localhost:8000/v1/media/gen_vid_01.mp4");
    expect(screen.getAllByTestId("chat-media-download-btn")).toHaveLength(2);

    // External and LAN markdown images remain inert plain text
    expect(container.textContent).toContain("![External Tracker](https://evil.example/track.png)");
    expect(container.textContent).toContain("![LAN Probe](http://192.168.1.10/x.png)");
  });

  it("hardens triggerMediaDownload to reject untrusted URLs and avoid target='_blank'", () => {
    const clickSpy = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});
    const createSpy = vi.spyOn(document, "createElement");

    try {
      triggerMediaDownload("https://evil.example/track.png", "evil.png");
      triggerMediaDownload("http://192.168.1.10/v1/media/gen.png", "lan.png");
      triggerMediaDownload("data:image/svg+xml;base64,PHN2Zz48L3N2Zz4=", "bad.svg");
      triggerMediaDownload("javascript:alert(1)", "xss.png");
      expect(clickSpy).not.toHaveBeenCalled();

      triggerMediaDownload("http://127.0.0.1:8000/v1/media/gen_safe_01.png", "shardai-image.png");
      expect(clickSpy).toHaveBeenCalledTimes(1);
      const createdAnchor = createSpy.mock.results
        .map((r) => r.value)
        .find((el): el is HTMLAnchorElement => el instanceof HTMLAnchorElement);
      expect(createdAnchor).toBeDefined();
      expect(createdAnchor?.href).toBe("http://127.0.0.1:8000/v1/media/gen_safe_01.png");
      expect(createdAnchor?.download).toBe("shardai-image.png");
      expect(createdAnchor?.target).toBe("");
    } finally {
      clickSpy.mockRestore();
      createSpy.mockRestore();
    }
  });

  it("renders generated images with eager loading and shows a placeholder while base64 media streams", () => {
    const partialBase64 = `![Generated Image (512x512)](data:image/png;base64,${"A".repeat(8192)}`;
    const { rerender, container } = render(
      <MarkdownMessage content={partialBase64} isStreaming={true} />
    );
    expect(screen.getByTestId("chat-generated-media-loading")).toBeDefined();
    expect(container.textContent).not.toContain("AAAA");
    expect(parseThinkingContent(partialBase64, true).answer).toBe(partialBase64);
    expect(estimateTokenCount(partialBase64)).toBe(1);

    const completeImg = "![Generated Image (512x512)](http://127.0.0.1:8000/v1/media/gen_eager_01.png)";
    rerender(<MarkdownMessage content={completeImg} isStreaming={false} />);
    const img = screen.getByTestId("chat-generated-image");
    expect(img.getAttribute("loading")).toBe("eager");
    expect(img.getAttribute("decoding")).toBe("async");
  });

  it("auto-completes streamChatCompletion on [DONE] or buffered finish_reason=stop and cancels reader", async () => {
    const encoder = new TextEncoder();
    let cancelledCount = 0;

    // Case 1: Standard SSE media completion -> cancels reader immediately on [DONE]
    const sseChunks = [
      'data: {"choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}\n\n',
      'data: {"choices":[{"index":0,"delta":{"content":"![Generated Image](http://127.0.0.1:8000/v1/media/gen_1.png)"},"finish_reason":null}]}\n\n',
      'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":4,"completion_tokens":1,"total_tokens":5}}\n\n',
      "data: [DONE]\n\n",
    ];
    const stream1 = new ReadableStream<Uint8Array>({
      start(controller) {
        for (const chunk of sseChunks) {
          controller.enqueue(encoder.encode(chunk));
        }
      },
      cancel() {
        cancelledCount += 1;
      },
    });
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response(stream1, {
          status: 200,
          headers: { "Content-Type": "text/event-stream" },
        })
      );

    const tokens1: string[] = [];
    let finish1: string | null = null;
    const out1 = await streamChatCompletion({
      apiBaseUrl: "http://127.0.0.1:8000/v1",
      apiKey: "sk-test",
      model: "unsloth/FLUX.2-klein-4B-GGUF",
      messages: [{ role: "user", content: "cat" }],
      onToken: (t) => tokens1.push(t),
      onFinishReason: (r) => {
        finish1 = r;
      },
    });
    expect(out1).toBe("![Generated Image](http://127.0.0.1:8000/v1/media/gen_1.png)");
    expect(tokens1).toEqual(["![Generated Image](http://127.0.0.1:8000/v1/media/gen_1.png)"]);
    expect(finish1).toBe("stop");
    expect(cancelledCount).toBe(1);

    // Case 2: WebView holds final 14-byte `data: [DONE]\n\n` on keep-alive socket after `finish_reason: "stop"`
    const stream2 = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(
          encoder.encode(
            'data: {"choices":[{"index":0,"delta":{"content":"![Generated Image](http://127.0.0.1:8000/v1/media/gen_2.png)"},"finish_reason":null}]}\n\n' +
              'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
          )
        );
        // Intentionally never enqueue `[DONE]` or close controller to simulate WebView socket coalescing
      },
      cancel() {
        cancelledCount += 1;
      },
    });
    fetchSpy.mockResolvedValueOnce(
      new Response(stream2, {
        status: 200,
        headers: { "Content-Type": "text/event-stream" },
      })
    );

    const out2 = await streamChatCompletion({
      apiBaseUrl: "http://127.0.0.1:8000/v1",
      apiKey: "sk-test",
      model: "unsloth/FLUX.2-klein-4B-GGUF",
      messages: [{ role: "user", content: "dog" }],
      onToken: () => {},
    });
    expect(out2).toBe("![Generated Image](http://127.0.0.1:8000/v1/media/gen_2.png)");
    expect(cancelledCount).toBe(2);
    fetchSpy.mockRestore();
  });
});
