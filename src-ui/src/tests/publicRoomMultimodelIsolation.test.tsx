import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  Dashboard,
  findMatchingLobbyRoom,
  normalizeLobbyModelId,
} from "../components/Dashboard";
import type {
  CatalogModelItem,
  NodeStatusResponse,
  RoomLobbyItem,
} from "../types/node";

vi.mock("@tauri-apps/api/core", () => ({
  invoke: vi.fn(),
}));

vi.mock("@tauri-apps/plugin-dialog", () => ({
  open: vi.fn(),
}));

vi.mock("pdfjs-dist", () => ({
  GlobalWorkerOptions: { workerSrc: "" },
  getDocument: vi.fn(),
}));

describe("Issue #90: Public room multi-model isolation in Dashboard UI", () => {
  afterEach(() => {
    vi.useRealTimers();
    vi.clearAllMocks();
    vi.restoreAllMocks();
    window.localStorage.clear();
    delete (window as unknown as Record<string, unknown>).__TAURI_INTERNALS__;
  });

  it("findMatchingLobbyRoom matches both room_id and normalized activeModelId and preserves custom-room fallback", () => {
    const rooms: RoomLobbyItem[] = [
      {
        room_id: "public",
        model: "meta-llama/Llama-3.1-8B-Instruct",
        nodes_online: 3,
        total_shared_ram_gb: 24,
        is_private: false,
        network_scope: "internet",
      },
      {
        room_id: "public",
        model: "Qwen/Qwen2.5-7B-Instruct",
        nodes_online: 2,
        total_shared_ram_gb: 12,
        is_private: false,
        network_scope: "lan",
      },
    ];

    expect(
      normalizeLobbyModelId("https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/")
    ).toBe("qwen/qwen2.5-7b-instruct");

    const matchedQwen = findMatchingLobbyRoom(
      rooms,
      "",
      "https://huggingface.co/qwen/qwen2.5-7b-instruct"
    );
    expect(matchedQwen?.model).toBe("Qwen/Qwen2.5-7B-Instruct");
    expect(matchedQwen?.total_shared_ram_gb).toBe(12);

    // Different model in "public" does not inherit Llama or Qwen room metadata
    expect(
      findMatchingLobbyRoom(rooms, "public", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
    ).toBeUndefined();

    // Custom room not present in lobby returns undefined (preserves fallback to local shared RAM)
    expect(
      findMatchingLobbyRoom(rooms, "custom-lab-room", "meta-llama/Llama-3.1-8B-Instruct")
    ).toBeUndefined();
  });

  it("renders distinct rows without key collisions for multiple 'public' models in both Lobby table and LAN-only panel", async () => {
    const consoleErrorSpy = vi.spyOn(console, "error").mockImplementation(() => {});

    const multiModelPublicRooms: RoomLobbyItem[] = [
      {
        room_id: "public",
        model: "meta-llama/Llama-3.1-8B-Instruct",
        nodes_online: 2,
        total_shared_ram_gb: 16,
        is_private: false,
        network_scope: "lan",
        coverage_percent: 100,
        redundancy_factor: 1,
      },
      {
        room_id: "public",
        model: "Qwen/Qwen2.5-7B-Instruct",
        nodes_online: 1,
        total_shared_ram_gb: 8,
        is_private: false,
        network_scope: "lan",
        coverage_percent: 50,
        redundancy_factor: 1,
      },
    ];

    let currentNetworkStatus: "online" | "lan_only" = "online";

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.includes("/available-rooms")) {
        return new Response(JSON.stringify(multiModelPublicRooms), { status: 200 });
      }
      if (url.includes("/network-status")) {
        return new Response(
          JSON.stringify({
            network_status: currentNetworkStatus,
            tracker_reachable: currentNetworkStatus === "online",
            tracker_url: "https://tracker.example.com",
            lan_peers_count: 3,
            zeroconf_available: true,
          }),
          { status: 200 }
        );
      }
      if (url.includes("/system/memory")) {
        return new Response(
          JSON.stringify({
            total_ram_gb: 16,
            available_ram_gb: 12,
            max_shareable_ram_gb: 10,
          }),
          { status: 200 }
        );
      }
      return new Response("{}", { status: 200 });
    });

    const { rerender } = render(<Dashboard />);

    await waitFor(() => {
      expect(screen.getAllByTestId("join-room-public")).toHaveLength(2);
    });
    expect(screen.getByText("Llama-3.1-8B")).toBeTruthy();
    expect(screen.getByText("Qwen2.5-7B")).toBeTruthy();

    // Verify LAN-only list view also renders both "public" model rows cleanly
    currentNetworkStatus = "lan_only";
    fireEvent.click(screen.getByTestId("refresh-rooms-btn"));
    rerender(<Dashboard />);

    await waitFor(() => {
      expect(screen.getAllByText("Join LAN")).toHaveLength(2);
    });

    const duplicateKeyErrors = consoleErrorSpy.mock.calls.filter((args) =>
      args.some((arg) => String(arg).includes("same key"))
    );
    expect(duplicateKeyErrors).toHaveLength(0);
  });

  it("matches ChatWindow roomTotalRamGb to the active model in 'public' and falls back cleanly for custom rooms", async () => {
    const catalogModels: CatalogModelItem[] = [
      {
        id: "llama3-8b",
        name: "Llama 3.1 8B",
        repo_id: "meta-llama/Llama-3.1-8B-Instruct",
        filename: "llama.gguf",
        estimated_ram_gb: 6,
        enabled: true,
      },
      {
        id: "qwen25-7b",
        name: "Qwen 2.5 7B",
        repo_id: "Qwen/Qwen2.5-7B-Instruct",
        filename: "qwen.gguf",
        estimated_ram_gb: 5.5,
        enabled: true,
      },
    ];

    const multiModelPublicRooms: RoomLobbyItem[] = [
      {
        room_id: "public",
        model: "meta-llama/Llama-3.1-8B-Instruct",
        nodes_online: 4,
        total_shared_ram_gb: 32,
        is_private: false,
        network_scope: "internet",
        coverage_percent: 100,
      },
      {
        room_id: "public",
        model: "Qwen/Qwen2.5-7B-Instruct",
        nodes_online: 2,
        total_shared_ram_gb: 12,
        is_private: false,
        network_scope: "internet",
        coverage_percent: 100,
      },
    ];

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.includes("/models/catalog")) {
        return new Response(
          JSON.stringify({
            source: "cloud",
            count: catalogModels.length,
            models: catalogModels,
          }),
          { status: 200 }
        );
      }
      if (url.includes("/available-rooms")) {
        return new Response(JSON.stringify(multiModelPublicRooms), { status: 200 });
      }
      if (url.includes("/system/memory")) {
        return new Response(
          JSON.stringify({
            total_ram_gb: 16,
            available_ram_gb: 12,
            max_shareable_ram_gb: 10,
          }),
          { status: 200 }
        );
      }
      if (url.includes("/network-status")) {
        return new Response(
          JSON.stringify({
            network_status: "online",
            tracker_reachable: true,
            tracker_url: "https://tracker.example.com",
            lan_peers_count: 0,
            zeroconf_available: true,
          }),
          { status: 200 }
        );
      }
      if (url.includes("/rooms/check-join")) {
        return new Response(
          JSON.stringify({ allowed: true, room_id: "public", message: "OK" }),
          { status: 200 }
        );
      }
      if (url.includes("/models/download-stream")) {
        return new Response(
          `data: ${JSON.stringify({
            model_id: "Qwen/Qwen2.5-7B-Instruct",
            status: "completed",
            progress: 100,
            downloaded_bytes: 1000,
            total_bytes: 1000,
            local_path: "/tmp/qwen.gguf",
            message: "Ready",
          })}\n\n`,
          { status: 200, headers: { "Content-Type": "text/event-stream" } }
        );
      }
      if (url.includes("/start-node")) {
        const body = JSON.parse(String(init?.body ?? "{}")) as {
          room_id?: string;
          model_id?: string;
        };
        const statusResp: NodeStatusResponse = {
          state: "RUNNING",
          node_id: "node-qwen",
          model_id: body.model_id ?? "Qwen/Qwen2.5-7B-Instruct",
          room_id: body.room_id ?? "public",
          is_private: false,
          is_unlisted: false,
          role: "primary",
          backend: "llama_cpp",
          n_layers: 32,
          total_layers: 32,
          shard_layer_start: 0,
          shard_layer_end: 31,
          allocated_ram_mb: 4096,
          allocated_vram_mb: 0,
          p2p_listen_port: 49152,
          connected_peers_count: 1,
          peers: [],
          session_token: "sk-shard-multimodel-90",
          api_base_url: "http://127.0.0.1:8000/v1",
          coverage_percent: 100,
          is_swarm_ready: true,
          room_total_shared_ram_gb: 0,
          network_status: "online",
          message: "Swarm ready",
        };
        return new Response(JSON.stringify(statusResp), { status: 200 });
      }
      if (url.includes("/stop-node")) {
        return new Response(JSON.stringify({ state: "STOPPED", peers: [] }), {
          status: 200,
        });
      }
      return new Response("{}", { status: 200 });
    });

    render(<Dashboard />);

    const modelSelect = (await screen.findByTestId(
      "catalog-model-select"
    )) as HTMLSelectElement;
    await waitFor(() => {
      expect(modelSelect.disabled).toBe(false);
    });

    // Select Qwen (second "public" entry with 12 GB, NOT Llama's 32 GB)
    fireEvent.change(modelSelect, { target: { value: "qwen25-7b" } });
    await waitFor(() => {
      expect(screen.getAllByTestId("join-room-public")).toHaveLength(2);
    });

    fireEvent.click(screen.getByTestId("toggle-sharing-btn"));
    await waitFor(() => {
      expect(screen.getByTestId("open-chat-window-btn")).toBeTruthy();
    });

    fireEvent.click(screen.getByTestId("open-chat-window-btn"));
    expect(screen.getByLabelText("RAM 4 / 12 GB")).toBeTruthy();

    // Stop node, switch to a custom room not in lobby, start again -> falls back to local sharedRamGb (4 / 4 GB)
    fireEvent.click(screen.getByTestId("toggle-sharing-btn"));
    await waitFor(() => {
      expect(screen.queryByTestId("open-chat-window-btn")).toBeNull();
    });

    fireEvent.change(screen.getByTestId("room-id-input"), {
      target: { value: "custom-private-test" },
    });
    fireEvent.click(screen.getByTestId("toggle-sharing-btn"));
    await waitFor(() => {
      expect(screen.getByTestId("open-chat-window-btn")).toBeTruthy();
    });

    fireEvent.click(screen.getByTestId("open-chat-window-btn"));
    expect(screen.getByLabelText("RAM 4 / 4 GB")).toBeTruthy();
  });
});
