import React, { useRef } from "react";
import type { CatalogModelItem, ModelSourceType } from "../types/node";

export type ModelTab = "catalog" | "custom" | "local";
export type CatalogSource = "cloud" | "cache" | "default";

export interface ResolvedModelSelection {
  model: string;
  sourceType: ModelSourceType;
  filename: string | null;
  mmprojFilename: string | null;
}

export function isVisionModel(model: {
  modality?: string | null;
  mmproj_filename?: string | null;
}): boolean {
  return (
    model.modality?.trim().toLowerCase() === "vision" ||
    Boolean(model.mmproj_filename?.trim())
  );
}

export type CatalogFunctionGroupKey =
  | "text"
  | "coding"
  | "multimodal"
  | "image"
  | "video";

export interface CatalogModelGroup {
  key: CatalogFunctionGroupKey;
  label: string;
  models: CatalogModelItem[];
}

const CATALOG_FUNCTION_GROUPS: ReadonlyArray<{
  key: CatalogFunctionGroupKey;
  label: string;
}> = [
  { key: "text", label: "Text & Chat" },
  { key: "coding", label: "Coding" },
  { key: "multimodal", label: "Vision & Multimodal" },
  { key: "image", label: "Text to Image" },
  { key: "video", label: "Text to Video" },
];

function classifyCatalogModelGroup(model: CatalogModelItem): CatalogFunctionGroupKey {
  const task = model.task?.trim().toLowerCase() ?? "";
  const category = model.category?.trim().toLowerCase() ?? "";
  if (task === "image" || category === "image-generation") {
    return "image";
  }
  if (task === "video" || category === "video-generation") {
    return "video";
  }
  if (task === "multimodal" || isVisionModel(model)) {
    return "multimodal";
  }
  if (category === "coding") {
    return "coding";
  }
  return "text";
}

/** Group catalog models into functional categories sorted by estimated RAM within each group. */
export function groupCatalogModelsByFunction(
  models: readonly CatalogModelItem[]
): CatalogModelGroup[] {
  const buckets = new Map<CatalogFunctionGroupKey, CatalogModelItem[]>();
  for (const def of CATALOG_FUNCTION_GROUPS) {
    buckets.set(def.key, []);
  }
  for (const item of models) {
    buckets.get(classifyCatalogModelGroup(item))?.push(item);
  }
  return CATALOG_FUNCTION_GROUPS.map((def) => {
    const items = buckets.get(def.key) ?? [];
    items.sort((a, b) => {
      const ramA = Number.isFinite(a.estimated_ram_gb) ? a.estimated_ram_gb : Number.MAX_SAFE_INTEGER;
      const ramB = Number.isFinite(b.estimated_ram_gb) ? b.estimated_ram_gb : Number.MAX_SAFE_INTEGER;
      if (ramA !== ramB) {
        return ramA - ramB;
      }
      return a.name.localeCompare(b.name);
    });
    return { key: def.key, label: def.label, models: items };
  }).filter((group) => group.models.length > 0);
}

export function inferCustomSourceType(rawInput: string): ModelSourceType {
  const cleaned = rawInput.trim();
  const lowered = cleaned.toLowerCase();
  if (!lowered.startsWith("http://") && !lowered.startsWith("https://")) {
    return "huggingface";
  }
  const withoutFragment = lowered.split("#", 1)[0] ?? lowered;
  const withoutQuery = withoutFragment.split("?", 1)[0] ?? withoutFragment;
  if (
    !withoutQuery.includes("huggingface.co/") ||
    withoutQuery.includes("/resolve/") ||
    withoutQuery.includes("/blob/") ||
    withoutQuery.endsWith(".gguf")
  ) {
    return "direct_url";
  }
  return "huggingface";
}

export function resolveModelSelection(params: {
  modelTab: ModelTab;
  catalogModels: CatalogModelItem[];
  selectedCatalogId: string;
  modelInput: string;
  customFilename: string;
  localFilePath: string;
  customMmproj?: string;
  localMmprojPath?: string;
}): ResolvedModelSelection {
  const {
    modelTab,
    catalogModels,
    selectedCatalogId,
    modelInput,
    customFilename,
    localFilePath,
    customMmproj,
    localMmprojPath,
  } = params;

  if (modelTab === "catalog") {
    const selected =
      catalogModels.find((m) => m.id === selectedCatalogId) ?? catalogModels[0];
    if (selected) {
      return {
        model: selected.repo_id,
        sourceType: "catalog",
        filename: selected.filename ?? null,
        mmprojFilename: selected.mmproj_filename ?? null,
      };
    }
    return {
      model: modelInput.trim(),
      sourceType: "catalog",
      filename: null,
      mmprojFilename: null,
    };
  }

  if (modelTab === "local") {
    return {
      model: localFilePath.trim(),
      sourceType: "local_file",
      filename: null,
      mmprojFilename: localMmprojPath?.trim() || null,
    };
  }

  const customModel = modelInput.trim();
  const detectedType = inferCustomSourceType(customModel);
  return {
    model: customModel,
    sourceType: detectedType,
    filename: detectedType === "huggingface" ? customFilename.trim() || null : null,
    mmprojFilename: customMmproj?.trim() || null,
  };
}

export interface ModelSelectorProps {
  label?: string;
  testIdPrefix?: string;
  modelTab: ModelTab;
  catalogModels: CatalogModelItem[];
  catalogSource: CatalogSource | null;
  isLoadingCatalog: boolean;
  selectedCatalogId: string;
  modelInput: string;
  customFilename: string;
  localFilePath: string;
  customMmproj?: string;
  localMmprojPath?: string;
  disabled: boolean;
  isDesktopShell?: boolean;
  marginBottom?: string;
  onTabChange: (tab: ModelTab) => void;
  onSelectCatalogModel: (catalogId: string, item: CatalogModelItem | undefined) => void;
  onRefreshCatalog: () => void;
  onModelInputChange: (value: string) => void;
  onCustomFilenameChange: (value: string) => void;
  onLocalFilePathChange: (value: string) => void;
  onBrowseLocalFile: (triggerFallbackInput: () => void) => void;
  onCustomMmprojChange?: (value: string) => void;
  onLocalMmprojPathChange?: (value: string) => void;
  onBrowseLocalMmproj?: (triggerFallbackInput: () => void) => void;
}

export const ModelSelector: React.FC<ModelSelectorProps> = ({
  label = "Model Source",
  testIdPrefix = "",
  modelTab,
  catalogModels,
  catalogSource,
  isLoadingCatalog,
  selectedCatalogId,
  modelInput,
  customFilename,
  localFilePath,
  customMmproj = "",
  localMmprojPath = "",
  disabled,
  isDesktopShell,
  marginBottom = "16px",
  onTabChange,
  onSelectCatalogModel,
  onRefreshCatalog,
  onModelInputChange,
  onCustomFilenameChange,
  onLocalFilePathChange,
  onBrowseLocalFile,
  onCustomMmprojChange,
  onLocalMmprojPathChange,
  onBrowseLocalMmproj,
}) => {
  const localFileInputRef = useRef<HTMLInputElement | null>(null);
  const localMmprojInputRef = useRef<HTMLInputElement | null>(null);
  const tid = (name: string): string => `${testIdPrefix}${name}`;
  const resolvedIsDesktopShell =
    isDesktopShell ??
    (typeof window !== "undefined" &&
      ("__TAURI_INTERNALS__" in window || "__TAURI__" in window));
  const selectedCatalogItem =
    catalogModels.find((m) => m.id === selectedCatalogId) ?? catalogModels[0];
  const isSelectedCatalogVision = Boolean(
    selectedCatalogItem && isVisionModel(selectedCatalogItem)
  );

  return (
    <div style={{ marginBottom }}>
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          flexWrap: "wrap",
          gap: "6px",
          marginBottom: "6px",
        }}
      >
        <div style={{ display: "inline-flex", alignItems: "center", gap: "8px", flexWrap: "wrap" }}>
          <span className="native-label" style={{ marginBottom: 0 }}>
            {label}
          </span>
          {modelTab === "catalog" && isSelectedCatalogVision && (
            <span
              data-testid={tid("vision-modality-badge")}
              className="modality-badge modality-badge--vision"
              title="Vision / Video Multimodal Model (supports images & video frames)"
            >
              👁️ Vision / Video
            </span>
          )}
        </div>
        {catalogSource !== null && modelTab === "catalog" && (() => {
          const catalogTooltip =
            catalogSource === "cloud"
              ? "Synced from Cloud"
              : catalogSource === "cache"
                ? "Loaded from ~/.shardai/models_cache.json"
                : "Default Offline Catalog";
          return (
            <span
              role="status"
              tabIndex={0}
              data-testid={tid("catalog-source-badge")}
              data-source={catalogSource}
              data-tooltip={catalogTooltip}
              aria-label={catalogTooltip}
              title={catalogTooltip}
              className={`catalog-cloud-indicator catalog-cloud-indicator--${catalogSource} native-tooltip-trigger`}
            >
              <svg
                data-testid={tid("catalog-cloud-icon")}
                width="16"
                height="16"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.8"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <path d="M17.5 19H7a4.5 4.5 0 0 1-.42-8.98A6 6 0 0 1 18.2 8.2 4 4 0 0 1 17.5 19Z" />
                {catalogSource === "default" && <line x1="3" y1="3" x2="21" y2="21" />}
              </svg>
            </span>
          );
        })()}
      </div>

      <div
        role="tablist"
        aria-label={`${label} Tabs`}
        className="native-segmented"
      >
        {(
          [
            { id: "catalog", label: "Online Catalog" },
            { id: "custom", label: "Custom HF / URL" },
            { id: "local", label: "Local File" },
          ] as const
        ).map((tab) => {
          const active = modelTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={active}
              data-testid={tid(`tab-${tab.id}`)}
              disabled={disabled}
              className={`native-seg-btn${active ? " active" : ""}`}
              onClick={() => onTabChange(tab.id)}
            >
              {tab.label}
            </button>
          );
        })}
      </div>

      {/* Tab 1: Online Catalog */}
      {modelTab === "catalog" && (
        <div
          data-testid={tid("panel-catalog")}
          style={{ display: "flex", gap: "6px", alignItems: "center" }}
        >
          <select
            aria-label={testIdPrefix ? "Room Online Model Catalog" : "Online Model Catalog"}
            data-testid={tid("catalog-model-select")}
            className="native-select"
            value={selectedCatalogId}
            disabled={disabled || catalogModels.length === 0}
            onChange={(e) => {
              const chosenId = e.target.value;
              const found = catalogModels.find((m) => m.id === chosenId);
              onSelectCatalogModel(chosenId, found);
            }}
            style={{ flex: 1 }}
          >
            {catalogModels.length === 0 ? (
              <option value="">
                {isLoadingCatalog
                  ? "Loading model catalog..."
                  : "No catalog models loaded yet — click Refresh"}
              </option>
            ) : (
              groupCatalogModelsByFunction(catalogModels).map((group) => (
                <optgroup key={group.key} label={group.label}>
                  {group.models.map((item) => {
                    const displayGb = Number.isFinite(item.estimated_ram_gb)
                      ? Number(item.estimated_ram_gb.toFixed(1))
                      : item.estimated_ram_gb;
                    return (
                      <option key={item.id} value={item.id}>
                        {item.name}
                        {isVisionModel(item) ? " — 👁️ Vision / Video" : ""} (~
                        {displayGb} GB)
                      </option>
                    );
                  })}
                </optgroup>
              ))
            )}
          </select>
          <button
            type="button"
            data-testid={tid("refresh-catalog-btn")}
            className="native-btn"
            onClick={onRefreshCatalog}
            disabled={isLoadingCatalog || disabled}
          >
            {isLoadingCatalog ? "Syncing..." : "Refresh"}
          </button>
        </div>
      )}

      {/* Tab 2: Custom HF Repo / External Direct URL */}
      {modelTab === "custom" && (
        <div
          data-testid={tid("panel-custom")}
          style={{ display: "flex", flexDirection: "column", gap: "6px" }}
        >
          <input
            id={tid("model-input")}
            data-testid={tid("model-input")}
            type="text"
            className="native-input"
            value={modelInput}
            disabled={disabled}
            onChange={(e) => onModelInputChange(e.target.value)}
            placeholder="HuggingFace Repo (e.g. unsloth/Llama-3.1-8B-Instruct-GGUF) or Direct .gguf URL"
          />
          {inferCustomSourceType(modelInput) === "huggingface" && (
            <input
              type="text"
              data-testid={tid("custom-filename-input")}
              className="native-input"
              value={customFilename}
              disabled={disabled}
              onChange={(e) => onCustomFilenameChange(e.target.value)}
              placeholder="Optional .gguf filename (leave blank to auto-pick Q4_K_M)"
              style={{ fontSize: "12px" }}
            />
          )}
          {onCustomMmprojChange && (
            <input
              type="text"
              data-testid={tid("custom-mmproj-input")}
              className="native-input"
              value={customMmproj}
              disabled={disabled}
              onChange={(e) => onCustomMmprojChange(e.target.value)}
              placeholder={
                inferCustomSourceType(modelInput) === "direct_url"
                  ? "Optional Vision mmproj .gguf URL or local path (leave blank for LLM / Image / Video)"
                  : "Optional Vision mmproj .gguf filename or URL (auto-detected if blank)"
              }
              style={{ fontSize: "12px" }}
            />
          )}
        </div>
      )}

      {/* Tab 3: Local File (.gguf via Tauri File Dialog) */}
      {modelTab === "local" && (
        <div
          data-testid={tid("panel-local")}
          style={{ display: "flex", flexDirection: "column", gap: "6px" }}
        >
          <div style={{ display: "flex", gap: "6px", alignItems: "center" }}>
            <input
              type="text"
              data-testid={tid("local-file-input")}
              className="native-input"
              value={localFilePath}
              disabled={disabled}
              onChange={(e) => onLocalFilePathChange(e.target.value)}
              placeholder="Select or paste absolute path to local .gguf file..."
              style={{ flex: 1 }}
            />
            <input
              ref={localFileInputRef}
              type="file"
              accept=".gguf"
              aria-hidden="true"
              tabIndex={-1}
              style={{ display: "none" }}
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) {
                  const fileWithPath = file as File & { path?: string };
                  onLocalFilePathChange(fileWithPath.path ?? file.name);
                }
              }}
            />
            <button
              type="button"
              data-testid={tid("browse-gguf-btn")}
              className="native-btn"
              disabled={disabled}
              onClick={() => onBrowseLocalFile(() => localFileInputRef.current?.click())}
            >
              Browse (.gguf)
            </button>
          </div>
          {onLocalMmprojPathChange && (
            <div style={{ display: "flex", gap: "6px", alignItems: "center" }}>
              <input
                type="text"
                data-testid={tid("local-mmproj-input")}
                className="native-input"
                value={localMmprojPath}
                disabled={disabled}
                onChange={(e) => onLocalMmprojPathChange(e.target.value)}
                placeholder="Optional Vision mmproj .gguf path or URL (auto-detected if in same folder)"
                style={{ flex: 1, fontSize: "12px" }}
              />
              <input
                ref={localMmprojInputRef}
                type="file"
                accept=".gguf"
                aria-hidden="true"
                tabIndex={-1}
                style={{ display: "none" }}
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) {
                    const fileWithPath = file as File & { path?: string };
                    onLocalMmprojPathChange(fileWithPath.path ?? file.name);
                  }
                }}
              />
              {onBrowseLocalMmproj && (
                <button
                  type="button"
                  data-testid={tid("browse-mmproj-btn")}
                  className="native-btn"
                  disabled={disabled}
                  onClick={() =>
                    onBrowseLocalMmproj(() => localMmprojInputRef.current?.click())
                  }
                  style={{ fontSize: "12px" }}
                >
                  Browse mmproj
                </button>
              )}
            </div>
          )}
          {!resolvedIsDesktopShell && (
            <div
              role="note"
              data-testid={tid("browser-preview-local-path-notice")}
              style={{
                padding: "7px 10px",
                borderRadius: "6px",
                backgroundColor: "var(--bg-surface-subtle)",
                border: "1px solid var(--border-hairline)",
                fontSize: "11.5px",
                color: "var(--text-secondary)",
                lineHeight: 1.4,
              }}
            >
              Browser preview cannot access full local filesystem paths. Paste
              the absolute path to your <code>.gguf</code> file above, or use
              the native desktop app to browse files.
            </div>
          )}
        </div>
      )}
    </div>
  );
};
