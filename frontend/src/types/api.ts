/**
 * REST types come from ./generated (scripts/gen_api_types.py; CI fails when it is stale).
 * The SSE events and tool `data` shapes below are not in the OpenAPI schema:
 * keep them in sync with backend/app/agent/events.py and backend/app/tools by hand.
 */

import type {
  AuthStatus,
  ChatRequest,
  ComponentHealth,
  ConversationDetail,
  ConversationSummary,
  DocumentOut,
  HealthResponse,
  MemoryOut,
  MemorySaved,
  MessageOut,
  ScoreBreakdown,
  ScoredMemoryOut,
} from "./generated";

export type {
  AuthStatus,
  ChatRequest,
  ComponentHealth,
  ConversationDetail,
  ConversationSummary,
  HealthResponse,
  MemorySaved,
  ScoreBreakdown,
};
export type StoredMessage = MessageOut;
export type DocumentInfo = DocumentOut;
export type DocumentStatus = DocumentOut["status"];
export type MemoryInfo = MemoryOut;
export type MemoryKind = MemoryOut["kind"];
export type ScoredMemoryInfo = ScoredMemoryOut;

/** A memory injected into a turn's prompt. Core memories are always included, unscored. */
export interface RecalledMemory extends Partial<ScoreBreakdown> {
  id: string;
  content: string;
  kind: MemoryKind;
  importance_level: number;
  reason: "core" | "relevant";
}

/** query_database's `data` (mirrors the tool's output). */
export interface QueryResultData {
  /** The SQL that actually ran (normalized by the backend's guard). */
  sql: string;
  columns: string[];
  rows: unknown[][];
  row_count: number;
  /** More rows matched than were returned. */
  truncated: boolean;
  elapsed_ms: number;
  /** Where it ran: "postgres" or "snowflake". */
  backend?: string;
  /** The warehouse's own query ID (Snowflake: look it up in Query History). */
  query_id?: string | null;
}

/** One entry of search_documents' `data.results` (mirrors the tool's output). */
export interface Citation {
  n: number;
  document_id: string;
  filename: string;
  page: number | null;
  /** Innermost heading, for documents without pages. */
  section: string | null;
  /** Ready-made label from the backend, e.g. "a.pdf p.3" or "notes.md § Setup". */
  citation: string;
  chunk_index: number;
  similarity: number;
  snippet: string;
}

/** One web_search result (`data.results` of a web_search tool result). */
export interface WebSearchHit {
  n: number;
  title: string;
  url: string;
  snippet: string;
  score: number | null;
}

/** `data` of a fetch_url tool result. */
export interface FetchedPageData {
  url: string;
  /** After redirects. */
  final_url: string;
  title: string;
  content_type: string;
  chars: number;
  truncated: boolean;
  snippet: string;
}

// ---- Streaming events (SSE) — mirror app.agent.events ------------------------

export type FinishReason = "stop" | "tool_calls" | "length" | "content_filter";

export interface Usage {
  prompt_tokens: number;
  completion_tokens: number;
}

export interface ConversationStartedEvent {
  type: "conversation";
  conversation_id: string;
  title: string;
  run_id: string;
}

export interface MemoriesRecalledEvent {
  type: "memories";
  memories: RecalledMemory[];
}

export interface TokenEvent {
  type: "token";
  text: string;
}

export interface ToolCallEvent {
  type: "tool_call";
  id: string;
  name: string;
  arguments: Record<string, unknown>;
}

export interface ToolResultEvent {
  type: "tool_result";
  id: string;
  name: string;
  /** Exactly what the model saw. */
  content: string;
  is_error: boolean;
  latency_ms: number;
  data: Record<string, unknown> | null;
}

export interface DoneEvent {
  type: "done";
  message_id: string;
  run_id: string;
  finish_reason: FinishReason;
  iterations: number;
  usage: Usage;
}

export interface ErrorEvent {
  type: "error";
  message: string;
  run_id: string | null;
}

/** Discriminated union: switch on `type` and TypeScript narrows the payload. */
export type AgentEvent =
  | ConversationStartedEvent
  | MemoriesRecalledEvent
  | TokenEvent
  | ToolCallEvent
  | ToolResultEvent
  | DoneEvent
  | ErrorEvent;
