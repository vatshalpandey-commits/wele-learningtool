/** A typed fetch wrapper that understands the error envelope of REST_API "Conventions". */
import type { ErrorInfo, Error as ErrorEnvelope } from "@/contracts/_generated";

export const API = "/api/v1";

export class ApiError extends globalThis.Error {
  readonly status: number;
  readonly code: string;
  readonly details: Record<string, unknown>;
  readonly retryable: boolean;

  constructor(status: number, info: Partial<ErrorInfo> & { message: string }) {
    super(info.message);
    this.name = "ApiError";
    this.status = status;
    this.code = info.code ?? "E_INTERNAL";
    this.details = (info.details as Record<string, unknown> | undefined) ?? {};
    this.retryable = info.retryable ?? false;
  }
}

/**
 * Fired on `window` when the API answers 401: this browser holds no session cookie (ADR-0017). The shell then shows the
 * signed-out screen instead of a screen full of failed requests.
 */
export const SIGNED_OUT_EVENT = "wele:signed-out";

type Query = Record<string, string | number | boolean | null | undefined>;

export function withQuery(path: string, query?: Query): string {
  if (!query) return path;
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(query)) {
    if (value !== undefined && value !== null && value !== "") params.set(key, String(value));
  }
  const text = params.toString();
  return text ? `${path}${path.includes("?") ? "&" : "?"}${text}` : path;
}

async function toError(response: Response): Promise<ApiError> {
  let envelope: Partial<ErrorEnvelope> | undefined;
  try {
    envelope = (await response.json()) as Partial<ErrorEnvelope>;
  } catch {
    envelope = undefined;
  }
  if (envelope?.error) return new ApiError(response.status, envelope.error);
  return new ApiError(response.status, { message: response.statusText || `HTTP ${response.status}`, code: "E_INTERNAL" });
}

export interface RequestOptions {
  query?: Query;
  body?: unknown;
  signal?: AbortSignal;
  headers?: Record<string, string>;
  /** Send `body` as it is (raw bytes or FormData) instead of JSON. */
  raw?: BodyInit;
  /** Let the request finish after the page closes (a last resume position, ADR-0025). */
  keepalive?: boolean;
}

export interface ApiResponse<T> {
  status: number;
  data: T;
  headers: Headers;
}

export async function request<T>(method: string, path: string, options: RequestOptions = {}): Promise<ApiResponse<T>> {
  const headers: Record<string, string> = { Accept: "application/json", ...options.headers };
  let body: BodyInit | undefined;
  if (options.raw !== undefined) body = options.raw;
  else if (options.body !== undefined) {
    headers["Content-Type"] = "application/json";
    body = JSON.stringify(options.body);
  }
  let response: Response;
  try {
    response = await fetch(withQuery(`${API}${path}`, options.query), { method, headers, body, signal: options.signal, keepalive: options.keepalive });
  } catch (cause) {
    if (cause instanceof DOMException && cause.name === "AbortError") throw cause;
    throw new ApiError(0, { message: "Cannot reach WeLe. Is it running?", code: "E_NETWORK" });
  }
  if (response.status === 401) window.dispatchEvent(new Event(SIGNED_OUT_EVENT));
  if (!response.ok) throw await toError(response);
  if (response.status === 204) return { status: 204, data: undefined as T, headers: response.headers };
  const type = response.headers.get("content-type") ?? "";
  const data = (type.includes("json") ? await response.json() : await response.text()) as T;
  return { status: response.status, data, headers: response.headers };
}

export const api = {
  get: async <T>(path: string, query?: Query, signal?: AbortSignal) => (await request<T>("GET", path, { query, signal })).data,
  post: async <T>(path: string, body?: unknown) => (await request<T>("POST", path, { body })).data,
  put: async <T>(path: string, body?: unknown) => (await request<T>("PUT", path, { body })).data,
  patch: async <T>(path: string, body?: unknown) => (await request<T>("PATCH", path, { body })).data,
  delete: async (path: string) => {
    await request<void>("DELETE", path);
  },
};
