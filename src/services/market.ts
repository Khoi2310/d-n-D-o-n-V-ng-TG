import { toVnd } from "./config";
import { API_BASE_URL } from "./config";

export const GOLD_QUOTE_URL = "https://api.gold-api.com/price/XAU";
export const FX_QUOTE_URL = "https://open.er-api.com/v6/latest/USD";
export const MARKET_REFRESH_MS = 60_000;

export interface SpotQuote {
  symbol: "XAU/USD";
  price: number;
  updatedAt: string;
}
export interface ExchangeRate {
  usdVnd: number;
  updatedAt: string;
  nextUpdateAt: string;
}
export interface MarketObservation {
  timestamp: string;
  price: number;
}
function object(value: unknown): Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw new Error("Nguồn trả về dữ liệu không hợp lệ.");
  }
  return value as Record<string, unknown>;
}
function positive(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value) && value > 0;
}
export function parseSpotQuote(value: unknown): SpotQuote {
  const data = object(value);
  if (
    data.symbol !== "XAU" ||
    (data.currency != null && data.currency !== "USD") ||
    !positive(data.price) ||
    typeof data.updatedAt !== "string" ||
    !/^\d{4}-\d{2}-\d{2}T.+(?:Z|[+-]\d{2}:\d{2})$/.test(data.updatedAt) ||
    !Number.isFinite(Date.parse(data.updatedAt))
  ) {
    throw new Error("Chưa nhận được giá XAU/USD và thời điểm cập nhật hợp lệ từ nguồn.");
  }
  return {
    symbol: "XAU/USD",
    price: data.price,
    updatedAt: new Date(data.updatedAt).toISOString(),
  };
}
export function parseExchangeRate(value: unknown): ExchangeRate {
  const data = object(value);
  const rates = object(data.rates);
  if (
    data.result !== "success" ||
    data.base_code !== "USD" ||
    !positive(rates.VND) ||
    !positive(data.time_last_update_unix) ||
    !positive(data.time_next_update_unix) ||
    data.time_next_update_unix <= data.time_last_update_unix
  ) {
    throw new Error("Chưa nhận được tỷ giá USD/VND và mốc cập nhật hợp lệ.");
  }
  const updatedAt = new Date(data.time_last_update_unix * 1000);
  const nextUpdateAt = new Date(data.time_next_update_unix * 1000);
  if (!Number.isFinite(updatedAt.getTime()) || !Number.isFinite(nextUpdateAt.getTime())) {
    throw new Error("Thời điểm cập nhật tỷ giá không hợp lệ.");
  }
  return {
    usdVnd: rates.VND,
    updatedAt: updatedAt.toISOString(),
    nextUpdateAt: nextUpdateAt.toISOString(),
  };
}
async function publicJson(url: string, signal: AbortSignal, fetcher: typeof fetch) {
  const response = await fetcher(url, {
    method: "GET",
    credentials: "omit",
    referrerPolicy: "no-referrer",
    cache: "no-store",
    signal: AbortSignal.any([signal, AbortSignal.timeout(12000)]),
  });
  if (!response.ok) throw new Error("Nguồn dữ liệu tạm thời không phản hồi.");
  return response.json() as Promise<unknown>;
}
export async function fetchSpotQuote(signal: AbortSignal, fetcher = fetch) {
  if (fetcher === fetch && API_BASE_URL) {
    try {
      return parseSpotQuote(await publicJson(`${API_BASE_URL}/market/spot`, signal, fetcher));
    } catch {
      // Cloud host IPs (e.g. Render) may be blocked upstream; fall back to direct public fetch from browser.
    }
  }
  return parseSpotQuote(await publicJson(GOLD_QUOTE_URL, signal, fetcher));
}
export async function fetchExchangeRate(signal: AbortSignal, fetcher = fetch) {
  return parseExchangeRate(await publicJson(FX_QUOTE_URL, signal, fetcher));
}
export function appendObservation(
  previous: MarketObservation[],
  quote: SpotQuote,
): MarketObservation[] {
  const latest = previous.at(-1);
  // Never replace a newer quote with a delayed response, or manufacture extra points.
  if (latest && Date.parse(quote.updatedAt) <= Date.parse(latest.timestamp)) return previous;
  return [...previous, { timestamp: quote.updatedAt, price: quote.price }].slice(-600);
}
export function convertSpot(price: number, usdVnd: number) {
  return { vndPerOunce: price * usdVnd, vndPerLuong: toVnd(price, usdVnd) };
}
export function sourceIsStale(timestamp: string, now = Date.now(), hours = 36) {
  const time = Date.parse(timestamp);
  return !Number.isFinite(time) || time > now + 5 * 60_000 || now - time > hours * 3_600_000;
}
export function sourceIsLive(timestamp: string, now = Date.now(), maxMinutes = 2) {
  const time = Date.parse(timestamp);
  return Number.isFinite(time) && time <= now + 5 * 60_000 && now - time <= maxMinutes * 60_000;
}

export interface SpotStatusMeta {
  label: string;
  badgeColor: "gold" | "green" | "muted" | "red";
  dotColor: string;
}

/** Derive consistent status label and colors for the Gold API spot feed. */
export function getSpotStatusMeta(input: {
  hasQuote: boolean;
  hasError: boolean;
  stale: boolean;
  live: boolean;
}): SpotStatusMeta {
  if (!input.hasQuote) {
    return { label: "Chưa có báo giá", badgeColor: "gold", dotColor: "var(--red)" };
  }
  if (input.hasError) {
    return { label: "Mất kết nối", badgeColor: "red", dotColor: "var(--red)" };
  }
  if (input.stale) {
    return { label: "Dữ liệu cũ", badgeColor: "gold", dotColor: "var(--gold)" };
  }
  if (input.live) {
    return { label: "Trực tiếp", badgeColor: "green", dotColor: "var(--green)" };
  }
  return { label: "Có độ trễ", badgeColor: "muted", dotColor: "var(--gold)" };
}
export function marketTimestamp(timestamp: string) {
  return `${new Intl.DateTimeFormat("vi-VN", {
    timeZone: "Asia/Ho_Chi_Minh",
    day: "2-digit",
    month: "2-digit",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: false,
  }).format(new Date(timestamp))} ICT`;
}
