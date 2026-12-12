import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { after, every } from "./timers";

beforeEach(() => {
  vi.useFakeTimers();
});
afterEach(() => {
  vi.useRealTimers();
});

describe("after", () => {
  it("runs once after the delay unless cancelled", () => {
    const run = vi.fn();
    after(100, run);
    const cancelled = vi.fn();
    after(100, cancelled)();
    vi.advanceTimersByTime(100);
    expect(run).toHaveBeenCalledTimes(1);
    expect(cancelled).not.toHaveBeenCalled();
  });
});

describe("every", () => {
  it("waits for a slow run to finish before scheduling the next", async () => {
    let finish = () => {};
    const run = vi.fn(() => new Promise<void>((resolve) => (finish = resolve)));
    const stop = every(100, run);
    await vi.advanceTimersByTimeAsync(100);
    await vi.advanceTimersByTimeAsync(500);
    expect(run).toHaveBeenCalledTimes(1);
    finish();
    await vi.advanceTimersByTimeAsync(100);
    expect(run).toHaveBeenCalledTimes(2);
    stop();
    finish();
    await vi.advanceTimersByTimeAsync(1000);
    expect(run).toHaveBeenCalledTimes(2);
  });

  it("keeps polling after a run fails", async () => {
    const run = vi.fn(() => Promise.reject(new Error("offline")));
    const stop = every(100, run);
    await vi.advanceTimersByTimeAsync(300);
    expect(run).toHaveBeenCalledTimes(3);
    stop();
  });
});
