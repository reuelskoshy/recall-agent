/**
 * The one place the app schedules callbacks. Every timer comes with its cancel
 * function, so the caller has to decide when it stops.
 */
export function after(ms: number, run: () => void): () => void {
  const id = globalThis.setTimeout(run, ms);
  return () => {
    globalThis.clearTimeout(id);
  };
}

/** Run `run` every `ms`, measured from when the previous run finished, so runs never overlap. */
export function every(ms: number, run: () => void | Promise<void>): () => void {
  let stopped = false;
  let cancel = () => {};
  const schedule = () => {
    cancel = after(ms, () => {
      void Promise.resolve()
        .then(run)
        .catch(() => undefined)
        .finally(() => {
          if (!stopped) schedule();
        });
    });
  };
  schedule();
  return () => {
    stopped = true;
    cancel();
  };
}
