import { useEffect, useState } from "react";

import { after } from "../lib/timers";

/** `value`, but only once it has stopped changing for `ms`. */
export function useDebouncedValue<T>(value: T, ms: number): T {
  const [settled, setSettled] = useState(value);
  useEffect(
    () =>
      after(ms, () => {
        setSettled(value);
      }),
    [value, ms],
  );
  return settled;
}
