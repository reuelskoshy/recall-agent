import { useEffect, useRef } from "react";

/** A ref for an element kept in view whenever `count` or `last` changes. */
export function useScrollToEnd<T extends HTMLElement>(count: number, last: unknown) {
  const ref = useRef<T>(null);
  useEffect(() => {
    ref.current?.scrollIntoView({ block: "end" });
  }, [count, last]);
  return ref;
}
