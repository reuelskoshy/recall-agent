import { useEffect, useState } from "react";

import { api, setToken, setUnauthorizedHandler } from "../api/client";

export type GateState = "checking" | "locked" | "open";

/**
 * Whether the app is unlocked. Any later 401 (e.g. the password was changed)
 * locks it again.
 */
export function useAccessGate() {
  const [state, setState] = useState<GateState>("checking");

  useEffect(() => {
    let cancelled = false;
    setUnauthorizedHandler(() => {
      setToken(null);
      setState("locked");
    });
    api
      .authStatus()
      .then((status) => {
        if (!cancelled) setState(status.authenticated ? "open" : "locked");
      })
      .catch(() => {
        // Backend unreachable: render the app, whose health badge explains the problem.
        if (!cancelled) setState("open");
      });
    return () => {
      cancelled = true;
      setUnauthorizedHandler(null);
    };
  }, []);

  return { state, unlock: () => { setState("open"); } };
}
