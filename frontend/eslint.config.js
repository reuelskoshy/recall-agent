import js from "@eslint/js";
import reactHooks from "eslint-plugin-react-hooks";
import reactRefresh from "eslint-plugin-react-refresh";
import globals from "globals";
import tseslint from "typescript-eslint";

const TIMER_MESSAGE =
  "Use after() from src/lib/timers and call its cancel function in cleanup. Never delay to fix ordering: await the promise or react to state.";
const TIMERS = [
  "setTimeout",
  "setInterval",
  "requestAnimationFrame",
  "requestIdleCallback",
].map((name) => ({ name, message: TIMER_MESSAGE }));

const FETCH_MESSAGE = "Call the backend through src/api/client so auth, errors and timeouts are handled.";
const STORAGE_MESSAGE = "Use readStored()/writeStored() from src/lib/storage: they never throw.";
const STORAGE = ["localStorage", "sessionStorage"].map((name) => ({ name, message: STORAGE_MESSAGE }));
const FETCH = [{ name: "fetch", message: FETCH_MESSAGE }];

const onObjects = (entries) =>
  ["window", "globalThis", "self"].flatMap((object) =>
    entries.map(({ name, message }) => ({ object, property: name, message })),
  );

const EFFECT_MESSAGE =
  "Effects live only in src/hooks: write or reuse a named hook (e.g. useDebouncedValue, useScrollToEnd) and call it from the component.";
const EFFECTS = ["useEffect", "useLayoutEffect", "useInsertionEffect"];
const restrictEffects = [
  "error",
  { paths: [{ name: "react", importNames: EFFECTS, message: EFFECT_MESSAGE }] },
];

const restrict = (allowed) => {
  const banned = [TIMERS, FETCH, STORAGE].filter((group) => !allowed.includes(group)).flat();
  return {
    "no-restricted-globals": ["error", ...banned],
    "no-restricted-properties": [
      "error",
      ...onObjects(banned),
      ...EFFECTS.map((property) => ({ object: "React", property, message: EFFECT_MESSAGE })),
    ],
  };
};

export default tseslint.config(
  { ignores: ["dist"] },
  {
    linterOptions: { noInlineConfig: true, reportUnusedDisableDirectives: "error" },
  },
  {
    files: ["**/*.{ts,tsx}"],
    extends: [
      js.configs.recommended,
      ...tseslint.configs.strictTypeChecked,
      reactHooks.configs.flat.recommended,
      reactRefresh.configs.vite,
    ],
    languageOptions: {
      ecmaVersion: 2022,
      globals: globals.browser,
      parserOptions: {
        projectService: true,
        tsconfigRootDir: import.meta.dirname,
      },
    },
    rules: { "no-restricted-imports": restrictEffects, ...restrict([]) },
  },
  { files: ["src/hooks/**"], rules: { "no-restricted-imports": "off" } },
  { files: ["src/lib/timers.ts"], rules: restrict([TIMERS]) },
  { files: ["src/lib/storage.ts"], rules: restrict([STORAGE]) },
  { files: ["src/api/**"], rules: restrict([FETCH]) },
  { files: ["**/*.test.ts", "**/*.test.tsx"], rules: restrict([TIMERS, FETCH, STORAGE]) },
);
