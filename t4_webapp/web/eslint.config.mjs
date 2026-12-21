import { defineConfig, globalIgnores } from "eslint/config";
import nextVitals from "eslint-config-next/core-web-vitals";
import nextTs from "eslint-config-next/typescript";

const eslintConfig = defineConfig([
  ...nextVitals,
  ...nextTs,
  // Override default ignores of eslint-config-next.
  globalIgnores([
    // Default ignores of eslint-config-next:
    ".next/**",
    "out/**",
    "build/**",
    "next-env.d.ts",
    // MapLibre worker copied from node_modules (minified, not our code)
    "public/maplibre/**",
  ]),
  // Components copied from shadcn/ui, ReUI and assistant-ui: keep linting them, but don't fail on
  // React Compiler rules about their own internal patterns.
  {
    files: ["components/ui/**", "components/reui/**", "components/assistant-ui/**", "hooks/use-mobile.ts"],
    rules: { "react-hooks/refs": "warn", "react-hooks/set-state-in-effect": "warn" },
  },
]);

export default eslintConfig;
