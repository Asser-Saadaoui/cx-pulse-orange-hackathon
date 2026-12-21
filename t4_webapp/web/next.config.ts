import type { NextConfig } from "next";

// The FastAPI server (api/main.py) runs next to Next.js on the same machine.
// Browser → /api/* → Next.js → CX_API_URL/* : one origin, one port to tunnel (3000).
const API = process.env.CX_API_URL ?? "http://127.0.0.1:8000";

const nextConfig: NextConfig = {
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${API}/:path*` }];
  },
};

export default nextConfig;
