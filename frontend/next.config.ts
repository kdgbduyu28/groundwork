import type { NextConfig } from "next";

// A fully static export: the page talks to the FastAPI backend from the
// browser, so the frontend deploys to any static host (Cloudflare Pages, etc.).
const nextConfig: NextConfig = {
  output: "export",
  reactStrictMode: true,
};

export default nextConfig;
