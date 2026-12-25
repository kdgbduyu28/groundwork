import type { Metadata, Viewport } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Groundwork",
  description:
    "A self-correcting, citation-verified RAG agent over the LangGraph docs — built with LangGraph.",
};

export const viewport: Viewport = {
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#fafaf9" },
    { media: "(prefers-color-scheme: dark)", color: "#0c0a09" },
  ],
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <head>
        {/* A second lock on the door `lib/links.ts` closes: an image is the one
            thing in an answer that could send data out without a click. */}
        <meta
          httpEquiv="Content-Security-Policy"
          content="img-src 'self' data:; object-src 'none'; base-uri 'none'"
        />
      </head>
      <body>{children}</body>
    </html>
  );
}
