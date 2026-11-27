import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./app/**/*.{ts,tsx}", "./components/**/*.{ts,tsx}", "./lib/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        ink: { 950: "#070A0E", 900: "#0B1016", 850: "#0F151D", 800: "#131B25", 700: "#1B2532", 600: "#263343", 500: "#3A4A5E" },
        fg: { DEFAULT: "#E6EDF3", muted: "#93A4B8", dim: "#63758A" },
        accent: { DEFAULT: "#2DD4BF", soft: "#14B8A6", glow: "#5EEAD4" },
        cancer: "#FF7A66",
        benign: "#3DDC97",
        defer: "#F7C04A",
        ood: "#C08BFF",
      },
      fontFamily: {
        sans: ["Inter", "ui-sans-serif", "system-ui", "Segoe UI", "sans-serif"],
        mono: ["JetBrains Mono", "ui-monospace", "Consolas", "monospace"],
      },
      boxShadow: {
        panel: "0 1px 0 0 rgba(255,255,255,0.03) inset, 0 8px 30px -12px rgba(0,0,0,0.6)",
        glow: "0 0 0 1px rgba(45,212,191,0.35), 0 0 24px -6px rgba(45,212,191,0.45)",
      },
      keyframes: {
        shimmer: { "100%": { transform: "translateX(100%)" } },
      },
      animation: { shimmer: "shimmer 1.6s infinite" },
    },
  },
  plugins: [],
};
export default config;
