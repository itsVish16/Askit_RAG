import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./app/**/*.{ts,tsx}",
    "./components/**/*.{ts,tsx}",
    "./lib/**/*.{ts,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        obsidian: {
          950: "#070709",
          900: "#0B0B0E",
          850: "#101014",
          800: "#15151B",
          700: "#1E1E26",
          600: "#2A2A34",
        },
        ivory: {
          50: "#FAF8F4",
          100: "#F4F1EA",
          200: "#E4DFD4",
          300: "#B8B2A6",
          400: "#8B8579",
          500: "#635E54",
        },
        champagne: {
          300: "#EDD7A7",
          400: "#DFC082",
          500: "#CFA962",
          600: "#B38B45",
        },
      },
      fontFamily: {
        sans: ["var(--font-inter)", "system-ui", "sans-serif"],
        serif: ["var(--font-instrument-serif)", "Georgia", "serif"],
        mono: ["var(--font-jetbrains-mono)", "ui-monospace", "monospace"],
      },
      backgroundImage: {
        "gold-radial":
          "radial-gradient(600px circle at var(--x, 50%) var(--y, 20%), rgba(207, 169, 98, 0.14), transparent 70%)",
        "hero-glow":
          "radial-gradient(ellipse 80% 50% at 50% -10%, rgba(207, 169, 98, 0.18), rgba(207, 169, 98, 0.03) 55%, transparent 75%)",
      },
      boxShadow: {
        luxe: "0 24px 80px -24px rgba(0, 0, 0, 0.85), 0 0 0 1px rgba(255, 255, 255, 0.07)",
        glow: "0 0 36px -8px rgba(207, 169, 98, 0.35)",
      },
      keyframes: {
        "fade-up": {
          "0%": { opacity: "0", transform: "translateY(14px)" },
          "100%": { opacity: "1", transform: "translateY(0)" },
        },
        shimmer: {
          "0%": { backgroundPosition: "-200% 0" },
          "100%": { backgroundPosition: "200% 0" },
        },
      },
      animation: {
        "fade-up": "fade-up 0.6s cubic-bezier(0.22, 1, 0.36, 1) both",
        shimmer: "shimmer 2.8s linear infinite",
      },
    },
  },
  plugins: [],
};

export default config;
