/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        obsidian: "#050505",
        hud: "rgba(12, 12, 14, 0.72)",
        platinum: "#FFFFFF",
        emeraldSig: "#10B981",
        amberSig: "#F59E0B",
        crimsonSig: "#F43F5E",
        intlOrange: "#FF4D00"
      },
      fontFamily: {
        sans: ["Inter", "-apple-system", "BlinkMacSystemFont", "sans-serif"],
        mono: ["JetBrains Mono", "Consolas", "monospace"]
      }
    }
  },
  plugins: []
};
