/** @type {import('tailwindcss').Config} */
export default {
  darkMode: 'class',
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        cyber: {
          light: '#ffffff',
          dark: '#000000',
          surface: '#f8fafc',
          obsidian: '#09090b',
        }
      },
      fontFamily: {
        sans: ['Inter', 'sans-serif'],
        hud: ['Chakra Petch', 'sans-serif'],
        mono: ['JetBrains Mono', 'monospace'],
      }
    },
  },
  plugins: [],
}
