/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      // The browser takes each letter from the first font that has it: Latin from Inter, Arabic from Noto
      fontFamily: {
        app: ['Inter', '"Noto Sans Arabic"', 'sans-serif'],
      },
      colors: {
        // The app's palette (see the CSS variables of the navigation bar)
        navy: { DEFAULT: '#1C2B4A', light: '#253560' },
        brand: '#C8102E',
        cream: '#FAF9F7',
        surface: '#F5F4F1',
        line: '#E8E5DF',
        ink: '#1A1916',
        muted: '#6A6865',
        soft: '#8A8884',
        primary: {
          50: '#f0f9ff',
          100: '#e0f2fe',
          200: '#bae6fd',
          300: '#7dd3fc',
          400: '#38bdf8',
          500: '#0ea5e9',
          600: '#0284c7',
          700: '#0369a1',
          800: '#075985',
          900: '#0c4a6e',
        },
        secondary: {
          50: '#f5f3ff',
          100: '#ede9fe',
          200: '#ddd6fe',
          300: '#c4b5fd',
          400: '#a78bfa',
          500: '#8b5cf6',
          600: '#7c3aed',
          700: '#6d28d9',
          800: '#5b21b6',
          900: '#4c1d95',
        },
      },
    },
  },
  plugins: [],
}