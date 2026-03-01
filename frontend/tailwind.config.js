/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      fontFamily: {
        sans: ['Inter', 'system-ui', 'sans-serif'],
      },
      colors: {
        brand: {
          purple: '#7c3aed',
          'purple-light': '#a78bfa',
          teal: '#06b6d4',
          'teal-light': '#67e8f9',
        },
      },
      backgroundImage: {
        'gradient-brand':
          'linear-gradient(135deg, #7c3aed 0%, #a78bfa 35%, #38bdf8 70%, #06b6d4 100%)',
      },
      boxShadow: {
        card: '0 8px 32px rgba(0,0,0,0.18)',
        'card-hover': '0 16px 48px rgba(0,0,0,0.28)',
      },
      animation: {
        'count-up': 'countUp 1.4s ease-out forwards',
        'fade-in-up': 'fadeInUp 0.6s ease-out forwards',
        pulse: 'pulse 2s cubic-bezier(0.4,0,0.6,1) infinite',
      },
      keyframes: {
        fadeInUp: {
          '0%': { opacity: 0, transform: 'translateY(24px)' },
          '100%': { opacity: 1, transform: 'translateY(0)' },
        },
      },
    },
  },
  plugins: [],
}
