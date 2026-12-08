// SAFWA logo: the name itself, set in the brand serif (Cormorant Garamond, via the
// .display class in index.css). It takes the colour of the text around it (white on the
// hero and dark surfaces, ink elsewhere). Static copies for documents: public/brand/*.svg.

export function Logo({ className = 'text-2xl' }: { className?: string }) {
  return <span className={`display inline-block select-none leading-none ${className}`}>SAFWA</span>;
}
