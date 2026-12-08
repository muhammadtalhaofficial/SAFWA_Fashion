const MESSAGES = [
  'Free shipping on all orders over $50',
  'AI Size Advisor on every product — find your fit',
  'New season pieces landing weekly',
  'Try it on virtually before you buy',
];

/** Continuously scrolling announcement bar (pauses on hover / reduced motion). */
export function Announcement() {
  const row = (hidden: boolean) => (
    <div className="flex shrink-0 items-center" aria-hidden={hidden || undefined}>
      {MESSAGES.map((m) => (
        <span key={m} className="flex items-center gap-10 pr-10">
          <span>{m}</span>
          <span className="h-1 w-1 rounded-full bg-white/40" />
        </span>
      ))}
    </div>
  );
  return (
    <div className="group relative z-50 overflow-hidden bg-[#1a1714] py-2 text-[0.72rem] font-medium tracking-wide text-white">
      <div className="marquee flex w-max group-hover:[animation-play-state:paused]">
        {row(false)}
        {row(true)}
      </div>
    </div>
  );
}
