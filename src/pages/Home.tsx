import { useEffect, useMemo, useRef, useState } from 'react';
import { ArrowRight, Pause, Play } from 'lucide-react';
import parkaImage from '../assets/images/graphite_parka_model_1796152971487.jpg';
import navyImage from '../assets/images/navy_shell_model_1796152970217.jpg';
import { getAllProducts, PRODUCTS, type Product } from '../data/products';
import { CATALOG_EVENT } from '../lib/customProducts';
import { Link } from '../lib/router';
import { ProductCard } from '../components/ProductCard';
import { ServiceStrip } from '../components/ServiceStrip';

// Free stock footage (Pexels / Mixkit licences — free for commercial use, no
// attribution required). Each slide has a local poster image so the hero still
// looks right offline or for visitors who prefer reduced motion.
const PX = (id: number, w = 1600) =>
  `https://images.pexels.com/photos/${id}/pexels-photo-${id}.jpeg?auto=compress&cs=tinysrgb&w=${w}`;

const HERO_SLIDES = [
  {
    video: 'https://videos.pexels.com/video-files/3206297/3206297-hd_1920_1080_25fps.mp4',
    poster: navyImage,
    eyebrow: 'Menswear FW 2026',
    title: 'The City Coat Edit',
    cta: { label: 'Shop Men', to: '/shop/men' },
  },
  {
    video: 'https://videos.pexels.com/video-files/6847106/6847106-hd_1920_1080_24fps.mp4',
    poster: parkaImage,
    eyebrow: 'New In',
    title: 'Outerwear, Reworked',
    cta: { label: 'Shop Outerwear', to: '/shop/outerwear' },
  },
];
const EDITORIAL_VIDEO = 'https://videos.pexels.com/video-files/7956993/7956993-hd_1080_1920_30fps.mp4';
const EDITORIAL_POSTER = PX(9811066);

const prefersReducedMotion = () =>
  typeof window !== 'undefined' && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

/** Re-read the catalogue when admin adds/edits products. */
// Menswear leads every section (as on Outfitters' men landing); womenswear follows.
const menFirst = (): Product[] => {
  const all = getAllProducts();
  return [...all.filter((p) => p.gender === 'Men'), ...all.filter((p) => p.gender !== 'Men')];
};

function useCatalog(): Product[] {
  const [items, setItems] = useState(menFirst);
  useEffect(() => {
    const refresh = () => setItems(menFirst());
    window.addEventListener(CATALOG_EVENT, refresh);
    window.addEventListener('storage', refresh);
    return () => {
      window.removeEventListener(CATALOG_EVENT, refresh);
      window.removeEventListener('storage', refresh);
    };
  }, []);
  return items;
}

const firstImage = (list: Product[]) => list.find((p) => p.images.length > 0)?.images[0];

export function Home() {
  const all = useCatalog();

  return (
    <div className="bg-white">
      <HeroVideo />
      <CategoryTiles all={all} />
      <CategoriesInFocus all={all} />
      <EditorialVideo />
      <NewDrop all={all} />
      <ShopTheMood />
      <MustHaves all={all} />
      <ServiceStrip />
    </div>
  );
}

/* ------------------------------- Hero video ------------------------------ */

function HeroVideo() {
  const [index, setIndex] = useState(0);
  const [playing, setPlaying] = useState(() => !prefersReducedMotion());
  const videos = useRef<(HTMLVideoElement | null)[]>([]);

  // Auto-advance slides while playing.
  useEffect(() => {
    if (!playing) return;
    const t = window.setTimeout(() => setIndex((i) => (i + 1) % HERO_SLIDES.length), 9000);
    return () => window.clearTimeout(t);
  }, [index, playing]);

  // Only the visible slide's video plays.
  useEffect(() => {
    videos.current.forEach((v, i) => {
      if (!v) return;
      if (i === index && playing) void v.play().catch(() => undefined);
      else v.pause();
    });
  }, [index, playing]);

  return (
    <section
      aria-roledescription="carousel"
      aria-label="SAFWA campaign"
      className="relative -mt-16 h-[100svh] min-h-[560px] overflow-hidden bg-[#1a1714]"
    >
      {HERO_SLIDES.map((s, i) => (
        <div
          key={s.title}
          aria-hidden={i !== index}
          inert={i !== index}
          className={`absolute inset-0 transition-opacity duration-1000 ${i === index ? 'opacity-100' : 'opacity-0'}`}
        >
          <video
            ref={(el) => {
              videos.current[i] = el;
            }}
            src={s.video}
            poster={s.poster}
            muted
            loop
            playsInline
            preload={i === 0 ? 'auto' : 'metadata'}
            className="h-full w-full object-cover"
          />
          <div className="absolute inset-0 bg-gradient-to-b from-black/35 via-black/10 to-black/45" />
          <div className="absolute inset-0 flex flex-col items-center justify-center px-6 text-center text-white">
            <p className="text-[0.72rem] font-medium uppercase tracking-[0.3em] text-white/85">{s.eyebrow}</p>
            <h1 className="mt-4 max-w-4xl text-5xl font-medium leading-[1.02] tracking-tight sm:text-7xl lg:text-8xl">
              {s.title}
            </h1>
            <Link
              to={s.cta.to}
              className="mt-9 inline-flex items-center gap-2 border-b border-white pb-1 text-sm font-medium uppercase tracking-[0.16em] transition-opacity hover:opacity-80"
            >
              {s.cta.label} <ArrowRight className="h-4 w-4" />
            </Link>
          </div>
        </div>
      ))}

      {/* Slide controls */}
      <div className="absolute inset-x-0 bottom-8 flex items-center justify-center gap-3">
        {HERO_SLIDES.map((s, i) => (
          <button
            key={s.title}
            type="button"
            aria-label={`Show slide ${i + 1} of ${HERO_SLIDES.length}`}
            aria-current={i === index}
            onClick={() => setIndex(i)}
            className="flex h-6 items-center"
          >
            <span
              className={`block h-[2px] rounded-full transition-all duration-500 ${
                i === index ? 'w-10 bg-white' : 'w-5 bg-white/45 hover:bg-white/75'
              }`}
            />
          </button>
        ))}
        <button
          type="button"
          onClick={() => setPlaying((p) => !p)}
          aria-label={playing ? 'Pause video' : 'Play video'}
          className="ml-3 flex h-8 w-8 items-center justify-center rounded-full border border-white/50 text-white hover:bg-white/15"
        >
          {playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
        </button>
      </div>
    </section>
  );
}

/* ----------------------------- Category tiles ---------------------------- */

const TILE_CATEGORIES = ['Outerwear', 'Sweatshirts', 'Sweaters', 'Shirts', 'Polos', 'T-Shirts', 'Jeans', 'Trousers', 'Footwear', 'Accessories'];

function CategoryTiles({ all }: { all: Product[] }) {
  const tiles = TILE_CATEGORIES.map((c) => ({
    category: c,
    image: firstImage(all.filter((p) => p.category === c)),
  })).filter((t) => t.image);

  return (
    <section aria-label="Shop by category" className="py-3">
      <div className="no-scrollbar flex snap-x gap-1.5 overflow-x-auto px-1.5">
        {tiles.map((t) => (
          <Link
            key={t.category}
            to={`/shop/${t.category.toLowerCase()}`}
            className="group relative aspect-[4/5] w-[42vw] shrink-0 snap-start overflow-hidden bg-[#eee] sm:w-[28vw] lg:w-[calc((100vw-3rem)/10)] lg:min-w-[150px]"
          >
            <img
              src={t.image}
              alt=""
              loading="lazy"
              className="h-full w-full object-cover transition-transform duration-700 group-hover:scale-105"
            />
            <span className="absolute inset-0 bg-black/25 transition-colors group-hover:bg-black/35" />
            <span className="absolute inset-0 flex items-center justify-center px-2 text-center text-[0.8rem] font-semibold uppercase tracking-[0.14em] text-white">
              {t.category}
            </span>
          </Link>
        ))}
      </div>
    </section>
  );
}

/* --------------------------- Categories in focus ------------------------- */

const FOCUS_TABS: { label: string; match: (p: Product) => boolean }[] = [
  { label: 'Outerwear', match: (p) => p.category === 'Outerwear' && p.gender === 'Men' },
  { label: 'Sweatshirts & Hoodies', match: (p) => p.category === 'Sweatshirts' && p.gender === 'Men' },
  { label: 'Sweaters', match: (p) => p.category === 'Sweaters' && p.gender === 'Men' },
  { label: 'Jeans', match: (p) => p.category === 'Jeans' },
  { label: 'Women', match: (p) => p.gender === 'Women' && ['Outerwear', 'Sweaters', 'Dresses'].includes(p.category) },
];

function CategoriesInFocus({ all }: { all: Product[] }) {
  const tabs = FOCUS_TABS.map((t) => ({ ...t, items: all.filter(t.match) })).filter((t) => t.items.length > 0);
  const [active, setActive] = useState(0);
  const tab = tabs[Math.min(active, tabs.length - 1)];
  if (!tab) return null;
  // Feature shot: the second (on-model) photo of the tab's lead product.
  const feature = tab.items[0]?.images[1] ?? firstImage(tab.items);

  return (
    <section className="mx-auto grid max-w-[1600px] grid-cols-1 gap-8 px-4 py-14 sm:px-6 lg:grid-cols-[minmax(0,5fr)_minmax(0,9fr)] lg:px-10">
      <div className="relative hidden aspect-[4/5] overflow-hidden bg-[#eee] lg:block">
        {feature && (
          <img key={feature} src={feature} alt="" className="rise h-full w-full object-cover" />
        )}
      </div>
      <div className="min-w-0">
        <h2 className="text-3xl font-medium tracking-tight text-[#1a1714] sm:text-4xl">Categories in Focus</h2>
        <div role="tablist" aria-label="Categories" className="mt-5 flex flex-col items-start gap-1.5">
          {tabs.map((t, i) => (
            <button
              key={t.label}
              role="tab"
              type="button"
              aria-selected={i === active}
              onClick={() => setActive(i)}
              className={`text-lg transition-colors ${
                i === active
                  ? 'font-semibold text-[#1a1714] underline decoration-2 underline-offset-[6px]'
                  : 'text-stone-500 hover:text-[#1a1714]'
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>
        <ProductRail key={tab.label} items={tab.items} className="mt-8" />
      </div>
    </section>
  );
}

/* ------------------------------ Product rail ----------------------------- */

function ProductRail({ items, className = '' }: { items: Product[]; className?: string }) {
  return (
    <div className={`no-scrollbar -mx-4 flex snap-x gap-3 overflow-x-auto px-4 pb-2 sm:-mx-0 sm:px-0 ${className}`}>
      {items.map((p) => (
        <div key={p.id} className="rise w-[46vw] shrink-0 snap-start sm:w-[30vw] lg:w-[15.5rem]">
          <ProductCard product={p} compact />
        </div>
      ))}
    </div>
  );
}

/* ---------------------------- Editorial video ---------------------------- */

function EditorialVideo() {
  const reduced = prefersReducedMotion();
  return (
    <section className="relative overflow-hidden bg-[#1a1714] text-white">
      <video
        src={EDITORIAL_VIDEO}
        poster={EDITORIAL_POSTER}
        autoPlay={!reduced}
        muted
        loop
        playsInline
        preload="metadata"
        className="absolute inset-0 h-full w-full object-cover opacity-70"
      />
      <div className="absolute inset-0 bg-gradient-to-r from-black/75 via-black/45 to-black/10" />
      <div className="relative mx-auto max-w-[1600px] px-4 py-24 sm:px-6 lg:px-10 lg:py-32">
        <p className="text-[0.72rem] font-medium uppercase tracking-[0.3em] text-[#e5e5e5]">
          Intelligence, quietly built in
        </p>
        <h2 className="mt-4 max-w-xl text-4xl font-medium leading-[1.05] tracking-tight sm:text-6xl">
          The fitting room, reimagined.
        </h2>
        <p className="mt-5 max-w-md text-sm leading-relaxed text-white/80">
          Every SAFWA piece is backed by a from-scratch ML engine — size &amp; fit, colour and outfit
          matching, and demand intelligence — so the store only recommends what truly fits and is in
          stock.
        </p>
        <div className="mt-9 grid max-w-xl gap-2.5 sm:grid-cols-3">
          <AiLink to="/try-virtually" title="Try Virtually" />
          <AiLink to="/shop/new" title="AI Size Advisor" />
          <AiLink to={`/product/${PRODUCTS[0]?.id ?? ''}`} title="Colour Match" />
        </div>
      </div>
    </section>
  );
}

function AiLink({ to, title }: { to: string; title: string }) {
  return (
    <Link
      to={to}
      className="group flex items-center justify-between gap-2 border border-white/30 bg-white/10 px-4 py-3 text-sm font-medium backdrop-blur transition-colors hover:bg-white hover:text-[#1a1714]"
    >
      <span>{title}</span>
      <ArrowRight className="h-4 w-4 transition-transform group-hover:translate-x-0.5" />
    </Link>
  );
}

/* -------------------------------- New drop ------------------------------- */

function NewDrop({ all }: { all: Product[] }) {
  // 12 pieces divides evenly into 2, 3 and 4 columns — no orphan cards.
  const fresh = all.filter((p) => p.isNew && p.gender === 'Men');
  const list = [...fresh, ...all.filter((p) => !fresh.includes(p))].slice(0, 12);
  return (
    <section className="py-14">
      <SectionHead title="New Drop" sub="Fresh pieces, just landed." to="/shop/new" />
      <div className="mt-8 grid grid-cols-2 gap-x-1.5 gap-y-8 px-1.5 md:grid-cols-3 lg:grid-cols-4">
        {list.map((p) => (
          <ProductCard key={p.id} product={p} compact />
        ))}
      </div>
    </section>
  );
}

function SectionHead({ title, sub, to }: { title: string; sub?: string; to?: string }) {
  return (
    <div className="mx-auto max-w-[1600px] px-4 sm:px-6 lg:px-10">
      <h2 className="text-3xl font-medium tracking-tight text-[#1a1714] sm:text-4xl">{title}</h2>
      {sub && <p className="mt-2 text-sm text-stone-600">{sub}</p>}
      {to && (
        <Link
          to={to}
          className="mt-4 inline-flex items-center gap-2 text-sm font-semibold text-[#1a1714] hover:opacity-70"
        >
          View All <ArrowRight className="h-4 w-4" />
        </Link>
      )}
    </div>
  );
}

/* ------------------------------ Shop the mood ---------------------------- */

const moodImage = (category: string) => {
  const p = PRODUCTS.find((x) => x.category === category && x.gender === 'Men');
  return p?.images[1] ?? p?.images[0] ?? '';
};
const MOODS = [
  { label: 'Fall Basics', to: '/shop/shirts', image: moodImage('Shirts') },
  { label: 'Knit Stories', to: '/shop/sweaters', image: moodImage('Sweaters') },
];

function ShopTheMood() {
  return (
    <section className="pb-14">
      <div className="mx-auto max-w-[1600px] px-4 sm:px-6 lg:px-10">
        <h2 className="text-3xl font-medium tracking-tight text-[#1a1714] sm:text-4xl">Shop The Mood</h2>
      </div>
      <div className="mt-8 grid grid-cols-1 gap-1.5 px-1.5 sm:grid-cols-2">
        {MOODS.map((m) => (
          <Link key={m.label} to={m.to} className="group relative aspect-[4/3] overflow-hidden bg-[#eee]">
            <img
              src={m.image}
              alt=""
              loading="lazy"
              className="h-full w-full object-cover object-[50%_25%] transition-transform duration-[1200ms] group-hover:scale-105"
            />
            <span className="absolute inset-0 bg-black/20 transition-colors group-hover:bg-black/30" />
            <span className="absolute inset-0 flex flex-col items-center justify-center gap-3 text-white">
              <span className="text-3xl font-medium tracking-tight sm:text-4xl">{m.label}</span>
              <span className="border-b border-white pb-0.5 text-xs font-medium uppercase tracking-[0.18em] opacity-0 transition-opacity group-hover:opacity-100">
                Discover
              </span>
            </span>
          </Link>
        ))}
      </div>
    </section>
  );
}

/* -------------------------------- Must-haves ----------------------------- */

const MUST_TABS: { label: string; match: (p: Product) => boolean }[] = [
  { label: 'Men', match: (p) => p.gender === 'Men' || p.gender === 'Unisex' },
  { label: 'Women', match: (p) => p.gender === 'Women' || p.gender === 'Unisex' },
  { label: 'Footwear', match: (p) => p.category === 'Footwear' },
  { label: 'Accessories', match: (p) => p.category === 'Accessories' },
];

function MustHaves({ all }: { all: Product[] }) {
  const [active, setActive] = useState(0);
  // Best sellers by units sold — the same signal the demand dashboard uses.
  const items = useMemo(
    () => all.filter(MUST_TABS[active].match).sort((a, b) => b.unitsSold - a.unitsSold).slice(0, 12),
    [all, active],
  );
  return (
    <section className="border-t py-14 hairline">
      <div className="mx-auto max-w-[1600px] px-4 sm:px-6 lg:px-10">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <h2 className="text-3xl font-medium tracking-tight text-[#1a1714] sm:text-4xl">Must-Haves</h2>
            <p className="mt-2 text-sm text-stone-600">Our best sellers this season.</p>
          </div>
          <div role="tablist" aria-label="Must-haves" className="flex gap-1 rounded-full bg-[#f1f1f1] p-1">
            {MUST_TABS.map((t, i) => (
              <button
                key={t.label}
                role="tab"
                type="button"
                aria-selected={i === active}
                onClick={() => setActive(i)}
                className={`rounded-full px-4 py-1.5 text-xs font-semibold uppercase tracking-[0.1em] ${
                  i === active ? 'bg-[#1a1714] text-white' : 'text-stone-600 hover:text-[#1a1714]'
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>
        </div>
        <ProductRail key={active} items={items} className="mt-8" />
      </div>
    </section>
  );
}
