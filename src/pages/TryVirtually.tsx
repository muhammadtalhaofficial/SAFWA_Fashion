import { useEffect, useMemo, useRef, useState } from 'react';
import { Check, ImageUp, User, X } from 'lucide-react';
import modelA from '../assets/images/stone_anorak_model_1796152969672.jpg';
import modelB from '../assets/images/navy_shell_model_1796152970217.jpg';
import modelC from '../assets/images/sky_rain_shell_model_1796152971475.jpg';
import modelD from '../assets/images/graphite_parka_model_1796152971487.jpg';
import { PRODUCTS, getProduct, SIZES, type Product, type Size } from '../data/products';
import { useCart } from '../lib/cart';
import { money } from '../lib/format';
import { ProductMedia } from '../components/ProductMedia';
import { SizeAdvisorModal } from '../components/SizeAdvisorModal';
import { tryOn, type TryOnResult } from '../api/safwa';

const PRESET_MODELS = [
  { id: 'model-a', label: 'Model A', src: modelA },
  { id: 'model-b', label: 'Model B', src: modelB },
  { id: 'model-c', label: 'Model C', src: modelC },
  { id: 'model-d', label: 'Model D', src: modelD },
];

type SubjectType = 'model' | 'upload';

export function TryVirtually() {
  const initialProduct = useMemo(() => {
    try {
      const saved = sessionStorage.getItem('safwa.tryon.product');
      if (saved) return getProduct(saved) ?? PRODUCTS[0];
    } catch {
      /* ignore */
    }
    return PRODUCTS[0];
  }, []);

  const [product, setProduct] = useState<Product>(initialProduct);
  const [subjectType, setSubjectType] = useState<SubjectType>('model');
  const [modelId, setModelId] = useState(PRESET_MODELS[0].id);
  const [upload, setUpload] = useState<string | null>(null);
  const [color, setColor] = useState(initialProduct.colors[0]?.name ?? '');
  const [size, setSize] = useState<Size>('M');
  const [advisorOpen, setAdvisorOpen] = useState(false);
  const [result, setResult] = useState<TryOnResult | null>(null);
  const [loading, setLoading] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);

  const { add } = useCart();

  useEffect(() => {
    setColor(product.colors[0]?.name ?? '');
    setResult(null);
  }, [product]);

  const subjectImage =
    subjectType === 'upload'
      ? upload
      : PRESET_MODELS.find((m) => m.id === modelId)?.src ?? null;

  const handleFile = (file: File | undefined) => {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => setUpload(reader.result as string);
    reader.readAsDataURL(file);
    setSubjectType('upload');
  };

  const runTryOn = async () => {
    setLoading(true);
    setResult(null);
    const res = await tryOn({
      productId: product.id,
      colorName: color,
      size,
      subjectType,
      subjectRef: subjectType === 'upload' ? 'shopper-upload' : modelId,
    });
    setResult(res);
    setLoading(false);
  };

  const canRun = Boolean(subjectImage);

  return (
    <div className="rise mx-auto max-w-[1440px] px-4 py-10 sm:px-6 lg:px-10">
      {/* Heading */}
      <div className="flex items-center gap-2 text-[#1a1714]">
        <span className="eyebrow">Virtual Try-On · Phase 2 preview</span>
      </div>
      <h1 className="display mt-3 text-4xl text-[#1a1714] sm:text-5xl">Try Virtually</h1>
      <p className="mt-2 max-w-xl text-sm text-stone-500">
        Pick a model or upload your photo, choose a piece, colour and size, then preview the look.
        The try-on canvas is wired to render a real composite the moment the Phase 2 vision model is
        connected to the FastAPI boundary.
      </p>

      <div className="mt-9 grid grid-cols-1 gap-8 lg:grid-cols-[minmax(0,420px)_1fr]">
        {/* Config panel */}
        <div className="space-y-8">
          {/* Step 1 — subject */}
          <Step n={1} title="Who's trying it on">
            <div className="mb-4 flex gap-2">
              <Toggle active={subjectType === 'model'} onClick={() => setSubjectType('model')} icon={<User className="h-4 w-4" />}>
                Use a model
              </Toggle>
              <Toggle active={subjectType === 'upload'} onClick={() => setSubjectType('upload')} icon={<ImageUp className="h-4 w-4" />}>
                Upload photo
              </Toggle>
            </div>

            {subjectType === 'model' ? (
              <div className="grid grid-cols-4 gap-2">
                {PRESET_MODELS.map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => setModelId(m.id)}
                    className={`relative aspect-[3/4] overflow-hidden border transition-all hairline ${
                      modelId === m.id ? 'ring-2 ring-[#1a1714]' : 'opacity-80 hover:opacity-100'
                    }`}
                  >
                    <img src={m.src} alt={m.label} className="h-full w-full object-cover" />
                    {modelId === m.id && (
                      <span className="absolute right-1 top-1 flex h-4 w-4 items-center justify-center rounded-full bg-[#1a1714] text-[#ffffff]">
                        <Check className="h-2.5 w-2.5" />
                      </span>
                    )}
                  </button>
                ))}
              </div>
            ) : (
              <div>
                <input
                  ref={fileRef}
                  type="file"
                  accept="image/*"
                  className="hidden"
                  onChange={(e) => handleFile(e.target.files?.[0])}
                />
                {upload ? (
                  <div className="relative aspect-[3/4] w-32 overflow-hidden border hairline">
                    <img src={upload} alt="Your upload" className="h-full w-full object-cover" />
                    <button
                      type="button"
                      aria-label="Remove upload"
                      onClick={() => setUpload(null)}
                      className="absolute right-1 top-1 flex h-5 w-5 items-center justify-center rounded-full bg-white/90 text-[#1a1714]"
                    >
                      <X className="h-3 w-3" />
                    </button>
                  </div>
                ) : (
                  <button
                    type="button"
                    onClick={() => fileRef.current?.click()}
                    className="flex w-full flex-col items-center justify-center gap-2 border border-dashed py-10 text-sm text-stone-500 transition-colors hover:border-[#1a1714] hover:text-[#1a1714] hairline"
                  >
                    <ImageUp className="h-6 w-6" strokeWidth={1.3} />
                    Click to upload a full-length photo
                    <span className="text-xs text-stone-400">Stays on your device</span>
                  </button>
                )}
              </div>
            )}
          </Step>

          {/* Step 2 — garment */}
          <Step n={2} title="Choose a piece">
            <select
              value={product.id}
              onChange={(e) => setProduct(getProduct(e.target.value) ?? PRODUCTS[0])}
              className="w-full border bg-white px-3 py-3 text-sm hairline focus:outline-none focus:ring-1 focus:ring-[#1a1714]"
            >
              {PRODUCTS.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name} — {money(p.priceUsd)}
                </option>
              ))}
            </select>

            {/* Color */}
            <div className="mt-4 flex items-center gap-2.5">
              <span className="text-xs text-stone-500">Colour</span>
              {product.colors.map((c) => (
                <button
                  key={c.name}
                  type="button"
                  aria-label={c.name}
                  onClick={() => setColor(c.name)}
                  className={`h-7 w-7 rounded-full ring-1 transition-all ${
                    color === c.name ? 'ring-2 ring-[#1a1714] ring-offset-2 ring-offset-[#ffffff]' : 'ring-black/15'
                  }`}
                  style={{ backgroundColor: c.swatch }}
                />
              ))}
            </div>
          </Step>

          {/* Step 3 — size */}
          <Step n={3} title="Pick a size">
            <div className="flex items-center justify-between">
              <div className="flex flex-wrap gap-2">
                {SIZES.map((s) => {
                  const row = product.sizeChart.find((r) => r.size === s);
                  const disabled = row ? !row.inStock : true;
                  return (
                    <button
                      key={s}
                      type="button"
                      disabled={disabled}
                      onClick={() => setSize(s)}
                      className={`h-10 min-w-11 border px-2 text-sm transition-colors hairline ${
                        size === s
                          ? 'border-[#1a1714] bg-[#1a1714] text-[#ffffff]'
                          : disabled
                            ? 'cursor-not-allowed border-dashed text-stone-300'
                            : 'bg-white text-[#1a1714] hover:border-[#1a1714]'
                      }`}
                    >
                      {s}
                    </button>
                  );
                })}
              </div>
            </div>
            <button
              type="button"
              onClick={() => setAdvisorOpen(true)}
              className="mt-3 flex items-center gap-1.5 text-xs font-medium text-[#1a1714] hover:underline"
            >
              Not sure? Find my size
            </button>
          </Step>

          <button
            type="button"
            disabled={!canRun || loading}
            onClick={runTryOn}
            className="flex w-full items-center justify-center gap-2 bg-[#1a1714] py-4 text-sm font-medium uppercase tracking-[0.12em] text-[#ffffff] transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {loading ? 'Rendering preview…' : 'Preview the try-on'}
          </button>
          {!canRun && (
            <p className="-mt-4 text-center text-xs text-stone-400">
              Pick a model or upload a photo to continue.
            </p>
          )}
        </div>

        {/* Canvas */}
        <div className="relative min-h-[520px] overflow-hidden border bg-[#f5f5f5] hairline">
          {subjectImage ? (
            <>
              <img src={subjectImage} alt="Try-on subject" className="h-full w-full object-cover" />
              <div className="absolute inset-0 bg-gradient-to-t from-[#1a1714]/40 via-transparent to-transparent" />

              {/* Garment chip */}
              <div className="absolute left-4 top-4 flex items-center gap-3 rounded-sm bg-[#ffffff]/95 p-2.5 shadow-lg backdrop-blur">
                <div className="h-16 w-14 overflow-hidden bg-[#e5e5e5]">
                  <ProductMedia product={product} />
                </div>
                <div className="pr-1">
                  <p className="text-xs font-semibold text-[#1a1714]">{product.name}</p>
                  <p className="text-[0.7rem] text-stone-500">
                    {color} · Size {size}
                  </p>
                  <p className="text-[0.7rem] text-[#1a1714] tabular-nums">{money(product.priceUsd)}</p>
                </div>
              </div>

              {/* Result overlay */}
              <div className="absolute inset-x-0 bottom-0 p-4">
                {loading ? (
                  <div className="flex items-center justify-center gap-2 rounded-sm bg-[#1a1714]/85 py-3 text-sm text-[#ffffff]">
                    <span className="h-2 w-2 animate-pulse rounded-full bg-[#1a1714]" />
                    Compositing {product.name}…
                  </div>
                ) : result ? (
                  result.status === 'rendered' && result.imageUrl ? (
                    <div className="rounded-sm bg-[#1a1714]/85 py-3 text-center text-sm text-[#ffffff]">
                      Live try-on rendered by the vision model.
                    </div>
                  ) : (
                    <div className="rounded-sm border border-dashed border-white/50 bg-[#1a1714]/80 p-4 text-[#ffffff] backdrop-blur">
                      <p className="flex items-center gap-2 text-sm font-medium">
                        <span className="h-1.5 w-1.5 rounded-full bg-[#737373]" />
                        Preview · vision model not connected
                      </p>
                      <p className="mt-1 text-xs text-stone-300">{result.message}</p>
                      <button
                        type="button"
                        onClick={() => {
                          add(product.id, size, color, 1);
                        }}
                        className="mt-3 w-full bg-[#ffffff] py-2.5 text-xs font-medium uppercase tracking-[0.12em] text-[#1a1714] transition-opacity hover:opacity-90"
                      >
                        Add this look to bag — {money(product.priceUsd)}
                      </button>
                    </div>
                  )
                ) : (
                  <div className="rounded-sm bg-[#1a1714]/70 py-2.5 text-center text-xs text-stone-200 backdrop-blur">
                    Configure your look, then press “Preview the try-on”.
                  </div>
                )}
              </div>
            </>
          ) : (
            <div className="flex h-full min-h-[520px] flex-col items-center justify-center gap-3 text-stone-400">
              <User className="h-10 w-10" strokeWidth={1} />
              <p className="text-sm">Your try-on canvas will appear here</p>
            </div>
          )}
        </div>
      </div>

      <SizeAdvisorModal
        product={product}
        open={advisorOpen}
        onClose={() => setAdvisorOpen(false)}
        onApplySize={(s) => setSize(s)}
      />
    </div>
  );
}

function Step({ n, title, children }: { n: number; title: string; children: React.ReactNode }) {
  return (
    <div>
      <div className="mb-4 flex items-center gap-3">
        <span className="flex h-7 w-7 items-center justify-center rounded-full bg-[#1a1714] text-xs font-semibold text-[#ffffff]">
          {n}
        </span>
        <h2 className="text-sm font-semibold uppercase tracking-[0.12em] text-[#1a1714]">{title}</h2>
      </div>
      <div className="pl-10">{children}</div>
    </div>
  );
}

function Toggle({
  active,
  onClick,
  icon,
  children,
}: {
  active: boolean;
  onClick: () => void;
  icon: React.ReactNode;
  children: React.ReactNode;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      className={`flex flex-1 items-center justify-center gap-2 border px-3 py-2.5 text-sm transition-colors hairline ${
        active ? 'border-[#1a1714] bg-[#1a1714] text-[#ffffff]' : 'bg-white text-[#1a1714] hover:border-[#1a1714]'
      }`}
    >
      {icon}
      {children}
    </button>
  );
}
