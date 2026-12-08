import { useEffect, useMemo, useState } from 'react';
import { getModelsOverview, type ModelCard, type ModelsOverview } from '../api/safwa';

const VERDICT: Record<string, { label: string; cls: string }> = {
  better: { label: 'Beats baseline', cls: 'bg-[#1a1714] text-white' },
  worse: { label: 'Baseline wins', cls: 'border border-[#b91c1c] text-[#b91c1c]' },
  'no baseline': { label: 'No baseline', cls: 'border text-stone-500 hairline' },
  done: { label: 'Data step', cls: 'border text-stone-500 hairline' },
};

/** Every model behind the console: what it was trained on, how it was tested and how it
 *  scores against a simple baseline. Numbers come from the saved artifacts in ml/. */
export function AdminModels() {
  const [d, setD] = useState<ModelsOverview | null>(null);
  const [loaded, setLoaded] = useState(false);

  useEffect(() => {
    let active = true;
    getModelsOverview().then((r) => {
      if (!active) return;
      setD(r);
      setLoaded(true);
    });
    return () => {
      active = false;
    };
  }, []);

  const groups = useMemo(() => {
    const out = new Map<string, ModelCard[]>();
    for (const c of d?.cards ?? []) out.set(c.group, [...(out.get(c.group) ?? []), c]);
    return [...out.entries()];
  }, [d]);

  return (
    <div>
      <p className="eyebrow text-stone-500">Machine learning</p>
      <h1 className="display mt-2 text-4xl text-[#1a1714]">Models</h1>
      <p className="mt-2 max-w-2xl text-sm text-stone-600">
        Every model behind this console, with the data it learned from, how it was tested and how it scores against a
        simple baseline on data it never saw.
      </p>

      {!loaded && <div className="mt-8 h-64 animate-pulse bg-[#f5f5f5]" />}
      {loaded && !d && (
        <div className="mt-8 border border-dashed bg-[#f5f5f5] p-5 text-sm text-stone-600 hairline">
          The model service is not reachable. Start the backend and reload.
        </div>
      )}

      {d && (
        <>
          <div className="mt-8 grid grid-cols-1 gap-4 sm:grid-cols-3">
            <Stat label="Models" value={String(d.summary.models)} note="plus the H&M cleaning step" />
            <Stat label="Compared with a baseline" value={String(d.summary.compared_with_baseline)} note="on held-out or later data" />
            <Stat
              label="Beat their baseline"
              value={`${d.summary.beat_baseline} / ${d.summary.compared_with_baseline}`}
              note="on the headline metric"
            />
          </div>
          <p className="mt-3 text-[0.7rem] text-stone-500">{d.note}</p>

          {groups.map(([group, cards]) => (
            <section key={group} className="mt-10">
              <p className="text-sm font-semibold uppercase tracking-[0.12em] text-[#1a1714]">{group}</p>
              <div className="mt-4 grid gap-4 xl:grid-cols-2">
                {cards.map((c) => (
                  <Card key={c.id} c={c} />
                ))}
              </div>
            </section>
          ))}
        </>
      )}
    </div>
  );
}

function Card({ c }: { c: ModelCard }) {
  if (c.status !== 'trained') {
    return (
      <article className="border border-dashed bg-[#f5f5f5] p-5 text-xs text-stone-500 hairline">
        <p className="text-sm font-semibold text-[#1a1714]">{c.name} · not trained</p>
        Run <span className="font-mono">{c.script}</span>.
      </article>
    );
  }
  const v = VERDICT[c.verdict ?? ''] ?? VERDICT['no baseline'];
  return (
    <article className="flex flex-col border bg-white p-5 hairline">
      <div className="flex items-start justify-between gap-3">
        <div>
          <h2 className="text-base font-semibold text-[#1a1714]">{c.name}</h2>
          <p className="mt-0.5 text-xs text-stone-500">{c.task}</p>
        </div>
        <span className={`shrink-0 px-2 py-0.5 text-[0.62rem] font-medium uppercase tracking-wide ${v.cls}`}>{v.label}</span>
      </div>

      <div className="mt-4 grid grid-cols-2 gap-3 border-y py-3 hairline">
        <div>
          <p className="text-[0.65rem] uppercase tracking-wide text-stone-500">{c.metric}</p>
          <p className="display mt-1 text-2xl text-[#1a1714]">{c.score}</p>
        </div>
        <div>
          <p className="text-[0.65rem] uppercase tracking-wide text-stone-500">{c.baseline ?? 'Baseline'}</p>
          <p className="display mt-1 text-2xl text-stone-400">{c.baseline_score ?? '—'}</p>
        </div>
      </div>

      <dl className="mt-3 grid grid-cols-[6.5rem_1fr] gap-x-3 gap-y-1.5 text-xs">
        <dt className="text-stone-500">Method</dt>
        <dd className="text-[#1a1714]">{c.algorithm}</dd>
        <dt className="text-stone-500">Data</dt>
        <dd className="text-[#1a1714]">{c.dataset}</dd>
        <dt className="text-stone-500">Split</dt>
        <dd className="text-[#1a1714]">{c.split}</dd>
        <dt className="text-stone-500">Used in</dt>
        <dd className="text-[#1a1714]">{c.used_in}</dd>
      </dl>

      {c.notes && c.notes.length > 0 && (
        <ul className="mt-3 list-disc space-y-0.5 pl-4 text-xs text-stone-600">
          {c.notes.map((n) => (
            <li key={n}>{n}</li>
          ))}
        </ul>
      )}

      <div className="mt-auto pt-4 text-[0.68rem] text-stone-500">
        <p>
          Report <span className="font-mono text-[#1a1714]">{c.report}</span>
        </p>
        <p>
          Script <span className="font-mono text-[#1a1714]">{c.script}</span>
          {c.trained_at && <> · trained {c.trained_at.slice(0, 10)}</>}
        </p>
      </div>
    </article>
  );
}

function Stat({ label, value, note }: { label: string; value: string; note: string }) {
  return (
    <div className="border bg-white p-4 hairline">
      <p className="eyebrow text-stone-500">{label}</p>
      <p className="display mt-2 text-3xl text-[#1a1714]">{value}</p>
      <p className="mt-1 text-[0.68rem] text-stone-500">{note}</p>
    </div>
  );
}
