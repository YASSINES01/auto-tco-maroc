import React, { useMemo, useState } from 'react';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Calculator, Clock, Info, ShieldCheck, TrendingDown } from 'lucide-react';
import {
  applyModelDefaults,
  extractArtifactOptions,
  formatMad,
  formatNumber,
  formatSignedMad,
} from '../lib/format';
import { predictDepreciationCurve, predictMad } from '../lib/ml/inference';
import { computeTreeShap } from '../lib/ml/treeshap';
import type { ModelArtifact, VehicleInput } from '../lib/ml/types';
import { computeTsavaMad } from '../lib/tco/calculator';

interface ValuationTabProps {
  artifact: ModelArtifact;
}

const DEFAULT_VEHICLE: VehicleInput = {
  marque: 'Volkswagen',
  modele: 'Tiguan',
  annee: 2021,
  kilometrage: 85_000,
  carburant: 'Diesel',
  boite: 'Automatique',
  puissance_fiscale: 8,
  ville: 'Casablanca',
  premiere_main: 1,
};

export const ValuationTab: React.FC<ValuationTabProps> = ({ artifact }) => {
  const options = useMemo(() => extractArtifactOptions(artifact), [artifact]);
  const [vehicle, setVehicle] = useState<VehicleInput>(DEFAULT_VEHICLE);
  const [annualKmProjection, setAnnualKmProjection] = useState<number>(20_000);

  const championMapePct =
    artifact.cv_metrics.models[artifact.cv_metrics.champion_model]?.mape_pct.mean ?? 4.55;
  const refYear = artifact.preprocessing.reference_year;

  const { predMad, shap, latencyMs, tsavaMad, depreciationCurve } = useMemo(() => {
    const t0 = performance.now();
    const predicted = predictMad(vehicle, artifact);
    const shapResult = computeTreeShap(vehicle, artifact);
    const elapsed = performance.now() - t0;

    const tsava = computeTsavaMad(vehicle.puissance_fiscale, vehicle.carburant);
    const curve = predictDepreciationCurve(vehicle, artifact, annualKmProjection, 5);

    return {
      predMad: predicted,
      shap: shapResult,
      latencyMs: elapsed,
      tsavaMad: tsava,
      depreciationCurve: curve,
    };
  }, [vehicle, artifact, annualKmProjection]);

  const negotiationLow = predMad * (1 - championMapePct / 100);
  const negotiationHigh = predMad * (1 + championMapePct / 100);
  const modelsForBrand = options.modelsByBrand[vehicle.marque] ?? [];

  const handleBrandChange = (newBrand: string) => {
    const firstModel = options.modelsByBrand[newBrand]?.[0] ?? '';
    setVehicle((prev) => applyModelDefaults(newBrand, firstModel, prev, artifact.reference_catalog));
  };

  const handleModelChange = (newModel: string) => {
    setVehicle((prev) =>
      applyModelDefaults(prev.marque, newModel, prev, artifact.reference_catalog)
    );
  };

  const shapChartData = useMemo(
    () =>
      shap.contributions.map((c) => ({
        group: c.group,
        madImpact: Math.round(c.madImpact),
        sharePct: Number(c.sharePct.toFixed(1)),
      })),
    [shap]
  );

  const curveChartData = useMemo(
    () =>
      depreciationCurve.map((pt) => ({
        label: pt.yearOffset === 0 ? 'Actuel' : `+${pt.yearOffset} an${pt.yearOffset > 1 ? 's' : ''}`,
        yearOffset: pt.yearOffset,
        predictedMad: Math.round(pt.predictedMad),
        retentionPct: Number(pt.retentionPct.toFixed(1)),
        kilometrage: pt.kilometrage,
      })),
    [depreciationCurve]
  );

  const year1Retention = curveChartData[1]?.retentionPct ?? 100;
  const year3Retention = curveChartData[3]?.retentionPct ?? 100;
  const year5Retention = curveChartData[5]?.retentionPct ?? 100;

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
      {/* Left column: Vehicle configuration */}
      <section className="lg:col-span-4 bg-white border border-slate-200 rounded-xl p-5 shadow-xs">
        <div className="flex items-center justify-between border-b border-slate-100 pb-3.5 mb-4">
          <div className="flex items-center gap-2">
            <Calculator className="w-4 h-4 text-slate-700" />
            <h2 className="text-sm font-semibold text-slate-900 uppercase tracking-wider">
              Caractéristiques Véhicule
            </h2>
          </div>
          <button
            type="button"
            onClick={() => setVehicle(DEFAULT_VEHICLE)}
            className="text-xs font-medium text-slate-500 hover:text-slate-900 transition-colors cursor-pointer"
          >
            Réinitialiser
          </button>
        </div>

        <div className="space-y-4">
          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-xs font-medium text-slate-600 mb-1">Marque</label>
              <select
                value={vehicle.marque}
                onChange={(e) => handleBrandChange(e.target.value)}
                className="w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-slate-900 focus:border-slate-900 focus:bg-white focus:outline-none"
              >
                {options.brands.map((brand) => (
                  <option key={brand} value={brand}>
                    {brand}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-600 mb-1">Modèle</label>
              <select
                value={vehicle.modele}
                onChange={(e) => handleModelChange(e.target.value)}
                className="w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-slate-900 focus:border-slate-900 focus:bg-white focus:outline-none"
              >
                {modelsForBrand.map((m) => (
                  <option key={m} value={m}>
                    {m}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-xs font-medium text-slate-600 mb-1">
                Année ({refYear - vehicle.annee} ans)
              </label>
              <select
                value={vehicle.annee}
                onChange={(e) =>
                  setVehicle((prev) => ({ ...prev, annee: Number(e.target.value) }))
                }
                className="w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm font-mono-num text-slate-900 focus:border-slate-900 focus:bg-white focus:outline-none"
              >
                {Array.from({ length: refYear - 2010 + 1 }, (_, i) => refYear - i).map((yr) => (
                  <option key={yr} value={yr}>
                    {yr}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-600 mb-1">
                Puissance fiscale (CV)
              </label>
              <select
                value={vehicle.puissance_fiscale}
                onChange={(e) =>
                  setVehicle((prev) => ({ ...prev, puissance_fiscale: Number(e.target.value) }))
                }
                className="w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm font-mono-num text-slate-900 focus:border-slate-900 focus:bg-white focus:outline-none"
              >
                {Array.from({ length: 17 }, (_, i) => i + 4).map((cv) => (
                  <option key={cv} value={cv}>
                    {cv} CV
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div>
            <div className="flex items-center justify-between mb-1">
              <label className="text-xs font-medium text-slate-600">Kilométrage</label>
              <span className="text-xs font-semibold font-mono-num text-slate-900">
                {formatNumber(vehicle.kilometrage)} km
              </span>
            </div>
            <input
              type="range"
              min={1_000}
              max={350_000}
              step={1_000}
              value={vehicle.kilometrage}
              onChange={(e) =>
                setVehicle((prev) => ({ ...prev, kilometrage: Number(e.target.value) }))
              }
              className="w-full accent-slate-900 cursor-pointer"
            />
            <div className="flex justify-between text-[11px] text-slate-400 font-mono-num mt-0.5">
              <span>1 000 km</span>
              <span>175 000 km</span>
              <span>350 000 km</span>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-xs font-medium text-slate-600 mb-1">Motorisation</label>
              <select
                value={vehicle.carburant}
                onChange={(e) =>
                  setVehicle((prev) => ({ ...prev, carburant: e.target.value }))
                }
                className="w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-slate-900 focus:border-slate-900 focus:bg-white focus:outline-none"
              >
                {options.fuels.map((f) => (
                  <option key={f} value={f}>
                    {f}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-600 mb-1">
                Boîte de vitesses
              </label>
              <select
                value={vehicle.boite}
                onChange={(e) => setVehicle((prev) => ({ ...prev, boite: e.target.value }))}
                className="w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-slate-900 focus:border-slate-900 focus:bg-white focus:outline-none"
              >
                {options.gearboxes.map((g) => (
                  <option key={g} value={g}>
                    {g}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-xs font-medium text-slate-600 mb-1">Ville</label>
              <select
                value={vehicle.ville}
                onChange={(e) => setVehicle((prev) => ({ ...prev, ville: e.target.value }))}
                className="w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-slate-900 focus:border-slate-900 focus:bg-white focus:outline-none"
              >
                {options.cities.map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-600 mb-1">
                Première main
              </label>
              <div className="grid grid-cols-2 rounded-lg border border-slate-200 bg-slate-50 p-0.5">
                <button
                  type="button"
                  onClick={() => setVehicle((prev) => ({ ...prev, premiere_main: 1 }))}
                  className={`py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer ${
                    vehicle.premiere_main === 1
                      ? 'bg-slate-900 text-white shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  Oui
                </button>
                <button
                  type="button"
                  onClick={() => setVehicle((prev) => ({ ...prev, premiere_main: 0 }))}
                  className={`py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer ${
                    vehicle.premiere_main === 0
                      ? 'bg-slate-900 text-white shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  Non
                </button>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Right column: Valuation KPIs + SHAP + Depreciation */}
      <div className="lg:col-span-8 space-y-6">
        {/* KPI Card */}
        <section className="bg-white border border-slate-200 rounded-xl p-6 shadow-xs">
          <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4 border-b border-slate-100 pb-5">
            <div>
              <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                Juste Prix Marché Estimé
              </p>
              <div className="flex items-baseline gap-3 mt-1">
                <span className="text-3xl sm:text-4xl font-bold font-mono-num tracking-tight text-slate-900">
                  {formatMad(predMad)}
                </span>
                <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-0.5 text-xs font-medium text-emerald-700 border border-emerald-200">
                  <Clock className="w-3 h-3" />
                  <span className="font-mono-num">{latencyMs.toFixed(1)} ms</span>
                </span>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-4 md:text-right">
              <div className="bg-slate-50 border border-slate-200 rounded-lg px-3.5 py-2.5">
                <p className="text-[11px] font-medium text-slate-500 uppercase tracking-wide">
                  Fourchette (± {championMapePct.toFixed(1)} %)
                </p>
                <p className="text-sm font-semibold font-mono-num text-slate-900 mt-0.5">
                  {formatNumber(Math.round(negotiationLow))} –{' '}
                  {formatNumber(Math.round(negotiationHigh))} MAD
                </p>
              </div>

              <div className="bg-slate-50 border border-slate-200 rounded-lg px-3.5 py-2.5">
                <p className="text-[11px] font-medium text-slate-500 uppercase tracking-wide">
                  Vignette TSAVA 2026
                </p>
                <div className="flex items-center md:justify-end gap-1.5 mt-0.5">
                  <span
                    className={`text-sm font-semibold font-mono-num ${
                      tsavaMad === 0 ? 'text-emerald-600' : 'text-slate-900'
                    }`}
                  >
                    {formatMad(tsavaMad)} / an
                  </span>
                  {tsavaMad === 0 && (
                    <ShieldCheck className="w-4 h-4 text-emerald-600" aria-label="Exonérée" />
                  )}
                </div>
              </div>
            </div>
          </div>

          {/* Local SHAP Waterfall / Horizontal Drivers */}
          <div className="pt-5">
            <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 mb-4">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  Décomposition Explicable (TreeSHAP Exact)
                </h3>
                <p className="text-xs text-slate-500 mt-0.5">
                  Prix de base marché :{' '}
                  <span className="font-mono-num font-semibold text-slate-700">
                    {formatMad(shap.expectedValueMad)}
                  </span>{' '}
                  → Estimation finale :{' '}
                  <span className="font-mono-num font-semibold text-slate-900">
                    {formatMad(shap.predictedMad)}
                  </span>
                </p>
              </div>
              <div className="flex items-center gap-4 text-xs">
                <span className="inline-flex items-center gap-1.5 text-emerald-700 font-medium">
                  <span className="w-2.5 h-2.5 rounded-xs bg-emerald-600 inline-block" />
                  Prime (+)
                </span>
                <span className="inline-flex items-center gap-1.5 text-red-700 font-medium">
                  <span className="w-2.5 h-2.5 rounded-xs bg-red-600 inline-block" />
                  Décote (−)
                </span>
              </div>
            </div>

            <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-center">
              <div className="xl:col-span-7 h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={shapChartData}
                    layout="vertical"
                    margin={{ top: 4, right: 24, left: 8, bottom: 4 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" horizontal={false} />
                    <XAxis
                      type="number"
                      tickFormatter={(v: number) => `${Math.round(v / 1000)}k`}
                      tick={{ fill: '#64748B', fontSize: 11 }}
                    />
                    <YAxis
                      type="category"
                      dataKey="group"
                      width={126}
                      tick={{ fill: '#0F172A', fontSize: 11, fontWeight: 500 }}
                    />
                    <ReferenceLine x={0} stroke="#64748B" strokeWidth={1.2} />
                    <Tooltip
                      formatter={(value: number) => [formatSignedMad(value), 'Impact SHAP']}
                      contentStyle={{
                        borderRadius: '8px',
                        borderColor: '#E2E8F0',
                        fontSize: '12px',
                      }}
                    />
                    <Bar dataKey="madImpact" radius={[3, 3, 3, 3]} barSize={18}>
                      {shapChartData.map((entry) => (
                        <Cell
                          key={entry.group}
                          fill={entry.madImpact >= 0 ? '#059669' : '#DC2626'}
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>

              <div className="xl:col-span-5 border border-slate-100 rounded-lg bg-slate-50/70 p-3.5 space-y-2">
                {shapChartData.map((item) => (
                  <div
                    key={item.group}
                    className="flex items-center justify-between text-xs py-1 border-b border-slate-200/60 last:border-b-0"
                  >
                    <span className="font-medium text-slate-700">{item.group}</span>
                    <div className="flex items-center gap-2.5">
                      <span className="text-[11px] font-mono-num text-slate-400">
                        {item.sharePct.toFixed(1)} %
                      </span>
                      <span
                        className={`font-mono-num font-semibold min-w-[92px] text-right ${
                          item.madImpact >= 0 ? 'text-emerald-700' : 'text-red-600'
                        }`}
                      >
                        {formatSignedMad(item.madImpact)}
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </section>

        {/* 5-Year Projected Depreciation */}
        <section className="bg-white border border-slate-200 rounded-xl p-6 shadow-xs">
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 mb-4">
            <div className="flex items-center gap-2">
              <TrendingDown className="w-4 h-4 text-amber-600" />
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  Courbe de Décote Projetée (5 ans)
                </h3>
                <p className="text-xs text-slate-500">
                  Rétention estimée :{' '}
                  <span className="font-mono-num font-semibold text-slate-700">
                    {year1Retention}% à 1 an
                  </span>{' '}
                  ·{' '}
                  <span className="font-mono-num font-semibold text-slate-700">
                    {year3Retention}% à 3 ans
                  </span>{' '}
                  ·{' '}
                  <span className="font-mono-num font-semibold text-slate-700">
                    {year5Retention}% à 5 ans
                  </span>
                </p>
              </div>
            </div>

            <div className="flex items-center gap-3 bg-slate-50 border border-slate-200 rounded-lg px-3 py-2">
              <span className="text-xs font-medium text-slate-600 whitespace-nowrap">
                Usage : <strong className="font-mono-num text-slate-900">{formatNumber(annualKmProjection)} km/an</strong>
              </span>
              <input
                type="range"
                min={10_000}
                max={40_000}
                step={2_500}
                value={annualKmProjection}
                onChange={(e) => setAnnualKmProjection(Number(e.target.value))}
                className="w-28 accent-slate-900 cursor-pointer"
              />
            </div>
          </div>

          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart
                data={curveChartData}
                margin={{ top: 10, right: 16, left: 8, bottom: 0 }}
              >
                <defs>
                  <linearGradient id="depreciationGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#0F172A" stopOpacity={0.18} />
                    <stop offset="95%" stopColor="#0F172A" stopOpacity={0.01} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="label" tick={{ fill: '#475569', fontSize: 12 }} />
                <YAxis
                  tickFormatter={(v: number) => `${Math.round(v / 1000)}k`}
                  tick={{ fill: '#64748B', fontSize: 11 }}
                  domain={['auto', 'auto']}
                />
                <Tooltip
                  formatter={(value: number, _name: string, props: { payload?: { retentionPct: number; kilometrage: number } }) => [
                    `${formatMad(value)} (${props.payload?.retentionPct ?? 100}% · ${formatNumber(props.payload?.kilometrage ?? 0)} km)`,
                    'Valeur résiduelle',
                  ]}
                  contentStyle={{
                    borderRadius: '8px',
                    borderColor: '#E2E8F0',
                    fontSize: '12px',
                  }}
                />
                <Area
                  type="monotone"
                  dataKey="predictedMad"
                  stroke="#0F172A"
                  strokeWidth={2.5}
                  fill="url(#depreciationGrad)"
                  dot={{ r: 4, fill: '#0F172A', strokeWidth: 2, stroke: '#fff' }}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>

          <div className="mt-3 flex items-center gap-1.5 text-[11px] text-slate-400">
            <Info className="w-3.5 h-3.5 shrink-0" />
            <span>
              La monotonie stricte du modèle XGBoost garantit qu&apos;aucun vieillissement ou kilométrage supplémentaire n&apos;augmente artificiellement la cote.
            </span>
          </div>
        </section>
      </div>
    </div>
  );
};
