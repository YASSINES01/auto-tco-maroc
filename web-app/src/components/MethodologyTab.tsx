import React, { useMemo } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Award, Cpu, Layers, Scale } from 'lucide-react';
import { formatNumber } from '../lib/format';
import type { ModelArtifact } from '../lib/ml/types';

interface MethodologyTabProps {
  artifact: ModelArtifact;
}

export const MethodologyTab: React.FC<MethodologyTabProps> = ({ artifact }) => {
  const { cv_metrics, global_shap_groups, tco_rules_morocco } = artifact;
  const modelEntries = useMemo(() => Object.entries(cv_metrics.models), [cv_metrics]);

  return (
    <div className="space-y-6">
      {/* Architecture Summary Cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-xs">
          <div className="flex items-center gap-2 text-slate-700 mb-2">
            <Award className="w-4 h-4 text-emerald-600" />
            <h3 className="text-xs font-semibold uppercase tracking-wider">Modèle Champion</h3>
          </div>
          <p className="text-2xl font-bold text-slate-900 font-mono-num">
            {cv_metrics.champion_model}
          </p>
          <p className="text-xs text-slate-500 mt-1">
            {artifact.trees.length} arbres contraints · cible <code className="text-slate-700">log1p(MAD)</code> ·{' '}
            <span className="font-mono-num">{cv_metrics.n_samples}</span> annonces nettoyées
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-xs">
          <div className="flex items-center gap-2 text-slate-700 mb-2">
            <Cpu className="w-4 h-4 text-slate-700" />
            <h3 className="text-xs font-semibold uppercase tracking-wider">
              Inférence 100 % Client-Side
            </h3>
          </div>
          <p className="text-2xl font-bold text-slate-900 font-mono-num">0 DH / serveur</p>
          <p className="text-xs text-slate-500 mt-1">
            Prédiction + TreeSHAP exécutés directement dans le navigateur en pur TypeScript sur Cloudflare Pages.
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-xs">
          <div className="flex items-center gap-2 text-slate-700 mb-2">
            <Layers className="w-4 h-4 text-slate-700" />
            <h3 className="text-xs font-semibold uppercase tracking-wider">
              Validation Croisée ({cv_metrics.n_splits}-Fold)
            </h3>
          </div>
          <p className="text-2xl font-bold text-slate-900 font-mono-num">
            R² {cv_metrics.models[cv_metrics.champion_model].r2.mean.toFixed(4)}
          </p>
          <p className="text-xs text-slate-500 mt-1">
            MAPE moyen :{' '}
            <span className="font-mono-num font-semibold text-slate-700">
              {cv_metrics.models[cv_metrics.champion_model].mape_pct.mean.toFixed(2)} %
            </span>{' '}
            · Prétraitement ajusté dans chaque fold (zéro fuite).
          </p>
        </div>
      </div>

      {/* 5-Fold CV Benchmark Table */}
      <section className="bg-white border border-slate-200 rounded-xl p-6 shadow-xs">
        <div className="mb-4">
          <h3 className="text-sm font-semibold text-slate-900 uppercase tracking-wider">
            Benchmark Comparatif 5-Fold Cross-Validation
          </h3>
          <p className="text-xs text-slate-500 mt-0.5">
            Métriques calculées après retour à l&apos;échelle réelle en Dirhams (MAD), moyenne ± écart-type sur 5 folds.
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-sm">
            <thead>
              <tr className="border-b border-slate-200 text-xs font-semibold text-slate-500 uppercase tracking-wider bg-slate-50">
                <th className="py-3 px-4">Modèle</th>
                <th className="py-3 px-4 text-right">RMSE (MAD)</th>
                <th className="py-3 px-4 text-right">MAE (MAD)</th>
                <th className="py-3 px-4 text-right">MedAE (MAD)</th>
                <th className="py-3 px-4 text-right">R²</th>
                <th className="py-3 px-4 text-right">MAPE (%)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {modelEntries.map(([name, m]) => {
                const isChamp = name === cv_metrics.champion_model;
                return (
                  <tr
                    key={name}
                    className={isChamp ? 'bg-emerald-50/50 font-medium' : 'hover:bg-slate-50/70'}
                  >
                    <td className="py-3 px-4 text-slate-900 flex items-center gap-2">
                      <span>{name}</span>
                      {isChamp && (
                        <span className="inline-flex items-center rounded-full bg-emerald-100 px-2 py-0.5 text-[11px] font-semibold text-emerald-800">
                          Champion
                        </span>
                      )}
                    </td>
                    <td className="py-3 px-4 text-right font-mono-num text-slate-800">
                      {formatNumber(Math.round(m.rmse_mad.mean))} ±{' '}
                      <span className="text-slate-400">{formatNumber(Math.round(m.rmse_mad.std))}</span>
                    </td>
                    <td className="py-3 px-4 text-right font-mono-num text-slate-800">
                      {formatNumber(Math.round(m.mae_mad.mean))} ±{' '}
                      <span className="text-slate-400">{formatNumber(Math.round(m.mae_mad.std))}</span>
                    </td>
                    <td className="py-3 px-4 text-right font-mono-num text-slate-800">
                      {formatNumber(Math.round(m.medae_mad.mean))} ±{' '}
                      <span className="text-slate-400">{formatNumber(Math.round(m.medae_mad.std))}</span>
                    </td>
                    <td className="py-3 px-4 text-right font-mono-num text-slate-900 font-semibold">
                      {m.r2.mean.toFixed(4)}
                    </td>
                    <td className="py-3 px-4 text-right font-mono-num text-slate-800">
                      {m.mape_pct.mean.toFixed(2)} %
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Global SHAP Importance & TSAVA 2026 Rules */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <section className="lg:col-span-7 bg-white border border-slate-200 rounded-xl p-6 shadow-xs">
          <div className="mb-4">
            <h3 className="text-sm font-semibold text-slate-900 uppercase tracking-wider">
              Importance Globale SHAP par Groupe Métier
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Part relative des 9 groupes d&apos;attributs sur l&apos;échantillon de validation TreeSHAP.
            </p>
          </div>

          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={global_shap_groups}
                layout="vertical"
                margin={{ top: 4, right: 28, left: 8, bottom: 4 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" horizontal={false} />
                <XAxis
                  type="number"
                  unit=" %"
                  tick={{ fill: '#64748B', fontSize: 11 }}
                />
                <YAxis
                  type="category"
                  dataKey="group"
                  width={130}
                  tick={{ fill: '#0F172A', fontSize: 11, fontWeight: 500 }}
                />
                <Tooltip
                  formatter={(value: number) => [`${value.toFixed(2)} %`, 'Importance SHAP']}
                  contentStyle={{
                    borderRadius: '8px',
                    borderColor: '#E2E8F0',
                    fontSize: '12px',
                  }}
                />
                <Bar dataKey="importance_pct" radius={[0, 4, 4, 0]} barSize={18}>
                  {global_shap_groups.map((entry, idx) => (
                    <Cell
                      key={entry.group}
                      fill={idx < 3 ? '#0F172A' : '#475569'}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="lg:col-span-5 bg-white border border-slate-200 rounded-xl p-6 shadow-xs">
          <div className="flex items-center gap-2 mb-4">
            <Scale className="w-4 h-4 text-slate-700" />
            <div>
              <h3 className="text-sm font-semibold text-slate-900 uppercase tracking-wider">
                Barème TSAVA {tco_rules_morocco.reference_year} (CGI Art. 260-15° & 262)
              </h3>
              <p className="text-xs text-slate-500 mt-0.5">
                Vignette annuelle officielle appliquée au calculateur TCO.
              </p>
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs border-collapse">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500 uppercase bg-slate-50">
                  <th className="py-2.5 px-3">Tranche (CV)</th>
                  <th className="py-2.5 px-3 text-right">Essence</th>
                  <th className="py-2.5 px-3 text-right">Diesel</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono-num">
                <tr>
                  <td className="py-2.5 px-3 font-sans font-medium text-slate-700">&lt; 8 CV</td>
                  <td className="py-2.5 px-3 text-right text-slate-900">350 MAD</td>
                  <td className="py-2.5 px-3 text-right text-slate-900">700 MAD</td>
                </tr>
                <tr>
                  <td className="py-2.5 px-3 font-sans font-medium text-slate-700">8 à 10 CV</td>
                  <td className="py-2.5 px-3 text-right text-slate-900">650 MAD</td>
                  <td className="py-2.5 px-3 text-right text-slate-900">1 500 MAD</td>
                </tr>
                <tr>
                  <td className="py-2.5 px-3 font-sans font-medium text-slate-700">11 à 14 CV</td>
                  <td className="py-2.5 px-3 text-right text-slate-900">3 000 MAD</td>
                  <td className="py-2.5 px-3 text-right text-slate-900">6 000 MAD</td>
                </tr>
                <tr>
                  <td className="py-2.5 px-3 font-sans font-medium text-slate-700">≥ 15 CV</td>
                  <td className="py-2.5 px-3 text-right text-slate-900">8 000 MAD</td>
                  <td className="py-2.5 px-3 text-right text-slate-900">20 000 MAD</td>
                </tr>
              </tbody>
            </table>
          </div>

          <div className="mt-4 rounded-lg bg-emerald-50 border border-emerald-200 p-3 text-xs text-emerald-900">
            <strong>Exonération Hybride & Électrique :</strong> 0 MAD / an quelle que soit la puissance fiscale (ex. Toyota RAV4 Hybride 10 CV = 0 MAD contre 1 500 MAD pour un Diesel 8–10 CV).
          </div>

          <div className="mt-3 rounded-lg bg-slate-50 border border-slate-200 p-3 text-xs text-slate-600">
            <strong>Prix carburants indicatifs :</strong> Diesel{' '}
            <span className="font-mono-num font-semibold text-slate-900">
              {tco_rules_morocco.fuel_prices_mad.Diesel} MAD/L
            </span>{' '}
            · Essence / Hybride{' '}
            <span className="font-mono-num font-semibold text-slate-900">
              {tco_rules_morocco.fuel_prices_mad.Essence} MAD/L
            </span>
          </div>
        </section>
      </div>
    </div>
  );
};
