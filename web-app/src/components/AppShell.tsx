import React, { useEffect, useState } from 'react';
import { BarChart3, BookOpen, Car, Scale } from 'lucide-react';
import type { ModelArtifact } from '../lib/ml/types';
import { MethodologyTab } from './MethodologyTab';
import { TcoComparatorTab } from './TcoComparatorTab';
import { ValuationTab } from './ValuationTab';

type TabId = 'valuation' | 'tco' | 'methodology';

export const AppShell: React.FC = () => {
  const [artifact, setArtifact] = useState<ModelArtifact | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<TabId>('valuation');

  useEffect(() => {
    let cancelled = false;
    fetch('/data/model_artifact.json')
      .then((res) => {
        if (!res.ok) {
          throw new Error(`Impossible de charger model_artifact.json (${res.status})`);
        }
        return res.json() as Promise<ModelArtifact>;
      })
      .then((data) => {
        if (!cancelled) {
          setArtifact(data);
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Erreur de chargement artefact ML');
        }
      });

    return () => {
      cancelled = true;
    };
  }, []);

  const championName = artifact?.cv_metrics.champion_model ?? 'XGBoost';
  const championR2 = artifact
    ? artifact.cv_metrics.models[championName]?.r2.mean.toFixed(3) ?? '0.989'
    : '0.989';

  return (
    <div className="min-h-screen flex flex-col bg-[#F8FAFC] text-slate-900">
      {/* Executive Header */}
      <header className="bg-white border-b border-slate-200 sticky top-0 z-20">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="flex flex-col md:flex-row md:items-center md:justify-between py-4 gap-3">
            <div className="flex items-center gap-3">
              <div className="w-10 h-10 rounded-xl bg-slate-900 text-white flex items-center justify-center shrink-0">
                <Car className="w-5 h-5" />
              </div>
              <div>
                <h1 className="text-lg font-bold tracking-tight text-slate-900">
                  AutoVal &amp; TCO Maroc
                </h1>
                <p className="text-xs text-slate-500">
                  Intelligence Décisionnelle Automobile · Valorisation ML &amp; Coût Total de Détention
                </p>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center rounded-full bg-slate-100 border border-slate-200 px-3 py-1 text-xs font-medium text-slate-700 font-mono-num">
                {championName} · R² {championR2}
              </span>
              <span className="inline-flex items-center rounded-full bg-emerald-50 border border-emerald-200 px-3 py-1 text-xs font-medium text-emerald-700 font-mono-num">
                Inférence locale &lt; 5 ms
              </span>
              <span className="inline-flex items-center rounded-full bg-slate-100 border border-slate-200 px-3 py-1 text-xs font-medium text-slate-700">
                Barème TSAVA 2026
              </span>
            </div>
          </div>

          {/* Navigation Tabs */}
          <nav className="flex gap-1 -mb-px overflow-x-auto" aria-label="Navigation principale">
            {[
              {
                id: 'valuation' as const,
                label: 'Estimateur & Explicabilité SHAP',
                icon: BarChart3,
              },
              {
                id: 'tco' as const,
                label: 'Comparateur TCO 5 ans',
                icon: Scale,
              },
              {
                id: 'methodology' as const,
                label: 'Méthodologie & Performance ML',
                icon: BookOpen,
              },
            ].map((tab) => {
              const Icon = tab.icon;
              const isActive = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  className={`inline-flex items-center gap-2 px-4 py-3 text-sm font-medium border-b-2 whitespace-nowrap transition-colors cursor-pointer ${
                    isActive
                      ? 'border-slate-900 text-slate-900'
                      : 'border-transparent text-slate-500 hover:text-slate-800 hover:border-slate-300'
                  }`}
                >
                  <Icon className="w-4 h-4" />
                  {tab.label}
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-6">
        {error && (
          <div className="bg-red-50 border border-red-200 text-red-800 rounded-xl p-5 text-sm">
            <strong>Erreur :</strong> {error}
          </div>
        )}

        {!artifact && !error && (
          <div className="bg-white border border-slate-200 rounded-xl p-10 text-center shadow-xs">
            <div className="inline-block w-6 h-6 border-2 border-slate-300 border-t-slate-900 rounded-full animate-spin mb-3" />
            <p className="text-sm font-medium text-slate-700">
              Chargement du modèle ML et des 220 arbres décisionnels...
            </p>
          </div>
        )}

        {artifact && activeTab === 'valuation' && <ValuationTab artifact={artifact} />}
        {artifact && activeTab === 'tco' && <TcoComparatorTab artifact={artifact} />}
        {artifact && activeTab === 'methodology' && <MethodologyTab artifact={artifact} />}
      </main>

      {/* Clean Executive Footer */}
      <footer className="border-t border-slate-200 bg-white py-4 mt-8">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 flex flex-col sm:flex-row items-center justify-between gap-2 text-xs text-slate-500">
          <span>
            AutoVal &amp; TCO Maroc — Moteur prédictif client-side (0 serveur Python, 0 appel API externe).
          </span>
          <span className="font-mono-num">
            Artefact v{artifact?.schema_version ?? '1.0'} · {artifact?.trees.length ?? 220} arbres
          </span>
        </div>
      </footer>
    </div>
  );
};
