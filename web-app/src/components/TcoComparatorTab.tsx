import React, { useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { ArrowRightLeft, CheckCircle2, RotateCcw, SlidersHorizontal, Sparkles } from 'lucide-react';
import {
  applyModelDefaults,
  extractArtifactOptions,
  formatMad,
  formatNumber,
  formatSignedMad,
} from '../lib/format';
import type { ModelArtifact, VehicleInput } from '../lib/ml/types';
import {
  computeTcoComparison,
  findCatalogDefaults,
  type TcoUsageProfile,
  type TcoVehicleConfig,
} from '../lib/tco/calculator';

interface TcoComparatorTabProps {
  artifact: ModelArtifact;
}

interface PresetSpec {
  id: string;
  label: string;
  a: TcoVehicleConfig;
  b: TcoVehicleConfig;
}

const PRESETS: PresetSpec[] = [
  {
    id: 'tiguan-rav4',
    label: 'VW Tiguan 2.0 TDI vs Toyota RAV4 Hybride',
    a: {
      label: 'VW Tiguan 2.0 TDI',
      vehicle: {
        marque: 'Volkswagen',
        modele: 'Tiguan',
        annee: 2022,
        kilometrage: 60_000,
        carburant: 'Diesel',
        boite: 'Automatique',
        puissance_fiscale: 8,
        ville: 'Casablanca',
        premiere_main: 1,
      },
    },
    b: {
      label: 'Toyota RAV4 Hybride',
      vehicle: {
        marque: 'Toyota',
        modele: 'RAV4',
        annee: 2022,
        kilometrage: 60_000,
        carburant: 'Hybride',
        boite: 'Automatique',
        puissance_fiscale: 10,
        ville: 'Casablanca',
        premiere_main: 1,
      },
    },
  },
  {
    id: 'tucson-diesel-hybride',
    label: 'Hyundai Tucson Diesel vs Hyundai Tucson Hybride',
    a: {
      label: 'Hyundai Tucson Diesel',
      vehicle: {
        marque: 'Hyundai',
        modele: 'Tucson',
        annee: 2022,
        kilometrage: 55_000,
        carburant: 'Diesel',
        boite: 'Automatique',
        puissance_fiscale: 8,
        ville: 'Casablanca',
        premiere_main: 1,
      },
    },
    b: {
      label: 'Hyundai Tucson Hybride',
      vehicle: {
        marque: 'Hyundai',
        modele: 'Tucson',
        annee: 2022,
        kilometrage: 55_000,
        carburant: 'Hybride',
        boite: 'Automatique',
        puissance_fiscale: 9,
        ville: 'Casablanca',
        premiere_main: 1,
      },
    },
  },
  {
    id: 'duster-arona',
    label: 'Dacia Duster Diesel vs Seat Arona Essence',
    a: {
      label: 'Dacia Duster Diesel',
      vehicle: {
        marque: 'Dacia',
        modele: 'Duster',
        annee: 2022,
        kilometrage: 55_000,
        carburant: 'Diesel',
        boite: 'Manuelle',
        puissance_fiscale: 6,
        ville: 'Casablanca',
        premiere_main: 1,
      },
    },
    b: {
      label: 'Seat Arona Essence',
      vehicle: {
        marque: 'Seat',
        modele: 'Arona',
        annee: 2022,
        kilometrage: 55_000,
        carburant: 'Essence',
        boite: 'Automatique',
        puissance_fiscale: 7,
        ville: 'Casablanca',
        premiere_main: 1,
      },
    },
  },
];

function hydrateConfig(cfg: TcoVehicleConfig, artifact: ModelArtifact): TcoVehicleConfig {
  const defaults = findCatalogDefaults(
    cfg.vehicle.marque,
    cfg.vehicle.modele,
    cfg.vehicle.carburant,
    artifact
  );
  return {
    ...cfg,
    consoVilleL100: cfg.consoVilleL100 ?? defaults.conso_ville_l100,
    consoAutorouteL100: cfg.consoAutorouteL100 ?? defaults.conso_autoroute_l100,
    entretienAnnuelMad: cfg.entretienAnnuelMad ?? defaults.entretien_annuel_mad,
    assuranceAnnuelleMad: cfg.assuranceAnnuelleMad ?? defaults.assurance_annuelle_mad,
  };
}

export const TcoComparatorTab: React.FC<TcoComparatorTabProps> = ({ artifact }) => {
  const options = useMemo(() => extractArtifactOptions(artifact), [artifact]);
  const refYear = artifact.preprocessing.reference_year;

  const [activePreset, setActivePreset] = useState<string>(PRESETS[0].id);
  const [configA, setConfigA] = useState<TcoVehicleConfig>(() =>
    hydrateConfig(PRESETS[0].a, artifact)
  );
  const [configB, setConfigB] = useState<TcoVehicleConfig>(() =>
    hydrateConfig(PRESETS[0].b, artifact)
  );
  const [usage, setUsage] = useState<TcoUsageProfile>({
    horizonYears: 5,
    annualKm: 20_000,
    citySharePct: 60,
  });

  const applyPreset = (preset: PresetSpec) => {
    setActivePreset(preset.id);
    setConfigA(hydrateConfig(preset.a, artifact));
    setConfigB(hydrateConfig(preset.b, artifact));
  };

  const resultA = useMemo(() => computeTcoComparison(configA, usage, artifact), [configA, usage, artifact]);
  const resultB = useMemo(() => computeTcoComparison(configB, usage, artifact), [configB, usage, artifact]);

  const winnerIsA = resultA.totalNetTcoMad <= resultB.totalNetTcoMad;
  const winner = winnerIsA ? resultA : resultB;
  const loser = winnerIsA ? resultB : resultA;
  const totalSavingsMad = loser.totalNetTcoMad - winner.totalNetTcoMad;
  const monthlySavingsMad = Math.round(totalSavingsMad / (usage.horizonYears * 12));

  // Identify strongest cost driver explaining winner advantage
  const leverExplanation = useMemo(() => {
    const diffs = [
      { label: 'la décote moindre', saved: loser.depreciationMad - winner.depreciationMad },
      { label: "l'économie de carburant", saved: loser.fuelTotalMad - winner.fuelTotalMad },
      { label: 'la vignette TSAVA', saved: loser.tsavaTotalMad - winner.tsavaTotalMad },
      {
        label: "l'entretien et l'assurance",
        saved:
          loser.maintenanceTotalMad +
          loser.insuranceTotalMad -
          (winner.maintenanceTotalMad + winner.insuranceTotalMad),
      },
    ].sort((x, y) => y.saved - x.saved);

    const top = diffs[0];
    const second = diffs[1];
    if (top.saved <= 0) {
      return 'coût global quasi équivalent sur cet horizon';
    }
    if (second && second.saved > 1_500) {
      return `porté par ${top.label} (${formatSignedMad(top.saved)}) et ${second.label} (${formatSignedMad(second.saved)})`;
    }
    return `principalement grâce à ${top.label} (${formatSignedMad(top.saved)})`;
  }, [winner, loser]);

  const stackedBarData = useMemo(
    () => [
      {
        name: resultA.label,
        Décote: resultA.depreciationMad,
        Carburant: resultA.fuelTotalMad,
        'Vignette TSAVA': resultA.tsavaTotalMad,
        Entretien: resultA.maintenanceTotalMad,
        Assurance: resultA.insuranceTotalMad,
      },
      {
        name: resultB.label,
        Décote: resultB.depreciationMad,
        Carburant: resultB.fuelTotalMad,
        'Vignette TSAVA': resultB.tsavaTotalMad,
        Entretien: resultB.maintenanceTotalMad,
        Assurance: resultB.insuranceTotalMad,
      },
    ],
    [resultA, resultB]
  );

  const cumulativeCurveData = useMemo(
    () =>
      resultA.yearlyCumulative.map((ptA, idx) => ({
        yearLabel: `An ${ptA.year}`,
        [resultA.label]: ptA.cumulativeCostMad,
        [resultB.label]: resultB.yearlyCumulative[idx]?.cumulativeCostMad ?? 0,
      })),
    [resultA, resultB]
  );

  const renderVehicleForm = (
    title: string,
    accentClass: string,
    cfg: TcoVehicleConfig,
    setCfg: React.Dispatch<React.SetStateAction<TcoVehicleConfig>>,
    mlEstimatedMad: number
  ) => {
    const modelsForBrand = options.modelsByBrand[cfg.vehicle.marque] ?? [];

    const updateVehicle = (nextVehicle: VehicleInput, refreshCatalog = false) => {
      setActivePreset('custom');
      setCfg((prev) => {
        if (!refreshCatalog) {
          return {
            ...prev,
            label: `${nextVehicle.marque} ${nextVehicle.modele} (${nextVehicle.carburant})`,
            vehicle: nextVehicle,
          };
        }
        const defaults = findCatalogDefaults(
          nextVehicle.marque,
          nextVehicle.modele,
          nextVehicle.carburant,
          artifact
        );
        return {
          ...prev,
          label: `${nextVehicle.marque} ${nextVehicle.modele} (${nextVehicle.carburant})`,
          vehicle: nextVehicle,
          consoVilleL100: defaults.conso_ville_l100,
          consoAutorouteL100: defaults.conso_autoroute_l100,
          entretienAnnuelMad: defaults.entretien_annuel_mad,
          assuranceAnnuelleMad: defaults.assurance_annuelle_mad,
        };
      });
    };

    return (
      <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-xs">
        <div className="flex items-center justify-between border-b border-slate-100 pb-3 mb-4">
          <div className="flex items-center gap-2">
            <span className={`w-2.5 h-2.5 rounded-full ${accentClass}`} />
            <h3 className="text-sm font-semibold text-slate-900">{title}</h3>
          </div>
          <span className="text-xs font-mono-num font-semibold text-slate-600">
            {cfg.vehicle.puissance_fiscale} CV · {cfg.vehicle.carburant}
          </span>
        </div>

        <div className="space-y-3">
          <div className="grid grid-cols-2 gap-2.5">
            <div>
              <label className="block text-[11px] font-medium text-slate-500 mb-1">Marque</label>
              <select
                value={cfg.vehicle.marque}
                onChange={(e) => {
                  const brand = e.target.value;
                  const firstModel = options.modelsByBrand[brand]?.[0] ?? '';
                  updateVehicle(
                    applyModelDefaults(brand, firstModel, cfg.vehicle, artifact.reference_catalog),
                    true
                  );
                }}
                className="w-full rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-sm text-slate-900"
              >
                {options.brands.map((b) => (
                  <option key={b} value={b}>
                    {b}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="block text-[11px] font-medium text-slate-500 mb-1">Modèle</label>
              <select
                value={cfg.vehicle.modele}
                onChange={(e) =>
                  updateVehicle(
                    applyModelDefaults(
                      cfg.vehicle.marque,
                      e.target.value,
                      cfg.vehicle,
                      artifact.reference_catalog
                    ),
                    true
                  )
                }
                className="w-full rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-sm text-slate-900"
              >
                {modelsForBrand.map((m) => (
                  <option key={m} value={m}>
                    {m}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="grid grid-cols-3 gap-2.5">
            <div>
              <label className="block text-[11px] font-medium text-slate-500 mb-1">Année</label>
              <select
                value={cfg.vehicle.annee}
                onChange={(e) =>
                  updateVehicle({ ...cfg.vehicle, annee: Number(e.target.value) })
                }
                className="w-full rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-sm font-mono-num text-slate-900"
              >
                {Array.from({ length: refYear - 2012 + 1 }, (_, i) => refYear - i).map((yr) => (
                  <option key={yr} value={yr}>
                    {yr}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-[11px] font-medium text-slate-500 mb-1">Kilométrage</label>
              <input
                type="number"
                min={0}
                max={350_000}
                step={5_000}
                value={cfg.vehicle.kilometrage}
                onChange={(e) =>
                  updateVehicle({ ...cfg.vehicle, kilometrage: Math.max(0, Number(e.target.value)) })
                }
                className="w-full rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-sm font-mono-num text-slate-900"
              />
            </div>

            <div>
              <label className="block text-[11px] font-medium text-slate-500 mb-1">CV fiscaux</label>
              <select
                value={cfg.vehicle.puissance_fiscale}
                onChange={(e) =>
                  updateVehicle({ ...cfg.vehicle, puissance_fiscale: Number(e.target.value) })
                }
                className="w-full rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-sm font-mono-num text-slate-900"
              >
                {Array.from({ length: 17 }, (_, i) => i + 4).map((cv) => (
                  <option key={cv} value={cv}>
                    {cv} CV
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-2.5">
            <div>
              <label className="block text-[11px] font-medium text-slate-500 mb-1">Carburant</label>
              <select
                value={cfg.vehicle.carburant}
                onChange={(e) =>
                  updateVehicle({ ...cfg.vehicle, carburant: e.target.value }, true)
                }
                className="w-full rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-sm text-slate-900"
              >
                {options.fuels.map((f) => (
                  <option key={f} value={f}>
                    {f}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-[11px] font-medium text-slate-500 mb-1">Boîte</label>
              <select
                value={cfg.vehicle.boite}
                onChange={(e) => updateVehicle({ ...cfg.vehicle, boite: e.target.value })}
                className="w-full rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-sm text-slate-900"
              >
                {options.gearboxes.map((g) => (
                  <option key={g} value={g}>
                    {g}
                  </option>
                ))}
              </select>
            </div>
          </div>

          {/* Purchase price (ML or manual override) */}
          <div className="pt-1 border-t border-slate-100">
            <div className="flex items-center justify-between mb-1">
              <label className="text-[11px] font-medium text-slate-500">
                Prix d&apos;achat (MAD) ·{' '}
                <span className="text-slate-700 font-semibold">
                  {cfg.customPurchasePriceMad != null ? 'Saisi manuellement' : 'Estimé ML'}
                </span>
              </label>
              {cfg.customPurchasePriceMad != null && (
                <button
                  type="button"
                  onClick={() => setCfg((prev) => ({ ...prev, customPurchasePriceMad: null }))}
                  className="inline-flex items-center gap-1 text-[11px] text-slate-500 hover:text-slate-900 cursor-pointer"
                >
                  <RotateCcw className="w-3 h-3" /> Auto ({formatNumber(mlEstimatedMad)})
                </button>
              )}
            </div>
            <input
              type="number"
              step={1_000}
              value={cfg.customPurchasePriceMad ?? mlEstimatedMad}
              onChange={(e) => {
                const v = Number(e.target.value);
                setCfg((prev) => ({ ...prev, customPurchasePriceMad: v > 0 ? v : null }));
              }}
              className="w-full rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-sm font-semibold font-mono-num text-slate-900"
            />
          </div>

          {/* TCO running parameters */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-1">
            <div>
              <label className="block text-[10px] font-medium text-slate-500 mb-0.5">
                Ville (L/100)
              </label>
              <input
                type="number"
                step={0.1}
                min={2}
                max={20}
                value={cfg.consoVilleL100 ?? 6}
                onChange={(e) =>
                  setCfg((prev) => ({ ...prev, consoVilleL100: Number(e.target.value) }))
                }
                className="w-full rounded-md border border-slate-200 px-2 py-1 text-xs font-mono-num text-slate-800"
              />
            </div>
            <div>
              <label className="block text-[10px] font-medium text-slate-500 mb-0.5">
                Autoroute (L/100)
              </label>
              <input
                type="number"
                step={0.1}
                min={2}
                max={20}
                value={cfg.consoAutorouteL100 ?? 5}
                onChange={(e) =>
                  setCfg((prev) => ({ ...prev, consoAutorouteL100: Number(e.target.value) }))
                }
                className="w-full rounded-md border border-slate-200 px-2 py-1 text-xs font-mono-num text-slate-800"
              />
            </div>
            <div>
              <label className="block text-[10px] font-medium text-slate-500 mb-0.5">
                Entretien/an
              </label>
              <input
                type="number"
                step={200}
                min={0}
                value={cfg.entretienAnnuelMad ?? 5_000}
                onChange={(e) =>
                  setCfg((prev) => ({ ...prev, entretienAnnuelMad: Number(e.target.value) }))
                }
                className="w-full rounded-md border border-slate-200 px-2 py-1 text-xs font-mono-num text-slate-800"
              />
            </div>
            <div>
              <label className="block text-[10px] font-medium text-slate-500 mb-0.5">
                Assurance/an
              </label>
              <input
                type="number"
                step={200}
                min={0}
                value={cfg.assuranceAnnuelleMad ?? 5_500}
                onChange={(e) =>
                  setCfg((prev) => ({ ...prev, assuranceAnnuelleMad: Number(e.target.value) }))
                }
                className="w-full rounded-md border border-slate-200 px-2 py-1 text-xs font-mono-num text-slate-800"
              />
            </div>
          </div>
        </div>
      </div>
    );
  };

  return (
    <div className="space-y-6">
      {/* Quick Presets + Usage Bar */}
      <section className="bg-white border border-slate-200 rounded-xl p-5 shadow-xs space-y-4">
        <div className="flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-500 mr-1">
            <Sparkles className="w-3.5 h-3.5 text-slate-700" />
            Duels Rapides :
          </span>
          {PRESETS.map((preset) => (
            <button
              key={preset.id}
              type="button"
              onClick={() => applyPreset(preset)}
              className={`rounded-lg px-3 py-1.5 text-xs font-medium border transition-colors cursor-pointer ${
                activePreset === preset.id
                  ? 'bg-slate-900 text-white border-slate-900'
                  : 'bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100'
              }`}
            >
              {preset.label}
            </button>
          ))}
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 pt-3 border-t border-slate-100 items-center">
          <div className="flex items-center justify-between bg-slate-50 border border-slate-200 rounded-lg px-3.5 py-2">
            <div className="flex items-center gap-2 text-xs font-medium text-slate-700">
              <SlidersHorizontal className="w-3.5 h-3.5 text-slate-500" />
              <span>Horizon d&apos;analyse</span>
            </div>
            <div className="flex gap-1 bg-white border border-slate-200 rounded-md p-0.5">
              {([3, 5] as const).map((yr) => (
                <button
                  key={yr}
                  type="button"
                  onClick={() => setUsage((prev) => ({ ...prev, horizonYears: yr }))}
                  className={`px-2.5 py-1 text-xs font-semibold rounded-xs transition-colors cursor-pointer ${
                    usage.horizonYears === yr
                      ? 'bg-slate-900 text-white'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {yr} ans
                </button>
              ))}
            </div>
          </div>

          <div className="bg-slate-50 border border-slate-200 rounded-lg px-3.5 py-2">
            <div className="flex justify-between text-xs mb-1">
              <span className="font-medium text-slate-600">Kilométrage annuel</span>
              <span className="font-mono-num font-semibold text-slate-900">
                {formatNumber(usage.annualKm)} km/an
              </span>
            </div>
            <input
              type="range"
              min={10_000}
              max={40_000}
              step={2_500}
              value={usage.annualKm}
              onChange={(e) =>
                setUsage((prev) => ({ ...prev, annualKm: Number(e.target.value) }))
              }
              className="w-full accent-slate-900 cursor-pointer"
            />
          </div>

          <div className="bg-slate-50 border border-slate-200 rounded-lg px-3.5 py-2">
            <div className="flex justify-between text-xs mb-1">
              <span className="font-medium text-slate-600">Mix conduite</span>
              <span className="font-mono-num font-semibold text-slate-900">
                {usage.citySharePct}% Ville / {100 - usage.citySharePct}% Autoroute
              </span>
            </div>
            <input
              type="range"
              min={0}
              max={100}
              step={10}
              value={usage.citySharePct}
              onChange={(e) =>
                setUsage((prev) => ({ ...prev, citySharePct: Number(e.target.value) }))
              }
              className="w-full accent-slate-900 cursor-pointer"
            />
          </div>
        </div>
      </section>

      {/* Strategic Verdict Banner */}
      <section className="bg-slate-900 text-white rounded-xl p-5 shadow-xs flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
        <div className="flex items-start gap-3">
          <CheckCircle2 className="w-6 h-6 text-emerald-400 shrink-0 mt-0.5" />
          <div>
            <p className="text-[11px] uppercase tracking-wider font-semibold text-emerald-300">
              Verdict Stratégique TCO ({usage.horizonYears} ans)
            </p>
            <h2 className="text-lg sm:text-xl font-bold mt-0.5">
              {winner.label} est plus avantageux de{' '}
              <span className="font-mono-num text-emerald-400">
                {formatMad(totalSavingsMad)}
              </span>
            </h2>
            <p className="text-xs sm:text-sm text-slate-300 mt-1">
              Économie réelle de{' '}
              <span className="font-mono-num font-semibold text-white">
                {formatMad(monthlySavingsMad)} / mois
              </span>{' '}
              ({leverExplanation}).
            </p>
          </div>
        </div>

        <div className="grid grid-cols-2 gap-3 shrink-0">
          <div className="rounded-lg bg-slate-800/90 border border-slate-700 px-3.5 py-2.5">
            <p className="text-[11px] text-slate-400">{resultA.label}</p>
            <p className="text-base font-bold font-mono-num text-white mt-0.5">
              {formatMad(resultA.monthlyTcoMad)}
              <span className="text-xs font-normal text-slate-400"> /mois</span>
            </p>
            <p className="text-[11px] font-mono-num text-slate-400">
              {resultA.costPerKmMad.toFixed(2)} MAD/km
            </p>
          </div>
          <div className="rounded-lg bg-slate-800/90 border border-slate-700 px-3.5 py-2.5">
            <p className="text-[11px] text-slate-400">{resultB.label}</p>
            <p className="text-base font-bold font-mono-num text-white mt-0.5">
              {formatMad(resultB.monthlyTcoMad)}
              <span className="text-xs font-normal text-slate-400"> /mois</span>
            </p>
            <p className="text-[11px] font-mono-num text-slate-400">
              {resultB.costPerKmMad.toFixed(2)} MAD/km
            </p>
          </div>
        </div>
      </section>

      {/* Vehicle A & Vehicle B Config Columns */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {renderVehicleForm('Véhicule A', 'bg-slate-900', configA, setConfigA, resultA.purchasePriceMad)}
        {renderVehicleForm('Véhicule B', 'bg-emerald-600', configB, setConfigB, resultB.purchasePriceMad)}
      </div>

      {/* Charts: Stacked Cost Breakdown + Cumulative TCO Curve */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <section className="bg-white border border-slate-200 rounded-xl p-5 shadow-xs">
          <h3 className="text-sm font-semibold text-slate-900 mb-1">
            Structure du Coût Total de Détention ({usage.horizonYears} ans)
          </h3>
          <p className="text-xs text-slate-500 mb-4">
            Décomposition empilée : décote nette, carburant, vignette TSAVA, entretien et assurance.
          </p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={stackedBarData} margin={{ top: 8, right: 16, left: 8, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                <XAxis dataKey="name" tick={{ fill: '#0F172A', fontSize: 11, fontWeight: 500 }} />
                <YAxis
                  tickFormatter={(v: number) => `${Math.round(v / 1000)}k`}
                  tick={{ fill: '#64748B', fontSize: 11 }}
                />
                <Tooltip
                  formatter={(value: number) => formatMad(value)}
                  contentStyle={{ borderRadius: '8px', borderColor: '#E2E8F0', fontSize: '12px' }}
                />
                <Legend wrapperStyle={{ fontSize: '11px' }} />
                <Bar dataKey="Décote" stackId="tco" fill="#0F172A" />
                <Bar dataKey="Carburant" stackId="tco" fill="#D97706" />
                <Bar dataKey="Vignette TSAVA" stackId="tco" fill="#DC2626" />
                <Bar dataKey="Entretien" stackId="tco" fill="#475569" />
                <Bar dataKey="Assurance" stackId="tco" fill="#059669" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="bg-white border border-slate-200 rounded-xl p-5 shadow-xs">
          <h3 className="text-sm font-semibold text-slate-900 mb-1">
            Coût Cumulé Année par Année (Point de Bascule)
          </h3>
          <p className="text-xs text-slate-500 mb-4">
            Évolution du coût net cumulé (décote + dépenses d&apos;usage) de l&apos;année 1 à l&apos;année {usage.horizonYears}.
          </p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={cumulativeCurveData} margin={{ top: 8, right: 16, left: 8, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="yearLabel" tick={{ fill: '#475569', fontSize: 11 }} />
                <YAxis
                  tickFormatter={(v: number) => `${Math.round(v / 1000)}k`}
                  tick={{ fill: '#64748B', fontSize: 11 }}
                />
                <Tooltip
                  formatter={(value: number) => formatMad(value)}
                  contentStyle={{ borderRadius: '8px', borderColor: '#E2E8F0', fontSize: '12px' }}
                />
                <Legend wrapperStyle={{ fontSize: '11px' }} />
                <Line
                  type="monotone"
                  dataKey={resultA.label}
                  stroke="#0F172A"
                  strokeWidth={2.5}
                  dot={{ r: 4 }}
                />
                <Line
                  type="monotone"
                  dataKey={resultB.label}
                  stroke="#059669"
                  strokeWidth={2.5}
                  dot={{ r: 4 }}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      {/* Detailed Summary Table */}
      <section className="bg-white border border-slate-200 rounded-xl p-6 shadow-xs">
        <div className="flex items-center gap-2 mb-4">
          <ArrowRightLeft className="w-4 h-4 text-slate-700" />
          <h3 className="text-sm font-semibold text-slate-900 uppercase tracking-wider">
            Tableau Analytique Comparatif ({usage.horizonYears} ans · {formatNumber(usage.annualKm * usage.horizonYears)} km)
          </h3>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-sm border-collapse">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-xs font-semibold text-slate-500 uppercase tracking-wider">
                <th className="py-3 px-4 text-left">Poste de coût</th>
                <th className="py-3 px-4 text-right">{resultA.label}</th>
                <th className="py-3 px-4 text-right">{resultB.label}</th>
                <th className="py-3 px-4 text-right">Écart (B − A)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {[
                {
                  label: "Prix d'achat (t = 0)",
                  a: resultA.purchasePriceMad,
                  b: resultB.purchasePriceMad,
                  costRow: false,
                },
                {
                  label: `Valeur de revente (t = ${usage.horizonYears} ans)`,
                  a: resultA.resaleValueMad,
                  b: resultB.resaleValueMad,
                  costRow: false,
                },
                {
                  label: 'Décote nette',
                  a: resultA.depreciationMad,
                  b: resultB.depreciationMad,
                  costRow: true,
                },
                {
                  label: `Carburant (${resultA.blendedConsoL100.toFixed(1)} vs ${resultB.blendedConsoL100.toFixed(1)} L/100)`,
                  a: resultA.fuelTotalMad,
                  b: resultB.fuelTotalMad,
                  costRow: true,
                },
                {
                  label: `Vignette TSAVA (${formatNumber(resultA.annualTsavaMad)} vs ${formatNumber(resultB.annualTsavaMad)} MAD/an)`,
                  a: resultA.tsavaTotalMad,
                  b: resultB.tsavaTotalMad,
                  costRow: true,
                },
                {
                  label: 'Entretien total',
                  a: resultA.maintenanceTotalMad,
                  b: resultB.maintenanceTotalMad,
                  costRow: true,
                },
                {
                  label: 'Assurance totale',
                  a: resultA.insuranceTotalMad,
                  b: resultB.insuranceTotalMad,
                  costRow: true,
                },
              ].map((row) => {
                const diff = row.b - row.a;
                const diffColor = row.costRow
                  ? diff < 0
                    ? 'text-emerald-700'
                    : diff > 0
                      ? 'text-red-600'
                      : 'text-slate-500'
                  : 'text-slate-700';
                return (
                  <tr key={row.label} className="hover:bg-slate-50/70">
                    <td className="py-2.5 px-4 text-slate-700 font-medium">{row.label}</td>
                    <td className="py-2.5 px-4 text-right font-mono-num text-slate-900">
                      {formatMad(row.a)}
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono-num text-slate-900">
                      {formatMad(row.b)}
                    </td>
                    <td className={`py-2.5 px-4 text-right font-mono-num font-semibold ${diffColor}`}>
                      {formatSignedMad(diff)}
                    </td>
                  </tr>
                );
              })}

              <tr className="bg-slate-50 font-bold border-t-2 border-slate-200">
                <td className="py-3 px-4 text-slate-900">
                  TCO Net Total ({usage.horizonYears} ans)
                </td>
                <td className="py-3 px-4 text-right font-mono-num text-slate-900">
                  {formatMad(resultA.totalNetTcoMad)}
                </td>
                <td className="py-3 px-4 text-right font-mono-num text-slate-900">
                  {formatMad(resultB.totalNetTcoMad)}
                </td>
                <td
                  className={`py-3 px-4 text-right font-mono-num ${
                    resultB.totalNetTcoMad - resultA.totalNetTcoMad < 0
                      ? 'text-emerald-700'
                      : 'text-red-600'
                  }`}
                >
                  {formatSignedMad(resultB.totalNetTcoMad - resultA.totalNetTcoMad)}
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
