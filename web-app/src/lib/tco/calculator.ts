import { predictDepreciationCurve, predictMad } from '../ml/inference';
import type { ModelArtifact, ReferenceCatalogItem, VehicleInput } from '../ml/types';

export interface TcoUsageProfile {
  horizonYears: 3 | 5;
  annualKm: number;
  citySharePct: number; // 0..100
}

export interface TcoVehicleConfig {
  label: string;
  vehicle: VehicleInput;
  customPurchasePriceMad?: number | null;
  consoVilleL100?: number;
  consoAutorouteL100?: number;
  entretienAnnuelMad?: number;
  assuranceAnnuelleMad?: number;
}

export interface YearlyCumulativePoint {
  year: number;
  cumulativeCostMad: number;
  cumulativeDepreciationMad: number;
  cumulativeRunningMad: number;
  resaleValueMad: number;
}

export interface TcoResult {
  label: string;
  purchasePriceMad: number;
  resaleValueMad: number;
  depreciationMad: number;
  annualTsavaMad: number;
  tsavaTotalMad: number;
  blendedConsoL100: number;
  fuelPriceMad: number;
  annualFuelMad: number;
  fuelTotalMad: number;
  maintenanceTotalMad: number;
  insuranceTotalMad: number;
  totalNetTcoMad: number;
  monthlyTcoMad: number;
  costPerKmMad: number;
  yearlyCumulative: YearlyCumulativePoint[];
}

export function normalizeCarburant(carburant: string): string {
  const cleaned = carburant.trim().toLowerCase();
  const mapping: Record<string, string> = {
    diesel: 'Diesel',
    gazole: 'Diesel',
    gasoil: 'Diesel',
    essence: 'Essence',
    hybride: 'Hybride',
    hybrid: 'Hybride',
    électrique: 'Électrique',
    electrique: 'Électrique',
    electric: 'Électrique',
    ev: 'Électrique',
  };
  if (cleaned in mapping) {
    return mapping[cleaned];
  }
  throw new Error(`Carburant inconnu: ${carburant}`);
}

/**
 * Compute annual Moroccan TSAVA vignette (CGI Art. 260-15 and 262, 2026 scale).
 * Exact mirror of `compute_tsava_mad` in `ml-pipeline/src/config.py`.
 */
export function computeTsavaMad(puissanceFiscale: number, carburant: string): number {
  if (puissanceFiscale < 1) {
    throw new Error(`Puissance fiscale invalide: ${puissanceFiscale}`);
  }

  const fuel = normalizeCarburant(carburant);
  if (fuel === 'Hybride' || fuel === 'Électrique') {
    return 0;
  }

  if (fuel === 'Essence') {
    if (puissanceFiscale < 8) return 350;
    if (puissanceFiscale <= 10) return 650;
    if (puissanceFiscale <= 14) return 3000;
    return 8000;
  }

  if (fuel === 'Diesel') {
    if (puissanceFiscale < 8) return 700;
    if (puissanceFiscale <= 10) return 1500;
    if (puissanceFiscale <= 14) return 6000;
    return 20000;
  }

  throw new Error(`Carburant non supporté pour TSAVA: ${carburant}`);
}

export function findCatalogDefaults(
  marque: string,
  modele: string,
  carburant: string,
  artifact: ModelArtifact
): ReferenceCatalogItem {
  const exact = artifact.reference_catalog.find(
    (item) => item.marque === marque && item.modele === modele
  );

  // Adjust fuel consumption subtly if user switches fuel vs catalog default
  if (exact) {
    if (exact.carburant_defaut === carburant) {
      return exact;
    }
    const fuelShift =
      carburant === 'Hybride' ? -1.4 : carburant === 'Essence' && exact.carburant_defaut === 'Diesel' ? 1.5 : carburant === 'Diesel' && exact.carburant_defaut === 'Essence' ? -1.4 : 0;
    return {
      ...exact,
      conso_ville_l100: Math.max(3.6, Number((exact.conso_ville_l100 + fuelShift).toFixed(1))),
      conso_autoroute_l100: Math.max(3.5, Number((exact.conso_autoroute_l100 + fuelShift * 0.6).toFixed(1))),
    };
  }

  // Fallback defaults
  return {
    marque,
    modele,
    segment: 'Généraliste',
    carburant_defaut: carburant,
    boite_defaut: 'Automatique',
    puissance_fiscale: 7,
    prix_neuf_mad: 280_000,
    conso_ville_l100: carburant === 'Hybride' ? 4.6 : carburant === 'Diesel' ? 5.8 : 7.4,
    conso_autoroute_l100: carburant === 'Hybride' ? 5.2 : carburant === 'Diesel' ? 4.6 : 5.6,
    entretien_annuel_mad: 5_000,
    assurance_annuelle_mad: 5_500,
  };
}

export function computeTcoComparison(
  config: TcoVehicleConfig,
  usage: TcoUsageProfile,
  artifact: ModelArtifact
): TcoResult {
  const { horizonYears, annualKm, citySharePct } = usage;
  const catalogDefaults = findCatalogDefaults(
    config.vehicle.marque,
    config.vehicle.modele,
    config.vehicle.carburant,
    artifact
  );

  const mlPurchaseMad = predictMad(config.vehicle, artifact);
  const purchasePriceMad =
    config.customPurchasePriceMad != null && config.customPurchasePriceMad > 0
      ? Math.round(config.customPurchasePriceMad)
      : Math.round(mlPurchaseMad);

  const curve = predictDepreciationCurve(config.vehicle, artifact, annualKm, horizonYears);
  const resaleValueMad = Math.round(curve[horizonYears].predictedMad);
  const depreciationMad = purchasePriceMad - resaleValueMad;

  const annualTsavaMad = computeTsavaMad(
    config.vehicle.puissance_fiscale,
    config.vehicle.carburant
  );
  const tsavaTotalMad = annualTsavaMad * horizonYears;

  const cityShare = Math.min(Math.max(citySharePct, 0), 100) / 100;
  const highwayShare = 1 - cityShare;

  const consoVille = config.consoVilleL100 ?? catalogDefaults.conso_ville_l100;
  const consoAutoroute = config.consoAutorouteL100 ?? catalogDefaults.conso_autoroute_l100;
  const blendedConsoL100 = cityShare * consoVille + highwayShare * consoAutoroute;

  const fuelPriceMad =
    artifact.tco_rules_morocco.fuel_prices_mad[config.vehicle.carburant] ?? 12.2;
  const annualFuelMad = (annualKm / 100) * blendedConsoL100 * fuelPriceMad;
  const fuelTotalMad = Math.round(annualFuelMad * horizonYears);

  const annualMaintenance = config.entretienAnnuelMad ?? catalogDefaults.entretien_annuel_mad;
  const annualInsurance = config.assuranceAnnuelleMad ?? catalogDefaults.assurance_annuelle_mad;

  const maintenanceTotalMad = Math.round(annualMaintenance * horizonYears);
  const insuranceTotalMad = Math.round(annualInsurance * horizonYears);

  const totalNetTcoMad =
    depreciationMad + tsavaTotalMad + fuelTotalMad + maintenanceTotalMad + insuranceTotalMad;
  const monthlyTcoMad = Math.round(totalNetTcoMad / (horizonYears * 12));
  const totalKm = Math.max(annualKm * horizonYears, 1);
  const costPerKmMad = totalNetTcoMad / totalKm;

  const annualRunningMad =
    annualTsavaMad + annualFuelMad + annualMaintenance + annualInsurance;

  const yearlyCumulative: YearlyCumulativePoint[] = [];
  for (let year = 1; year <= horizonYears; year++) {
    const resaleY = Math.round(curve[year].predictedMad);
    const depY = purchasePriceMad - resaleY;
    const runY = Math.round(annualRunningMad * year);
    yearlyCumulative.push({
      year,
      cumulativeCostMad: depY + runY,
      cumulativeDepreciationMad: depY,
      cumulativeRunningMad: runY,
      resaleValueMad: resaleY,
    });
  }

  return {
    label: config.label,
    purchasePriceMad,
    resaleValueMad,
    depreciationMad,
    annualTsavaMad,
    tsavaTotalMad,
    blendedConsoL100,
    fuelPriceMad,
    annualFuelMad: Math.round(annualFuelMad),
    fuelTotalMad,
    maintenanceTotalMad,
    insuranceTotalMad,
    totalNetTcoMad,
    monthlyTcoMad,
    costPerKmMad,
    yearlyCumulative,
  };
}
