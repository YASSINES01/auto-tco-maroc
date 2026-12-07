import type { ModelArtifact, ReferenceCatalogItem, VehicleInput } from './ml/types';

export function formatMad(value: number, showDecimals = false): string {
  const rounded = showDecimals ? value : Math.round(value);
  const formatted = new Intl.NumberFormat('fr-FR', {
    minimumFractionDigits: showDecimals ? 2 : 0,
    maximumFractionDigits: showDecimals ? 2 : 0,
  }).format(rounded);
  return `${formatted} MAD`;
}

export function formatSignedMad(value: number): string {
  const rounded = Math.round(value);
  const prefix = rounded > 0 ? '+' : '';
  const formatted = new Intl.NumberFormat('fr-FR', {
    maximumFractionDigits: 0,
  }).format(rounded);
  return `${prefix}${formatted} MAD`;
}

export function formatNumber(value: number, decimals = 0): string {
  return new Intl.NumberFormat('fr-FR', {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  }).format(value);
}

export interface ArtifactOptions {
  brands: string[];
  modelsByBrand: Record<string, string[]>;
  fuels: string[];
  gearboxes: string[];
  cities: string[];
}

export function extractArtifactOptions(artifact: ModelArtifact): ArtifactOptions {
  const cats = artifact.preprocessing.categorical_features;
  const getCats = (col: string): string[] =>
    cats.find((c) => c.column === col)?.categories ?? [];

  const brandsFromCatalog = Array.from(
    new Set(artifact.reference_catalog.map((item) => item.marque))
  );
  const brandsFromModel = getCats('marque');
  const brands = brandsFromModel.length > 0 ? brandsFromModel : brandsFromCatalog;

  const modelsByBrand: Record<string, string[]> = {};
  for (const b of brands) {
    modelsByBrand[b] = [];
  }

  for (const item of artifact.reference_catalog) {
    if (!modelsByBrand[item.marque]) {
      modelsByBrand[item.marque] = [];
    }
    if (!modelsByBrand[item.marque].includes(item.modele)) {
      modelsByBrand[item.marque].push(item.modele);
    }
  }

  // Fallback if any model in artifact preprocessing isn't in reference_catalog
  const allKnownCatalogModels = new Set(artifact.reference_catalog.map((i) => i.modele));
  for (const m of getCats('modele')) {
    if (!allKnownCatalogModels.has(m)) {
      const firstBrand = brands[0] ?? 'Autre';
      modelsByBrand[firstBrand] = [...(modelsByBrand[firstBrand] ?? []), m];
    }
  }

  for (const b of Object.keys(modelsByBrand)) {
    modelsByBrand[b].sort((a, bName) => a.localeCompare(bName, 'fr'));
  }

  return {
    brands: [...brands].sort((a, b) => a.localeCompare(b, 'fr')),
    modelsByBrand,
    fuels: getCats('carburant').length > 0 ? getCats('carburant') : ['Diesel', 'Essence', 'Hybride'],
    gearboxes: getCats('boite').length > 0 ? getCats('boite') : ['Automatique', 'Manuelle'],
    cities: getCats('ville').length > 0 ? getCats('ville') : ['Casablanca', 'Rabat', 'Marrakech', 'Tanger', 'Fès', 'Agadir'],
  };
}

export function applyModelDefaults(
  marque: string,
  modele: string,
  current: VehicleInput,
  catalog: ReferenceCatalogItem[]
): VehicleInput {
  const match = catalog.find((c) => c.marque === marque && c.modele === modele);
  if (!match) {
    return { ...current, marque, modele };
  }
  return {
    ...current,
    marque,
    modele,
    carburant: match.carburant_defaut,
    boite: match.boite_defaut,
    puissance_fiscale: match.puissance_fiscale,
  };
}
