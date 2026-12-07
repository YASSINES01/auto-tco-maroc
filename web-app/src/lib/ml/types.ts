export type Carburant = 'Diesel' | 'Essence' | 'Hybride' | 'Électrique';
export type Boite = 'Manuelle' | 'Automatique';

export interface VehicleInput {
  marque: string;
  modele: string;
  annee: number;
  kilometrage: number;
  carburant: Carburant | string;
  boite: Boite | string;
  puissance_fiscale: number;
  ville: string;
  premiere_main: number;
}

export interface CategoricalFeatureSpec {
  column: keyof VehicleInput;
  group: string;
  categories: string[];
  has_infrequent_bucket: boolean;
  handle_unknown: string;
  feature_names: string[];
}

export interface PreprocessingSpec {
  reference_year: number;
  numeric_features: string[];
  categorical_features: CategoricalFeatureSpec[];
  feature_names: string[];
  feature_groups: Record<string, string>;
  n_features: number;
}

export interface FlatTree {
  feature: number[];
  threshold: number[];
  left: number[];
  right: number[];
  value: number[];
  cover: number[];
}

export interface CvMetricStat {
  mean: number;
  std: number;
}

export interface CvModelMetrics {
  rmse_mad: CvMetricStat;
  mae_mad: CvMetricStat;
  medae_mad: CvMetricStat;
  r2: CvMetricStat;
  mape_pct: CvMetricStat;
}

export interface CvMetricsSummary {
  n_splits: number;
  n_samples: number;
  target_transform: string;
  champion_model: string;
  champion_type: 'xgboost' | 'lightgbm';
  models: Record<string, CvModelMetrics>;
}

export interface GlobalShapGroup {
  group: string;
  mean_abs_shap_log: number;
  importance_pct: number;
}

export interface TsavaBracket {
  min_cv?: number;
  max_cv: number | null;
  amount_mad: number;
}

export interface TcoRulesMorocco {
  reference_year: number;
  currency: string;
  fuel_prices_mad: Record<string, number>;
  default_annual_km: number;
  default_city_share: number;
  default_highway_share: number;
  tsava_2026_scale: Record<string, TsavaBracket[]>;
}

export interface ReferenceCatalogItem {
  marque: string;
  modele: string;
  segment: string;
  carburant_defaut: Carburant | string;
  boite_defaut: Boite | string;
  puissance_fiscale: number;
  prix_neuf_mad: number;
  conso_ville_l100: number;
  conso_autoroute_l100: number;
  entretien_annuel_mad: number;
  assurance_annuelle_mad: number;
}

export interface ParitySample {
  input: VehicleInput;
  python_pred_log: number;
  python_pred_mad: number;
  shap_expected_value: number;
  shap_groups_log: Record<string, number>;
}

export interface ModelArtifact {
  schema_version: string;
  model_type: 'xgboost' | 'lightgbm';
  split_operator?: '<' | '<=';
  target_transform: 'log1p';
  base_score: number;
  preprocessing: PreprocessingSpec;
  trees: FlatTree[];
  cv_metrics: CvMetricsSummary;
  global_shap_groups: GlobalShapGroup[];
  tco_rules_morocco: TcoRulesMorocco;
  reference_catalog: ReferenceCatalogItem[];
  parity_samples: ParitySample[];
}
