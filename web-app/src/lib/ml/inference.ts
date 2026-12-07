import type { FlatTree, ModelArtifact, PreprocessingSpec, VehicleInput } from './types';

export interface DepreciationPoint {
  yearOffset: number;
  annee: number;
  kilometrage: number;
  predictedMad: number;
  retentionPct: number;
}

/**
 * Encode a raw vehicle record into the exact numeric feature vector expected by the exported trees.
 * Mirrors `src/features.py` & `src/evaluator.py`.
 */
export function encodeVehicle(input: VehicleInput, preprocessing: PreprocessingSpec): Float64Array {
  const refYear = preprocessing.reference_year;
  const annee = Number(input.annee);
  const kilometrage = Number(input.kilometrage);
  const age = Math.max(refYear - annee, 0);
  const ageDenom = Math.max(age, 1);

  const numericMap: Record<string, number> = {
    annee,
    age_vehicule: age,
    kilometrage,
    km_par_an: kilometrage / ageDenom,
    puissance_fiscale: Number(input.puissance_fiscale),
    premiere_main: Number(input.premiere_main),
  };

  const out = new Float64Array(preprocessing.n_features);
  let cursor = 0;

  for (const numName of preprocessing.numeric_features) {
    out[cursor++] = numericMap[numName] ?? 0;
  }

  for (const catSpec of preprocessing.categorical_features) {
    const rawVal = String(input[catSpec.column] ?? '').trim();
    let matched = false;

    for (const category of catSpec.categories) {
      if (rawVal === category) {
        out[cursor++] = 1;
        matched = true;
      } else {
        out[cursor++] = 0;
      }
    }

    if (catSpec.has_infrequent_bucket) {
      out[cursor++] = matched ? 0 : 1;
    }
  }

  return out;
}

function evalFlatTree(tree: FlatTree, features: ArrayLike<number>, splitOp: '<' | '<='): number {
  const { feature, threshold, left, right, value } = tree;
  let node = 0;

  while (true) {
    const fIdx = feature[node];
    if (fIdx < 0) {
      return value[node];
    }
    const xVal = features[fIdx];
    const thr = threshold[node];
    const goLeft = splitOp === '<' ? xVal < thr : xVal <= thr;
    node = goLeft ? left[node] : right[node];
  }
}

/**
 * Predict log1p(prix_mad) from an encoded feature vector.
 */
export function predictLog(features: ArrayLike<number>, artifact: ModelArtifact): number {
  const splitOp: '<' | '<=' =
    artifact.split_operator ?? (artifact.model_type === 'xgboost' ? '<' : '<=');

  let total = artifact.base_score;
  const trees = artifact.trees;
  for (let i = 0; i < trees.length; i++) {
    total += evalFlatTree(trees[i], features, splitOp);
  }
  return total;
}

/**
 * Predict market price in MAD directly from a raw vehicle input.
 */
export function predictMad(input: VehicleInput, artifact: ModelArtifact): number {
  const encoded = encodeVehicle(input, artifact.preprocessing);
  const predLog = predictLog(encoded, artifact);
  return Math.expm1(predLog);
}

/**
 * Project residual value over `years` ahead at `annualKm` per year.
 * Consistent with `explain.py`: increasing vehicle age increments `age_vehicule`
 * (modeled via `annee = input.annee - t`) and accumulates `+ t * annualKm`.
 */
export function predictDepreciationCurve(
  input: VehicleInput,
  artifact: ModelArtifact,
  annualKm: number,
  years = 5
): DepreciationPoint[] {
  const points: DepreciationPoint[] = [];
  let baseMad = 0;

  for (let t = 0; t <= years; t++) {
    const projected: VehicleInput = {
      ...input,
      annee: input.annee - t,
      kilometrage: input.kilometrage + t * annualKm,
    };
    const predictedMad = predictMad(projected, artifact);
    if (t === 0) {
      baseMad = predictedMad;
    }
    const retentionPct = baseMad > 0 ? (predictedMad / baseMad) * 100 : 100;

    points.push({
      yearOffset: t,
      annee: input.annee - t,
      kilometrage: projected.kilometrage,
      predictedMad,
      retentionPct,
    });
  }

  return points;
}
