export type DatasetKey = "vortex_spiral" | "two_moons" | "eight_gaussians" | "checkerboard";
export type FlowOptKey = "muon" | "adamw";
export type TabId = "landscape" | "dag" | "flow";

export interface LinearWeights {
  w: number[][];
  b: number[] | null;
}

export interface FlowWeights {
  data_dim: number;
  hidden_dim: number;
  time_dim: number;
  freqs: number[];
  in_proj: LinearWeights;
  hidden_layers: LinearWeights[];
  out_proj: LinearWeights;
}

export interface FlowCheckpoint {
  weights: FlowWeights;
  loss_curve: number[];
  straightness: number;
}

export interface FlowDatasetBundle {
  target_points: [number, number][];
  checkpoints: Record<FlowOptKey, FlowCheckpoint>;
}

export interface PcaPoint {
  x: number;
  y: number;
  loss: number;
}

export interface PcaLandscapeData {
  grid_n: number;
  bounds: {
    xmin: number;
    xmax: number;
    ymin: number;
    ymax: number;
  };
  z: number[][];
  trajectories: Record<"SGD" | "AdamW" | "Muon", PcaPoint[]>;
}

export interface VortexArtifacts {
  version: string;
  flow_models: Record<DatasetKey, FlowDatasetBundle>;
  pca_landscape: PcaLandscapeData;
}
