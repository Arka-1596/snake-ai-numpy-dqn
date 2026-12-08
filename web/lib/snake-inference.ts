
/**
 * SNAKE AI - STAGE 8.2
 * Browser neural-network inference.
 *
 * Architecture: 11 -> 64 -> 3
 * No TensorFlow, PyTorch, or external ML library.
 */

export const FEATURE_NAMES = [
  "Danger straight",
  "Danger right",
  "Danger left",
  "Moving left",
  "Moving right",
  "Moving up",
  "Moving down",
  "Food left",
  "Food right",
  "Food up",
  "Food down",
] as const;

export const ACTION_NAMES = [
  "Straight",
  "Right",
  "Left",
] as const;

export type SnakeAction = 0 | 1 | 2;

export type SnakeState = readonly number[];

export interface SnakeModel {
  format: string;

  architecture: {
    input_size: number;
    hidden_size: number;
    output_size: number;
  };

  metadata: {
    board_width: number;
    board_height: number;
    trained_episodes: number;
  };

  weights: {
    W1: number[][];
    b1: number[];
    W2: number[][];
    b2: number[];
  };
}

export interface Prediction {
  hidden: number[];
  qValues: [number, number, number];
  action: SnakeAction;
}

// ==========================================
// 1. VALIDATION HELPERS
// ==========================================

function isObject(
  value: unknown
): value is Record<string, unknown> {
  return (
    typeof value === "object" &&
    value !== null &&
    !Array.isArray(value)
  );
}

function readVector(
  value: unknown,
  name: string,
  length: number
): number[] {
  if (
    !Array.isArray(value) ||
    value.length !== length ||
    !value.every(
      (item) =>
        typeof item === "number" &&
        Number.isFinite(item)
    )
  ) {
    throw new Error(
      `Invalid ${name}: expected ${length} finite numbers`
    );
  }

  return value as number[];
}

function readMatrix(
  value: unknown,
  name: string,
  rows: number,
  columns: number
): number[][] {
  if (
    !Array.isArray(value) ||
    value.length !== rows
  ) {
    throw new Error(
      `Invalid ${name}: expected ${rows} rows`
    );
  }

  return value.map((row, index) =>
    readVector(
      row,
      `${name}[${index}]`,
      columns
    )
  );
}

// ==========================================
// 2. VALIDATE EXPORTED MODEL
// ==========================================

export function parseSnakeModel(
  raw: unknown
): SnakeModel {
  if (!isObject(raw)) {
    throw new Error("Invalid model JSON");
  }

  if (raw.format !== "snake-dqn-numpy-v1") {
    throw new Error(
      "Unsupported model format"
    );
  }

  if (
    !isObject(raw.architecture) ||
    raw.architecture.input_size !== 11 ||
    raw.architecture.hidden_size !== 64 ||
    raw.architecture.output_size !== 3
  ) {
    throw new Error(
      "Expected neural network architecture 11 -> 64 -> 3"
    );
  }

  if (
    !isObject(raw.metadata) ||
    !Number.isInteger(raw.metadata.board_width) ||
    !Number.isInteger(raw.metadata.board_height) ||
    !Number.isInteger(raw.metadata.trained_episodes)
  ) {
    throw new Error(
      "Missing or invalid model metadata"
    );
  }

  if (!isObject(raw.weights)) {
    throw new Error("Model weights are missing");
  }

  const weights = {
    W1: readMatrix(raw.weights.W1, "W1", 11, 64),
    b1: readVector(raw.weights.b1, "b1", 64),
    W2: readMatrix(raw.weights.W2, "W2", 64, 3),
    b2: readVector(raw.weights.b2, "b2", 3),
  };

  return {
    format: "snake-dqn-numpy-v1",

    architecture: {
      input_size: 11,
      hidden_size: 64,
      output_size: 3,
    },

    metadata: {
      board_width: raw.metadata.board_width as number,
      board_height: raw.metadata.board_height as number,
      trained_episodes:
        raw.metadata.trained_episodes as number,
    },

    weights,
  };
}

// ==========================================
// 3. LOAD MODEL FROM PUBLIC DIRECTORY
// ==========================================

export async function loadSnakeModel(
  url = "/models/snake-dqn-v2.json"
): Promise<SnakeModel> {
  const response = await fetch(url);

  if (!response.ok) {
    throw new Error(
      `Could not load model: HTTP ${response.status}`
    );
  }

  const raw: unknown = await response.json();

  return parseSnakeModel(raw);
}

// ==========================================
// 4. RELU ACTIVATION
// ==========================================

function relu(value: number): number {
  return Math.max(0, value);
}

// ==========================================
// 5. FORWARD PROPAGATION
// ==========================================

export function predictSnake(
  state: SnakeState,
  model: SnakeModel
): Prediction {
  if (
    state.length !== 11 ||
    !state.every(
      (value) =>
        typeof value === "number" &&
        Number.isFinite(value)
    )
  ) {
    throw new Error(
      "Snake state must contain 11 finite numbers"
    );
  }

  const { W1, b1, W2, b2 } = model.weights;

  // ========================================
  // INPUT -> HIDDEN LAYER
  // ========================================

  const hidden: number[] = new Array(64);

  for (let j = 0; j < 64; j++) {
    let value = b1[j];

    for (let i = 0; i < 11; i++) {
      value += state[i] * W1[i][j];
    }

    hidden[j] = relu(value);
  }

  // ========================================
  // HIDDEN -> OUTPUT LAYER
  // ========================================

  const qValues: [number, number, number] = [
    0,
    0,
    0,
  ];

  for (let k = 0; k < 3; k++) {
    let value = b2[k];

    for (let j = 0; j < 64; j++) {
      value += hidden[j] * W2[j][k];
    }

    qValues[k] = value;
  }

  // ========================================
  // CHOOSE HIGHEST Q-VALUE
  // ========================================

  let action: SnakeAction = 0;

  if (qValues[1] > qValues[action]) {
    action = 1;
  }

  if (qValues[2] > qValues[action]) {
    action = 2;
  }

  return {
    hidden,
    qValues,
    action,
  };
}
