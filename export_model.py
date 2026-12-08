
import argparse
import json
import random
from pathlib import Path

import numpy as np

from snake_env import SnakeEnvironment


# ==========================================
# SNAKE AI - STAGE 8
# EXPORT NUMPY MODEL FOR BROWSER INFERENCE
# ==========================================

FEATURE_NAMES = [
    "danger_straight",
    "danger_right",
    "danger_left",
    "moving_left",
    "moving_right",
    "moving_up",
    "moving_down",
    "food_left",
    "food_right",
    "food_up",
    "food_down"
]

ACTION_NAMES = [
    "straight",
    "right",
    "left"
]

EXPECTED_SHAPES = {
    "W1": (11, 64),
    "b1": (64,),
    "W2": (64, 3),
    "b2": (3,)
}


# ==========================================
# 1. LOAD AND VALIDATE NUMPY MODEL
# ==========================================

def load_numpy_model(model_path):

    path = Path(model_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    with np.load(path, allow_pickle=False) as data:

        weights = {}

        for name, expected_shape in EXPECTED_SHAPES.items():

            array = np.asarray(
                data[name],
                dtype=np.float64
            )

            if array.shape != expected_shape:
                raise ValueError(
                    f"{name}: expected {expected_shape}, "
                    f"received {array.shape}"
                )

            if not np.all(np.isfinite(array)):
                raise ValueError(
                    f"{name} contains non-finite values."
                )

            weights[name] = array.copy()

        metadata = {
            "board_width": int(data["board_width"]),
            "board_height": int(data["board_height"]),
            "trained_episodes": int(data["episodes"])
        }

    return weights, metadata


# ==========================================
# 2. ORIGINAL NUMPY FORWARD PROPAGATION
# ==========================================

def predict_numpy(state, weights):

    x = np.asarray(state, dtype=np.float64)

    hidden = np.maximum(
        0.0,
        x @ weights["W1"] + weights["b1"]
    )

    q_values = (
        hidden @ weights["W2"]
        + weights["b2"]
    )

    return q_values


# ==========================================
# 3. PURE PYTHON FORWARD PROPAGATION
# ==========================================

def predict_from_json(state, model):

    parameters = model["weights"]

    W1 = parameters["W1"]
    b1 = parameters["b1"]

    W2 = parameters["W2"]
    b2 = parameters["b2"]

    # Input -> Hidden layer
    hidden = []

    for j in range(64):

        value = b1[j]

        for i in range(11):
            value += state[i] * W1[i][j]

        hidden.append(max(0.0, value))

    # Hidden -> Output layer
    q_values = []

    for k in range(3):

        value = b2[k]

        for j in range(64):
            value += hidden[j] * W2[j][k]

        q_values.append(value)

    return np.asarray(q_values)


# ==========================================
# 4. PREPARE TEST STATES
# ==========================================

def generate_test_states(width, height):

    states = []

    # All-zero state
    states.append([0] * 11)

    # Single-feature states
    for index in range(11):

        state = [0] * 11
        state[index] = 1

        states.append(state)

    # Real Snake environment states
    rng = random.Random(42)

    for seed in (100, 200, 300):

        env = SnakeEnvironment(
            width=width,
            height=height,
            seed=seed
        )

        state = env.reset()

        for _ in range(50):

            states.append(state.copy())

            action = rng.randrange(3)

            state, reward, done = env.step(
                action
            )

            if done:
                break

    return states


# ==========================================
# 5. EXPORT MODEL TO JSON
# ==========================================

def export_model(model_path, output_path):

    weights, metadata = load_numpy_model(
        model_path
    )

    model = {
        "format": "snake-dqn-numpy-v1",

        "architecture": {
            "input_size": 11,
            "hidden_size": 64,
            "output_size": 3,
            "hidden_activation": "relu",
            "output_activation": "linear"
        },

        "features": FEATURE_NAMES,
        "actions": ACTION_NAMES,

        "metadata": metadata,

        "weights": {
            name: array.tolist()
            for name, array in weights.items()
        }
    }

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            model,
            file,
            separators=(",", ":"),
            allow_nan=False
        )

    # Read the actual exported JSON back
    with output_path.open(
        "r",
        encoding="utf-8"
    ) as file:

        exported_model = json.load(file)

    # ======================================
    # 6. VERIFY PREDICTION EQUIVALENCE
    # ======================================

    test_states = generate_test_states(
        metadata["board_width"],
        metadata["board_height"]
    )

    maximum_error = 0.0

    for state in test_states:

        original_q = predict_numpy(
            state,
            weights
        )

        exported_q = predict_from_json(
            state,
            exported_model
        )

        difference = np.max(
            np.abs(original_q - exported_q)
        )

        maximum_error = max(
            maximum_error,
            float(difference)
        )

        if not np.allclose(
            original_q,
            exported_q,
            rtol=1e-9,
            atol=1e-9
        ):
            raise AssertionError(
                "Exported model prediction mismatch."
            )

    print("\nSNAKE AI - MODEL EXPORT")
    print("=" * 45)

    print(f"Source model: {model_path}")
    print(f"Exported JSON: {output_path}")

    print(
        f"Training episodes: "
        f"{metadata['trained_episodes']}"
    )

    print(
        f"Board: "
        f"{metadata['board_width']} x "
        f"{metadata['board_height']}"
    )

    print(
        f"Validation states: {len(test_states)}"
    )

    print(
        f"Maximum prediction difference: "
        f"{maximum_error:.12f}"
    )

    print("\nPASS: Model structure validated")
    print("PASS: JSON exported successfully")
    print("PASS: Predictions match NumPy")

    print("\nMODEL EXPORT COMPLETED")


# ==========================================
# 7. COMMAND LINE
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="Export Snake DQN model to JSON"
    )

    parser.add_argument(
        "--model",
        default=(
            "artifacts/rewards_v2_500/"
            "snake_model.npz"
        )
    )

    parser.add_argument(
        "--output",
        default=(
            "web/public/models/"
            "snake-dqn-v2.json"
        )
    )

    args = parser.parse_args()

    export_model(
        model_path=args.model,
        output_path=args.output
    )


if __name__ == "__main__":
    main()
