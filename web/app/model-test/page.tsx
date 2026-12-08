
"use client";

import { useEffect, useState } from "react";

import {
  ACTION_NAMES,
  FEATURE_NAMES,
  loadSnakeModel,
  predictSnake,
  type Prediction,
} from "../../lib/snake-inference";

const TEST_STATE = [
  0, 0, 0,
  0, 1, 0, 0,
  1, 0, 0, 1,
];

interface TestResult {
  prediction: Prediction;
  episodes: number;
  width: number;
  height: number;
}

export default function ModelTestPage() {
  const [result, setResult] =
    useState<TestResult | null>(null);

  const [error, setError] =
    useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;

    async function runTest() {
      try {
        const model = await loadSnakeModel();

        const prediction = predictSnake(
          TEST_STATE,
          model
        );

        if (!cancelled) {
          setResult({
            prediction,
            episodes: model.metadata.trained_episodes,
            width: model.metadata.board_width,
            height: model.metadata.board_height,
          });
        }
      } catch (err) {
        if (!cancelled) {
          setError(
            err instanceof Error
              ? err.message
              : "Unknown inference error"
          );
        }
      }
    }

    runTest();

    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <main
      style={{
        minHeight: "100vh",
        padding: "clamp(24px, 5vw, 70px)",
        background: "#f1eee5",
        color: "#191919",
        fontFamily: "monospace",
      }}
    >
      <p>THE SNAKE STUDIES / TEST 002</p>

      <h1
        style={{
          fontFamily: "Arial, sans-serif",
          fontSize: "clamp(32px, 6vw, 72px)",
          letterSpacing: "-0.06em",
          margin: "40px 0",
        }}
      >
        MODEL INFERENCE
      </h1>

      {error && (
        <p style={{ color: "#c93e2c" }}>
          ERROR: {error}
        </p>
      )}

      {!result && !error && (
        <p>Loading trained neural network...</p>
      )}

      {result && (
        <div style={{ maxWidth: 760 }}>
          <p style={{ color: "#187c65" }}>
            PASS — MODEL LOADED AND INFERENCE EXECUTED
          </p>

          <hr />

          <p>
            Training episodes: {result.episodes}
          </p>

          <p>
            Board: {result.width} × {result.height}
          </p>

          <h2>Input state</h2>

          <div
            style={{
              display: "grid",
              gridTemplateColumns:
                "repeat(auto-fit, minmax(165px, 1fr))",
              gap: 8,
            }}
          >
            {FEATURE_NAMES.map((name, index) => (
              <div
                key={name}
                style={{
                  padding: 12,
                  border: "1px solid #191919",
                  background:
                    TEST_STATE[index] === 1
                      ? "#ef6043"
                      : "transparent",
                }}
              >
                {name}: {TEST_STATE[index]}
              </div>
            ))}
          </div>

          <h2 style={{ marginTop: 45 }}>
            Predicted Q-values
          </h2>

          {result.prediction.qValues.map(
            (value, index) => (
              <p key={index}>
                {ACTION_NAMES[index]}:{" "}
                <strong>
                  {value.toFixed(10)}
                </strong>
              </p>
            )
          )}

          <hr />

          <h2>
            Selected action:{" "}
            {
              ACTION_NAMES[
                result.prediction.action
              ]
            }
          </h2>

          <p>
            Active hidden neurons:{" "}
            {
              result.prediction.hidden.filter(
                (value) => value > 0
              ).length
            }
            /64
          </p>

          <p style={{ marginTop: 45 }}>
            This page tests inference only.
            No training or gameplay is running.
          </p>
        </div>
      )}
    </main>
  );
}
