
"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";

import {
  ACTION_NAMES,
  FEATURE_NAMES,
  loadSnakeModel,
  predictSnake,
  type Prediction,
  type SnakeAction,
  type SnakeModel,
} from "../../lib/snake-inference";

import {
  BrowserSnakeEnvironment,
  type EndReason,
  type Point,
} from "../../lib/snake-environment";

import styles from "./play.module.css";

type GameStatus =
  | "loading"
  | "playing"
  | "paused"
  | "finished"
  | "error";

interface GameFrame {
  snake: Point[];
  food: Point | null;
  score: number;
  steps: number;
  state: number[];
  prediction: Prediction;
  lastAction: SnakeAction | null;
  lastReward: number;
  reason: EndReason;
}

function keyOf(point: Point): string {
  return `${point.x},${point.y}`;
}

function snapshot(
  env: BrowserSnakeEnvironment,
  model: SnakeModel,
  steps: number,
  lastAction: SnakeAction | null = null,
  lastReward = 0
): GameFrame {
  const state = env.getState();

  return {
    snake: env.snake.map((part) => ({ ...part })),
    food: env.food ? { ...env.food } : null,
    score: env.score,
    steps,
    state,
    prediction: predictSnake(state, model),
    lastAction,
    lastReward,
    reason: env.terminationReason,
  };
}

export default function PlayPage() {
  const environmentRef =
    useRef<BrowserSnakeEnvironment | null>(null);

  const stepsRef = useRef(0);

  const [model, setModel] =
    useState<SnakeModel | null>(null);

  const [frame, setFrame] =
    useState<GameFrame | null>(null);

  const [status, setStatus] =
    useState<GameStatus>("loading");

  const [speed, setSpeed] = useState(140);
  const [error, setError] = useState<string | null>(null);

  // ========================================
  // LOAD MODEL AND CREATE ENVIRONMENT
  // ========================================

  useEffect(() => {
    let cancelled = false;

    async function initialize() {
      try {
        const loaded = await loadSnakeModel();

        if (cancelled) return;

        const env = new BrowserSnakeEnvironment(
          loaded.metadata.board_width,
          loaded.metadata.board_height
        );

        environmentRef.current = env;
        stepsRef.current = 0;

        setModel(loaded);
        setFrame(snapshot(env, loaded, 0));
        setStatus("playing");
      } catch (err) {
        if (cancelled) return;

        setError(
          err instanceof Error
            ? err.message
            : "Failed to load model"
        );

        setStatus("error");
      }
    }

    initialize();

    return () => {
      cancelled = true;
    };
  }, []);

  // ========================================
  // AUTOMATIC AI GAME LOOP
  // ========================================

  useEffect(() => {
    if (status !== "playing" || !model) {
      return;
    }

    const timer = window.setInterval(() => {
      const env = environmentRef.current;

      if (!env || env.done) return;

      const currentState = env.getState();

      const prediction = predictSnake(
        currentState,
        model
      );

      const action = prediction.action;

      const result = env.step(action);

      stepsRef.current += 1;

      setFrame(
        snapshot(
          env,
          model,
          stepsRef.current,
          action,
          result.reward
        )
      );

      if (result.done) {
        setStatus("finished");
      }
    }, speed);

    return () => {
      window.clearInterval(timer);
    };
  }, [model, speed, status]);

  // ========================================
  // GAME CONTROLS
  // ========================================

  function restartGame() {
    const env = environmentRef.current;

    if (!env || !model) return;

    env.reset();
    stepsRef.current = 0;

    setFrame(snapshot(env, model, 0));
    setStatus("playing");
  }

  function togglePause() {
    if (status === "playing") {
      setStatus("paused");
    } else if (status === "paused") {
      setStatus("playing");
    }
  }

  const boardWidth = model?.metadata.board_width ?? 12;
  const boardHeight = model?.metadata.board_height ?? 12;

  const snakeCells = new Set(
    frame?.snake.map(keyOf) ?? []
  );

  const headKey = frame
    ? keyOf(frame.snake[0])
    : "";

  const foodKey = frame?.food
    ? keyOf(frame.food)
    : "";

  const statusLabel = {
    loading: "LOADING MODEL",
    playing: "AI IN MOTION",
    paused: "PAUSED",
    finished: "GAME ENDED",
    error: "MODEL ERROR",
  }[status];

  return (
    <main className={styles.page}>
      <header className={styles.header}>
        <Link href="/" className={styles.brand}>
          <span className={styles.mark} aria-hidden="true">
            ■ □
            <br />
            □ ■
          </span>
          SNAKE / STUDIES
        </Link>

        <span className={styles.headerNote}>
          EXHIBIT 002 — AUTONOMOUS MOVEMENT
        </span>
      </header>

      <section className={styles.intro}>
        <p className={styles.kicker}>
          A MACHINE LEARNS TO MOVE / 2026
        </p>

        <h1>
          WATCH IT
          <br />
          <em>THINK.</em>
        </h1>

        <p className={styles.introText}>
          No keyboard. No scripted route. Every turn is
          chosen by a neural network trained through
          experience.
        </p>
      </section>

      <div className={styles.layout}>
        <section className={styles.gameSection}>
          <div className={styles.sectionHead}>
            <span>FIG. 02 / LIVE SNAKE</span>
            <span className={styles.status} aria-live="polite">
              {statusLabel}
            </span>
          </div>

          <div className={styles.boardFrame}>
            <div
              className={styles.board}
              style={{
                gridTemplateColumns:
                  `repeat(${boardWidth}, minmax(0, 1fr))`,
              }}
              role="img"
              aria-label={`Snake AI board. Score ${
                frame?.score ?? 0
              }. ${statusLabel}.`}
            >
              {Array.from({
                length: boardWidth * boardHeight,
              }).map((_, index) => {
                const x = index % boardWidth;
                const y = Math.floor(index / boardWidth);

                const key = `${x},${y}`;
                const isHead = key === headKey;
                const isSnake = snakeCells.has(key);
                const isFood = key === foodKey;

                return (
                  <div
                    key={key}
                    className={`${styles.cell} ${
                      (x + y) % 2 === 0
                        ? styles.dark
                        : styles.light
                    }`}
                  >
                    {isSnake && (
                      <span
                        className={
                          isHead
                            ? styles.snakeHead
                            : styles.snakeBody
                        }
                      />
                    )}

                    {isFood && (
                      <span className={styles.food} />
                    )}
                  </div>
                );
              })}
            </div>

            {status === "finished" && (
              <div className={styles.gameOverlay}>
                <span>END OF MOVEMENT</span>
                <strong>
                  {frame?.reason === "board_full"
                    ? "PERFECT."
                    : "GAME OVER."}
                </strong>
                <span>
                  FINAL SCORE / {frame?.score ?? 0}
                </span>
                <button onClick={restartGame}>
                  PLAY AGAIN ↗
                </button>
              </div>
            )}

            {status === "loading" && (
              <div className={styles.gameOverlay}>
                <strong>LOADING.</strong>
              </div>
            )}

            {status === "error" && (
              <div className={styles.gameOverlay}>
                <strong>ERROR.</strong>
                <span>{error}</span>
              </div>
            )}
          </div>

          <div className={styles.controls}>
            <button
              onClick={togglePause}
              disabled={
                status !== "playing" &&
                status !== "paused"
              }
            >
              {status === "paused"
                ? "▶ RESUME"
                : "Ⅱ PAUSE"}
            </button>

            <button
              onClick={restartGame}
              disabled={!model}
            >
              ↻ RESTART
            </button>

            <label className={styles.speedControl}>
              SPEED
              <select
                value={speed}
                onChange={(event) =>
                  setSpeed(Number(event.target.value))
                }
              >
                <option value={300}>SLOW</option>
                <option value={140}>NORMAL</option>
                <option value={60}>FAST</option>
              </select>
            </label>
          </div>

          <p className={styles.caption}>
            The checkerboard is live. Each movement is
            selected from the trained model&apos;s
            predicted Q-values.
          </p>
        </section>

        <aside className={styles.information}>
          <div className={styles.sectionHead}>
            <span>THE EXPERIMENT / LIVE</span>
            <span>NO. 002</span>
          </div>

          <div className={styles.bigScore}>
            <span>FOOD COLLECTED</span>
            <strong>
              {String(frame?.score ?? 0).padStart(2, "0")}
            </strong>
            <span>
              {frame?.steps ?? 0} MOVEMENTS
            </span>
          </div>

          <div className={styles.networkHeader}>
            <span>THE DECISION</span>
            <strong>
              {status === "finished"
                ? "END"
                : frame
                  ? ACTION_NAMES[frame.prediction.action]
                  : "—"}
            </strong>
          </div>

          <div className={styles.qValues}>
            {ACTION_NAMES.map((name, index) => {
              const selected =
                status !== "finished" &&
                frame?.prediction.action === index;

              return (
                <div
                  key={name}
                  className={
                    selected ? styles.selectedQ : ""
                  }
                >
                  <span>
                    0{index + 1} / {name}
                  </span>

                  <strong>
                    {frame
                      ? frame.prediction.qValues[
                          index
                        ].toFixed(3)
                      : "—"}
                  </strong>
                </div>
              );
            })}
          </div>

          <div className={styles.observationHeader}>
            <span>ELEVEN OBSERVATIONS</span>
            <span>
              {
                frame?.state.filter(
                  (value) => value === 1
                ).length ?? 0
              } ACTIVE
            </span>
          </div>

          <div className={styles.features}>
            {FEATURE_NAMES.map((name, index) => (
              <div
                key={name}
                className={
                  frame?.state[index] === 1
                    ? styles.activeFeature
                    : ""
                }
              >
                <span>{name}</span>
                <strong>
                  {frame?.state[index] ?? 0}
                </strong>
              </div>
            ))}
          </div>

          <p className={styles.note}>
            11 INPUTS → 64 HIDDEN NEURONS → 3 ACTIONS.
            THE NETWORK RUNS LOCALLY IN YOUR BROWSER.
            NO TRAINING OCCURS DURING PLAYBACK.
          </p>
        </aside>
      </div>

      <footer className={styles.footer}>
        <Link href="/">← BACK TO THE STUDY</Link>
        <span>THE ART OF LEARNING / LIVE EXPERIMENT</span>
      </footer>
    </main>
  );
}
