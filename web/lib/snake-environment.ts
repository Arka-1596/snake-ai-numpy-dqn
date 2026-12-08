
import type {
  SnakeAction,
  SnakeState,
} from "./snake-inference";

export interface Point {
  x: number;
  y: number;
}

export type EndReason =
  | "collision"
  | "starvation"
  | "board_full"
  | null;

export interface StepResult {
  state: number[];
  reward: number;
  done: boolean;
}

const UP: Point = { x: 0, y: -1 };
const DOWN: Point = { x: 0, y: 1 };
const LEFT: Point = { x: -1, y: 0 };
const RIGHT: Point = { x: 1, y: 0 };

const FOOD_REWARD = 10;
const COLLISION_PENALTY = -10;
const STEP_PENALTY = -0.01;
const CLOSER_REWARD = 0.15;
const FARTHER_PENALTY = -0.15;
const REVISIT_PENALTY = -0.20;
const STARVATION_MULTIPLIER = 40;

function samePoint(a: Point, b: Point): boolean {
  return a.x === b.x && a.y === b.y;
}

function pointKey(point: Point): string {
  return `${point.x},${point.y}`;
}

export class BrowserSnakeEnvironment {
  readonly width: number;
  readonly height: number;

  snake: Point[] = [];
  direction: Point = RIGHT;
  food: Point | null = null;

  score = 0;
  done = false;
  movesWithoutFood = 0;
  terminationReason: EndReason = null;

  private visitedSinceFood = new Set<string>();
  private readonly random: () => number;

  constructor(
    width = 12,
    height = 12,
    random: () => number = Math.random
  ) {
    if (
      !Number.isInteger(width) ||
      !Number.isInteger(height) ||
      width < 5 ||
      height < 5
    ) {
      throw new Error(
        "Board dimensions must be integers of at least 5"
      );
    }

    this.width = width;
    this.height = height;
    this.random = random;

    this.reset();
  }

  // ========================================
  // 1. RESET GAME
  // ========================================

  reset(): SnakeState {
    const centerX = Math.floor(this.width / 2);
    const centerY = Math.floor(this.height / 2);

    this.snake = [
      { x: centerX, y: centerY },
      { x: centerX - 1, y: centerY },
      { x: centerX - 2, y: centerY },
    ];

    this.direction = RIGHT;
    this.score = 0;
    this.done = false;
    this.movesWithoutFood = 0;
    this.terminationReason = null;

    this.visitedSinceFood = new Set([
      pointKey(this.snake[0]),
    ]);

    this.food = this.spawnFood();

    return this.getState();
  }

  // ========================================
  // 2. GENERATE FOOD
  // ========================================

  private spawnFood(): Point | null {
    const occupied = new Set(
      this.snake.map(pointKey)
    );

    const available: Point[] = [];

    for (let x = 0; x < this.width; x++) {
      for (let y = 0; y < this.height; y++) {
        const point = { x, y };

        if (!occupied.has(pointKey(point))) {
          available.push(point);
        }
      }
    }

    if (available.length === 0) {
      return null;
    }

    const value = this.random();

    if (value < 0 || value >= 1) {
      throw new Error(
        "Random generator must return a value in [0, 1)"
      );
    }

    return available[
      Math.floor(value * available.length)
    ];
  }

  // ========================================
  // 3. RELATIVE TURNING
  // ========================================

  private turn(
    direction: Point,
    action: SnakeAction
  ): Point {
    const { x, y } = direction;

    if (action === 0) {
      return direction;
    }

    if (action === 1) {
      return { x: -y, y: x };
    }

    return { x: y, y: -x };
  }

  // ========================================
  // 4. COLLISION DETECTION
  // ========================================

  private isCollision(point: Point): boolean {
    if (
      point.x < 0 ||
      point.x >= this.width ||
      point.y < 0 ||
      point.y >= this.height
    ) {
      return true;
    }

    const eating =
      this.food !== null &&
      samePoint(point, this.food);

    const body = eating
      ? this.snake
      : this.snake.slice(0, -1);

    return body.some((part) =>
      samePoint(part, point)
    );
  }

  // ========================================
  // 5. FOOD DISTANCE
  // ========================================

  private foodDistance(point: Point): number {
    if (this.food === null) {
      return 0;
    }

    return (
      Math.abs(point.x - this.food.x) +
      Math.abs(point.y - this.food.y)
    );
  }

  // ========================================
  // 6. GENERATE 11 INPUT FEATURES
  // ========================================

  getState(): number[] {
    const head = this.snake[0];

    const straight = this.direction;
    const right = this.turn(this.direction, 1);
    const left = this.turn(this.direction, 2);

    const nextPoint = (direction: Point): Point => ({
      x: head.x + direction.x,
      y: head.y + direction.y,
    });

    const dangerStraight = Number(
      this.isCollision(nextPoint(straight))
    );

    const dangerRight = Number(
      this.isCollision(nextPoint(right))
    );

    const dangerLeft = Number(
      this.isCollision(nextPoint(left))
    );

    const food = this.food;

    return [
      dangerStraight,
      dangerRight,
      dangerLeft,

      Number(samePoint(this.direction, LEFT)),
      Number(samePoint(this.direction, RIGHT)),
      Number(samePoint(this.direction, UP)),
      Number(samePoint(this.direction, DOWN)),

      Number(food !== null && food.x < head.x),
      Number(food !== null && food.x > head.x),
      Number(food !== null && food.y < head.y),
      Number(food !== null && food.y > head.y),
    ];
  }

  // ========================================
  // 7. EXECUTE ONE ACTION
  // ========================================

  step(action: SnakeAction): StepResult {
    if (this.done) {
      throw new Error(
        "Game ended. Call reset() first."
      );
    }

    if (action !== 0 && action !== 1 && action !== 2) {
      throw new Error("Invalid Snake action");
    }

    this.direction = this.turn(
      this.direction,
      action
    );

    const head = this.snake[0];

    const newHead: Point = {
      x: head.x + this.direction.x,
      y: head.y + this.direction.y,
    };

    // Collision
    if (this.isCollision(newHead)) {
      this.done = true;
      this.terminationReason = "collision";

      return {
        state: this.getState(),
        reward: COLLISION_PENALTY,
        done: true,
      };
    }

    const oldDistance = this.foodDistance(head);
    const newDistance = this.foodDistance(newHead);

    const eating =
      this.food !== null &&
      samePoint(newHead, this.food);

    this.snake.unshift(newHead);

    let reward: number;

    // Food collected
    if (eating) {
      this.score += 1;
      this.movesWithoutFood = 0;
      reward = FOOD_REWARD;

      this.visitedSinceFood = new Set([
        pointKey(newHead),
      ]);

      this.food = this.spawnFood();

      if (this.food === null) {
        this.done = true;
        this.terminationReason = "board_full";
      }
    } else {
      this.snake.pop();
      this.movesWithoutFood += 1;

      reward = STEP_PENALTY;

      if (newDistance < oldDistance) {
        reward += CLOSER_REWARD;
      } else if (newDistance > oldDistance) {
        reward += FARTHER_PENALTY;
      }

      const key = pointKey(newHead);

      if (this.visitedSinceFood.has(key)) {
        reward += REVISIT_PENALTY;
      }

      this.visitedSinceFood.add(key);

      const moveLimit =
        STARVATION_MULTIPLIER * this.snake.length;

      if (this.movesWithoutFood >= moveLimit) {
        this.done = true;
        this.terminationReason = "starvation";
        reward = COLLISION_PENALTY;
      }
    }

    return {
      state: this.getState(),
      reward,
      done: this.done,
    };
  }
}
