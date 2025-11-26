/**
 * @fileoverview Retry and circuit breaker utilities for resilient operations
 * @module utils/resilience
 */

import logger from './logger.js';

/**
 * Exponential backoff configuration
 */
export interface RetryConfig {
  maxAttempts: number;
  initialDelayMs: number;
  maxDelayMs: number;
  backoffMultiplier: number;
  retryableErrors?: string[];
}

/**
 * Default retry configuration
 */
const DEFAULT_RETRY_CONFIG: RetryConfig = {
  maxAttempts: 3,
  initialDelayMs: 1000,
  maxDelayMs: 30000,
  backoffMultiplier: 2,
};

/**
 * Execute a function with exponential backoff retry
 */
export async function retryWithBackoff<T>(
  fn: () => Promise<T>,
  operationName: string,
  config: Partial<RetryConfig> = {}
): Promise<T> {
  const finalConfig: RetryConfig = { ...DEFAULT_RETRY_CONFIG, ...config };
  let lastError: Error | unknown;

  for (let attempt = 1; attempt <= finalConfig.maxAttempts; attempt++) {
    try {
      logger.debug(`Attempting ${operationName}`, { attempt, maxAttempts: finalConfig.maxAttempts });
      const result = await fn();
      
      if (attempt > 1) {
        logger.info(`${operationName} succeeded after retry`, { attempt });
      }
      
      return result;
    } catch (error) {
      lastError = error;
      const errorMessage = error instanceof Error ? error.message : String(error);

      // Check if error is retryable
      if (finalConfig.retryableErrors) {
        const isRetryable = finalConfig.retryableErrors.some((retryableError) =>
          errorMessage.includes(retryableError)
        );
        
        if (!isRetryable) {
          logger.warn(`${operationName} failed with non-retryable error`, { error: errorMessage });
          throw error;
        }
      }

      if (attempt === finalConfig.maxAttempts) {
        logger.error(`${operationName} failed after all retries`, {
          attempts: attempt,
          error: errorMessage,
        });
        break;
      }

      // Calculate delay with exponential backoff
      const delay = Math.min(
        finalConfig.initialDelayMs * Math.pow(finalConfig.backoffMultiplier, attempt - 1),
        finalConfig.maxDelayMs
      );

      logger.warn(`${operationName} failed, retrying`, {
        attempt,
        error: errorMessage,
        retryInMs: delay,
      });

      await sleep(delay);
    }
  }

  throw lastError;
}

/**
 * Circuit breaker states
 */
enum CircuitState {
  CLOSED = 'CLOSED',     // Normal operation
  OPEN = 'OPEN',         // Failing, reject requests
  HALF_OPEN = 'HALF_OPEN', // Testing if service recovered
}

/**
 * Circuit breaker configuration
 */
export interface CircuitBreakerConfig {
  failureThreshold: number;
  resetTimeoutMs: number;
  monitoringWindowMs: number;
}

/**
 * Circuit breaker pattern implementation
 */
export class CircuitBreaker {
  private state: CircuitState = CircuitState.CLOSED;
  private failures: number[] = []; // Timestamps of failures
  private lastFailureTime: number = 0;
  private successCount: number = 0;
  private readonly name: string;
  private readonly config: CircuitBreakerConfig;

  constructor(name: string, config: Partial<CircuitBreakerConfig> = {}) {
    this.name = name;
    this.config = {
      failureThreshold: config.failureThreshold || 5,
      resetTimeoutMs: config.resetTimeoutMs || 60000,
      monitoringWindowMs: config.monitoringWindowMs || 120000,
    };

    logger.info(`Circuit breaker initialized: ${name}`, this.config);
  }

  /**
   * Execute a function through the circuit breaker
   */
  async execute<T>(fn: () => Promise<T>): Promise<T> {
    // Clean old failures outside monitoring window
    const now = Date.now();
    this.failures = this.failures.filter(
      (timestamp) => now - timestamp < this.config.monitoringWindowMs
    );

    // Check circuit state
    if (this.state === CircuitState.OPEN) {
      // Check if enough time has passed to try again
      if (now - this.lastFailureTime >= this.config.resetTimeoutMs) {
        logger.info(`Circuit breaker ${this.name} entering HALF_OPEN state`);
        this.state = CircuitState.HALF_OPEN;
        this.successCount = 0;
      } else {
        const error = new Error(`Circuit breaker ${this.name} is OPEN`);
        logger.warn(`Circuit breaker ${this.name} rejecting request`, {
          state: this.state,
          timeSinceLastFailure: now - this.lastFailureTime,
        });
        throw error;
      }
    }

    try {
      const result = await fn();
      this.onSuccess();
      return result;
    } catch (error) {
      this.onFailure();
      throw error;
    }
  }

  /**
   * Handle successful execution
   */
  private onSuccess(): void {
    if (this.state === CircuitState.HALF_OPEN) {
      this.successCount++;
      
      // After 3 successful calls, close the circuit
      if (this.successCount >= 3) {
        logger.info(`Circuit breaker ${this.name} closing after successful recovery`);
        this.state = CircuitState.CLOSED;
        this.failures = [];
        this.successCount = 0;
      }
    }
  }

  /**
   * Handle failed execution
   */
  private onFailure(): void {
    const now = Date.now();
    this.failures.push(now);
    this.lastFailureTime = now;

    logger.warn(`Circuit breaker ${this.name} recorded failure`, {
      failureCount: this.failures.length,
      threshold: this.config.failureThreshold,
    });

    if (this.state === CircuitState.HALF_OPEN) {
      // Immediately open if failure in HALF_OPEN state
      logger.warn(`Circuit breaker ${this.name} opening after failure in HALF_OPEN state`);
      this.state = CircuitState.OPEN;
      return;
    }

    // Open circuit if threshold exceeded
    if (this.failures.length >= this.config.failureThreshold) {
      logger.error(`Circuit breaker ${this.name} OPENING due to excessive failures`, {
        failureCount: this.failures.length,
        threshold: this.config.failureThreshold,
      });
      this.state = CircuitState.OPEN;
    }
  }

  /**
   * Get current state
   */
  getState(): CircuitState {
    return this.state;
  }

  /**
   * Get statistics
   */
  getStats(): {
    state: CircuitState;
    failureCount: number;
    successCount: number;
    lastFailureTime: number;
  } {
    return {
      state: this.state,
      failureCount: this.failures.length,
      successCount: this.successCount,
      lastFailureTime: this.lastFailureTime,
    };
  }

  /**
   * Manually reset the circuit breaker
   */
  reset(): void {
    logger.info(`Circuit breaker ${this.name} manually reset`);
    this.state = CircuitState.CLOSED;
    this.failures = [];
    this.successCount = 0;
    this.lastFailureTime = 0;
  }
}

/**
 * Sleep utility
 */
function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}
