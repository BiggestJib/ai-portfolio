/**
 * @fileoverview Metrics collection service for observability
 * @module services/metrics
 */

import { EventEmitter } from 'events';
import logger from '../utils/logger.js';

/**
 * Metric types
 */
export enum MetricType {
  COUNTER = 'counter',
  GAUGE = 'gauge',
  HISTOGRAM = 'histogram',
}

/**
 * Metric data point
 */
interface MetricDataPoint {
  timestamp: number;
  value: number;
  labels: Record<string, string>;
}

/**
 * Metric definition
 */
interface Metric {
  name: string;
  type: MetricType;
  help: string;
  dataPoints: MetricDataPoint[];
}

/**
 * Metrics service for observability
 */
export class MetricsService extends EventEmitter {
  private metrics: Map<string, Metric> = new Map();
  private readonly MAX_DATA_POINTS = 1000;

  constructor() {
    super();
    this.initializeStandardMetrics();
    logger.info('Metrics service initialized');
  }

  /**
   * Initialize standard metrics
   */
  private initializeStandardMetrics(): void {
    this.registerCounter('tool_executions_total', 'Total number of tool executions');
    this.registerCounter('tool_errors_total', 'Total number of tool errors');
    this.registerHistogram('tool_execution_duration_ms', 'Tool execution duration in milliseconds');
    this.registerGauge('containers_monitored', 'Number of containers being monitored');
    this.registerGauge('database_connections_active', 'Active database connections');
    this.registerCounter('incidents_detected_total', 'Total incidents detected');
    this.registerCounter('incidents_resolved_total', 'Total incidents resolved');
    this.registerCounter('notifications_sent_total', 'Total notifications sent');
  }

  /**
   * Register a counter metric
   */
  registerCounter(name: string, help: string): void {
    if (this.metrics.has(name)) {
      return;
    }

    this.metrics.set(name, {
      name,
      type: MetricType.COUNTER,
      help,
      dataPoints: [],
    });

    logger.debug('Counter metric registered', { name });
  }

  /**
   * Register a gauge metric
   */
  registerGauge(name: string, help: string): void {
    if (this.metrics.has(name)) {
      return;
    }

    this.metrics.set(name, {
      name,
      type: MetricType.GAUGE,
      help,
      dataPoints: [],
    });

    logger.debug('Gauge metric registered', { name });
  }

  /**
   * Register a histogram metric
   */
  registerHistogram(name: string, help: string): void {
    if (this.metrics.has(name)) {
      return;
    }

    this.metrics.set(name, {
      name,
      type: MetricType.HISTOGRAM,
      help,
      dataPoints: [],
    });

    logger.debug('Histogram metric registered', { name });
  }

  /**
   * Increment a counter
   */
  incrementCounter(name: string, labels: Record<string, string> = {}, value: number = 1): void {
    const metric = this.metrics.get(name);
    
    if (!metric || metric.type !== MetricType.COUNTER) {
      logger.warn('Attempted to increment non-existent or non-counter metric', { name });
      return;
    }

    metric.dataPoints.push({
      timestamp: Date.now(),
      value,
      labels,
    });

    this.trimDataPoints(metric);

    this.emit('metric_updated', { name, type: MetricType.COUNTER, value, labels });
  }

  /**
   * Set a gauge value
   */
  setGauge(name: string, value: number, labels: Record<string, string> = {}): void {
    const metric = this.metrics.get(name);
    
    if (!metric || metric.type !== MetricType.GAUGE) {
      logger.warn('Attempted to set non-existent or non-gauge metric', { name });
      return;
    }

    metric.dataPoints.push({
      timestamp: Date.now(),
      value,
      labels,
    });

    this.trimDataPoints(metric);

    this.emit('metric_updated', { name, type: MetricType.GAUGE, value, labels });
  }

  /**
   * Record a histogram observation
   */
  observeHistogram(name: string, value: number, labels: Record<string, string> = {}): void {
    const metric = this.metrics.get(name);
    
    if (!metric || metric.type !== MetricType.HISTOGRAM) {
      logger.warn('Attempted to observe non-existent or non-histogram metric', { name });
      return;
    }

    metric.dataPoints.push({
      timestamp: Date.now(),
      value,
      labels,
    });

    this.trimDataPoints(metric);

    this.emit('metric_updated', { name, type: MetricType.HISTOGRAM, value, labels });
  }

  /**
   * Measure execution time of an async function
   */
  async measureExecutionTime<T>(
    name: string,
    fn: () => Promise<T>,
    labels: Record<string, string> = {}
  ): Promise<T> {
    const startTime = Date.now();
    
    try {
      const result = await fn();
      const duration = Date.now() - startTime;
      this.observeHistogram(name, duration, labels);
      return result;
    } catch (error) {
      const duration = Date.now() - startTime;
      this.observeHistogram(name, duration, { ...labels, error: 'true' });
      throw error;
    }
  }

  /**
   * Get current value of a metric
   */
  getMetricValue(name: string, labels: Record<string, string> = {}): number | null {
    const metric = this.metrics.get(name);
    
    if (!metric) {
      return null;
    }

    // Filter by labels
    const matchingDataPoints = metric.dataPoints.filter((dp) => {
      return Object.entries(labels).every(([key, value]) => dp.labels[key] === value);
    });

    if (matchingDataPoints.length === 0) {
      return null;
    }

    // For counters, sum all values
    if (metric.type === MetricType.COUNTER) {
      return matchingDataPoints.reduce((sum, dp) => sum + dp.value, 0);
    }

    // For gauges, return the latest value
    if (metric.type === MetricType.GAUGE) {
      return matchingDataPoints[matchingDataPoints.length - 1].value;
    }

    // For histogram, return the average
    if (metric.type === MetricType.HISTOGRAM) {
      const sum = matchingDataPoints.reduce((acc, dp) => acc + dp.value, 0);
      return sum / matchingDataPoints.length;
    }

    return null;
  }

  /**
   * Get statistics for a histogram
   */
  getHistogramStats(name: string, labels: Record<string, string> = {}): {
    count: number;
    sum: number;
    avg: number;
    min: number;
    max: number;
    p50: number;
    p95: number;
    p99: number;
  } | null {
    const metric = this.metrics.get(name);
    
    if (!metric || metric.type !== MetricType.HISTOGRAM) {
      return null;
    }

    const matchingDataPoints = metric.dataPoints.filter((dp) => {
      return Object.entries(labels).every(([key, value]) => dp.labels[key] === value);
    });

    if (matchingDataPoints.length === 0) {
      return null;
    }

    const values = matchingDataPoints.map((dp) => dp.value).sort((a, b) => a - b);
    const sum = values.reduce((acc, v) => acc + v, 0);

    return {
      count: values.length,
      sum,
      avg: sum / values.length,
      min: values[0],
      max: values[values.length - 1],
      p50: percentile(values, 50),
      p95: percentile(values, 95),
      p99: percentile(values, 99),
    };
  }

  /**
   * Export metrics in Prometheus format
   */
  exportPrometheus(): string {
    const lines: string[] = [];

    this.metrics.forEach((metric) => {
      lines.push(`# HELP ${metric.name} ${metric.help}`);
      lines.push(`# TYPE ${metric.name} ${metric.type}`);

      if (metric.type === MetricType.COUNTER) {
        // Group by labels and sum
        const grouped = new Map<string, number>();
        
        metric.dataPoints.forEach((dp) => {
          const labelStr = formatLabels(dp.labels);
          grouped.set(labelStr, (grouped.get(labelStr) || 0) + dp.value);
        });

        grouped.forEach((value, labelStr) => {
          lines.push(`${metric.name}${labelStr} ${value}`);
        });
      } else if (metric.type === MetricType.GAUGE) {
        // Get latest value per label combination
        const latest = new Map<string, number>();
        
        metric.dataPoints.forEach((dp) => {
          const labelStr = formatLabels(dp.labels);
          latest.set(labelStr, dp.value);
        });

        latest.forEach((value, labelStr) => {
          lines.push(`${metric.name}${labelStr} ${value}`);
        });
      }

      lines.push('');
    });

    return lines.join('\n');
  }

  /**
   * Get all metrics as JSON
   */
  exportJSON(): Record<string, unknown> {
    const result: Record<string, unknown> = {};

    this.metrics.forEach((metric, name) => {
      result[name] = {
        type: metric.type,
        help: metric.help,
        value: this.getMetricValue(name),
      };

      if (metric.type === MetricType.HISTOGRAM) {
        result[name] = {
          ...(result[name] as Record<string, unknown>),
          stats: this.getHistogramStats(name),
        };
      }
    });

    return result;
  }

  /**
   * Trim data points to prevent memory overflow
   */
  private trimDataPoints(metric: Metric): void {
    if (metric.dataPoints.length > this.MAX_DATA_POINTS) {
      metric.dataPoints = metric.dataPoints.slice(-this.MAX_DATA_POINTS);
    }
  }
}

/**
 * Format labels for Prometheus
 */
function formatLabels(labels: Record<string, string>): string {
  const entries = Object.entries(labels);
  
  if (entries.length === 0) {
    return '';
  }

  const labelPairs = entries.map(([key, value]) => `${key}="${value}"`).join(',');
  return `{${labelPairs}}`;
}

/**
 * Calculate percentile
 */
function percentile(sortedValues: number[], p: number): number {
  const index = (p / 100) * (sortedValues.length - 1);
  const lower = Math.floor(index);
  const upper = Math.ceil(index);
  const weight = index - lower;

  if (lower === upper) {
    return sortedValues[lower];
  }

  return sortedValues[lower] * (1 - weight) + sortedValues[upper] * weight;
}
