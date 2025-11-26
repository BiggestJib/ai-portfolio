/**
 * @fileoverview Type definitions for OpsMind MCP server
 * @module types
 */

/**
 * Container health status
 */
export interface ContainerHealth {
  id: string;
  name: string;
  state: 'running' | 'exited' | 'paused' | 'restarting' | 'dead';
  status: string;
  startedAt: string;
  finishedAt?: string;
  restartCount: number;
  health?: {
    status: string;
    failingStreak: number;
    log: Array<{
      start: string;
      end: string;
      exitCode: number;
      output: string;
    }>;
  };
}

/**
 * Database connection health
 */
export interface DatabaseHealth {
  connected: boolean;
  latency: number;
  activeConnections: number;
  maxConnections: number;
  databaseSize: string;
  lastError?: string;
}

/**
 * Incident severity levels
 */
export enum IncidentSeverity {
  LOW = 'low',
  MEDIUM = 'medium',
  HIGH = 'high',
  CRITICAL = 'critical',
}

/**
 * Incident details
 */
export interface Incident {
  id: string;
  timestamp: Date;
  severity: IncidentSeverity;
  component: 'docker' | 'database' | 'system';
  message: string;
  details: Record<string, unknown>;
  resolved: boolean;
  resolvedAt?: Date;
  actionsTaken: string[];
}

/**
 * Notification payload
 */
export interface NotificationPayload {
  title: string;
  message: string;
  severity: IncidentSeverity;
  timestamp: Date;
  metadata?: Record<string, unknown>;
}

/**
 * Audit log entry
 */
export interface AuditLogEntry {
  timestamp: Date;
  action: string;
  tool: string;
  parameters: Record<string, unknown>;
  result: 'success' | 'failure' | 'pending';
  userId?: string;
  approved?: boolean;
  error?: string;
}

/**
 * System metrics
 */
export interface SystemMetrics {
  timestamp: Date;
  cpu: {
    usage: number;
    count: number;
  };
  memory: {
    total: number;
    used: number;
    free: number;
    percentage: number;
  };
  disk: {
    total: number;
    used: number;
    free: number;
    percentage: number;
  };
}

/**
 * Log entry structure
 */
export interface LogEntry {
  timestamp: string;
  level: 'error' | 'warn' | 'info' | 'debug';
  source: string;
  message: string;
  metadata?: Record<string, unknown>;
}

/**
 * Tool execution result
 */
export interface ToolResult<T = unknown> {
  success: boolean;
  data?: T;
  error?: string;
  executionTime: number;
}
