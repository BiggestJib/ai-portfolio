/**
 * @fileoverview Audit logging service for tracking all operations
 * @module services/audit
 */

import { promises as fs } from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import logger from '../utils/logger.js';
import type { AuditLogEntry } from '../types/index.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

/**
 * Audit logger for compliance and security tracking
 */
export class AuditLogger {
  private auditLogPath: string;
  private buffer: AuditLogEntry[] = [];
  private flushInterval: NodeJS.Timeout | null = null;
  private readonly BUFFER_SIZE = 100;
  private readonly FLUSH_INTERVAL_MS = 5000;

  constructor() {
    this.auditLogPath = path.join(__dirname, '../../logs/audit.jsonl');
    this.ensureLogDirectoryExists();
    this.startPeriodicFlush();
    logger.info('Audit logger initialized', { path: this.auditLogPath });
  }

  /**
   * Ensure the logs directory exists
   */
  private async ensureLogDirectoryExists(): Promise<void> {
    const logDir = path.dirname(this.auditLogPath);
    try {
      await fs.mkdir(logDir, { recursive: true });
    } catch (error) {
      logger.error('Failed to create audit log directory', {
        error: error instanceof Error ? error.message : String(error),
      });
    }
  }

  /**
   * Start periodic flush of buffered logs
   */
  private startPeriodicFlush(): void {
    this.flushInterval = setInterval(() => {
      this.flush().catch((error) => {
        logger.error('Periodic audit log flush failed', {
          error: error instanceof Error ? error.message : String(error),
        });
      });
    }, this.FLUSH_INTERVAL_MS);
  }

  /**
   * Log an operation with full audit trail
   */
  async log(entry: Omit<AuditLogEntry, 'timestamp'>): Promise<void> {
    const auditEntry: AuditLogEntry = {
      ...entry,
      timestamp: new Date(),
    };

    this.buffer.push(auditEntry);

    logger.info('Audit event logged', {
      action: entry.action,
      tool: entry.tool,
      result: entry.result,
    });

    // Flush if buffer is full
    if (this.buffer.length >= this.BUFFER_SIZE) {
      await this.flush();
    }
  }

  /**
   * Flush buffered entries to disk
   */
  async flush(): Promise<void> {
    if (this.buffer.length === 0) {
      return;
    }

    const entriesToWrite = [...this.buffer];
    this.buffer = [];

    try {
      const lines = entriesToWrite.map((entry) => JSON.stringify(entry)).join('\n') + '\n';
      await fs.appendFile(this.auditLogPath, lines, 'utf-8');
      
      logger.debug('Audit log flushed', { entries: entriesToWrite.length });
    } catch (error) {
      logger.error('Failed to write audit log', {
        error: error instanceof Error ? error.message : String(error),
        lostEntries: entriesToWrite.length,
      });
      
      // Re-add entries to buffer for retry
      this.buffer = [...entriesToWrite, ...this.buffer];
    }
  }

  /**
   * Query audit logs by time range
   */
  async query(
    startDate: Date,
    endDate: Date,
    filters?: Partial<Pick<AuditLogEntry, 'action' | 'tool' | 'result'>>
  ): Promise<AuditLogEntry[]> {
    try {
      const content = await fs.readFile(this.auditLogPath, 'utf-8');
      const lines = content.split('\n').filter(Boolean);

      const entries: AuditLogEntry[] = lines
        .map((line) => {
          try {
            return JSON.parse(line) as AuditLogEntry;
          } catch {
            return null;
          }
        })
        .filter((entry): entry is AuditLogEntry => entry !== null);

      // Apply filters
      return entries.filter((entry) => {
        const entryDate = new Date(entry.timestamp);
        const inTimeRange = entryDate >= startDate && entryDate <= endDate;
        
        if (!inTimeRange) return false;

        if (filters?.action && entry.action !== filters.action) return false;
        if (filters?.tool && entry.tool !== filters.tool) return false;
        if (filters?.result && entry.result !== filters.result) return false;

        return true;
      });
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === 'ENOENT') {
        return [];
      }
      throw error;
    }
  }

  /**
   * Get statistics from audit logs
   */
  async getStatistics(since: Date): Promise<{
    totalOperations: number;
    successRate: number;
    topActions: Array<{ action: string; count: number }>;
    topTools: Array<{ tool: string; count: number }>;
  }> {
    const entries = await this.query(since, new Date());

    const totalOperations = entries.length;
    const successCount = entries.filter((e) => e.result === 'success').length;
    const successRate = totalOperations > 0 ? (successCount / totalOperations) * 100 : 0;

    // Count by action
    const actionCounts = new Map<string, number>();
    const toolCounts = new Map<string, number>();

    entries.forEach((entry) => {
      actionCounts.set(entry.action, (actionCounts.get(entry.action) || 0) + 1);
      toolCounts.set(entry.tool, (toolCounts.get(entry.tool) || 0) + 1);
    });

    const topActions = Array.from(actionCounts.entries())
      .map(([action, count]) => ({ action, count }))
      .sort((a, b) => b.count - a.count)
      .slice(0, 10);

    const topTools = Array.from(toolCounts.entries())
      .map(([tool, count]) => ({ tool, count }))
      .sort((a, b) => b.count - a.count)
      .slice(0, 10);

    return {
      totalOperations,
      successRate,
      topActions,
      topTools,
    };
  }

  /**
   * Clean up resources
   */
  async cleanup(): Promise<void> {
    if (this.flushInterval) {
      clearInterval(this.flushInterval);
      this.flushInterval = null;
    }
    await this.flush();
    logger.info('Audit logger cleaned up');
  }
}
