/**
 * @fileoverview Docker client for container orchestration and monitoring
 * @module services/docker
 */

import Docker from 'dockerode';
import { EventEmitter } from 'events';
import { config } from '../utils/config.js';
import logger from '../utils/logger.js';
import type { ContainerHealth, LogEntry } from '../types/index.js';

/**
 * Docker service for managing containers
 */
export class DockerService extends EventEmitter {
  private docker: Docker;
  private logStreams: Map<string, NodeJS.ReadableStream>;

  constructor() {
    super();
    this.docker = new Docker({ socketPath: config.docker.socketPath });
    this.logStreams = new Map();
    logger.info('Docker service initialized', {
      socketPath: config.docker.socketPath,
    });
  }

  /**
   * Get health status of a specific container
   */
  async getContainerHealth(containerIdOrName: string): Promise<ContainerHealth> {
    try {
      const container = this.docker.getContainer(containerIdOrName);
      const inspect = await container.inspect();

      const health: ContainerHealth = {
        id: inspect.Id,
        name: inspect.Name.replace('/', ''),
        state: inspect.State.Status as ContainerHealth['state'],
        status: inspect.State.Status,
        startedAt: inspect.State.StartedAt,
        finishedAt: inspect.State.FinishedAt || undefined,
        restartCount: inspect.RestartCount,
      };

      // Add health check data if available
      if (inspect.State.Health) {
        health.health = {
          status: inspect.State.Health.Status,
          failingStreak: inspect.State.Health.FailingStreak,
          log: inspect.State.Health.Log.map((entry) => ({
            start: entry.Start,
            end: entry.End,
            exitCode: entry.ExitCode,
            output: entry.Output,
          })),
        };
      }

      logger.debug('Container health retrieved', {
        container: health.name,
        state: health.state,
      });

      return health;
    } catch (error) {
      logger.error('Failed to get container health', {
        container: containerIdOrName,
        error: error instanceof Error ? error.message : String(error),
      });
      throw new Error(`Container health check failed: ${error instanceof Error ? error.message : String(error)}`);
    }
  }

  /**
   * List all containers with optional filters
   */
  async listContainers(all: boolean = false): Promise<ContainerHealth[]> {
    try {
      const containers = await this.docker.listContainers({ all });
      const healthData: ContainerHealth[] = [];

      for (const containerInfo of containers) {
        try {
          const health = await this.getContainerHealth(containerInfo.Id);
          healthData.push(health);
        } catch (error) {
          logger.warn('Skipping container due to error', {
            id: containerInfo.Id,
            error: error instanceof Error ? error.message : String(error),
          });
        }
      }

      logger.info('Listed containers', { count: healthData.length });
      return healthData;
    } catch (error) {
      logger.error('Failed to list containers', {
        error: error instanceof Error ? error.message : String(error),
      });
      throw new Error(`Container listing failed: ${error instanceof Error ? error.message : String(error)}`);
    }
  }

  /**
   * Stream logs from a container in real-time
   */
  async streamLogs(
    containerIdOrName: string,
    callback: (entry: LogEntry) => void,
    tail: number = 100
  ): Promise<void> {
    try {
      const container = this.docker.getContainer(containerIdOrName);
      
      // Check if stream already exists
      if (this.logStreams.has(containerIdOrName)) {
        logger.warn('Log stream already active for container', { container: containerIdOrName });
        return;
      }

      const stream = await container.logs({
        follow: true,
        stdout: true,
        stderr: true,
        tail,
        timestamps: true,
      });

      this.logStreams.set(containerIdOrName, stream);

      stream.on('data', (chunk: Buffer) => {
        const lines = chunk.toString().split('\n').filter(Boolean);
        
        lines.forEach((line) => {
          // Remove Docker log header (8 bytes)
          const cleanLine = line.slice(8);
          
          // Parse timestamp and message
          const match = cleanLine.match(/^(\d{4}-\d{2}-\d{2}T[\d:\.]+Z)\s+(.+)$/);
          
          if (match) {
            const [, timestamp, message] = match;
            
            // Determine log level from message content
            let level: LogEntry['level'] = 'info';
            if (message.includes('ERROR') || message.includes('error')) {
              level = 'error';
            } else if (message.includes('WARN') || message.includes('warn')) {
              level = 'warn';
            } else if (message.includes('DEBUG') || message.includes('debug')) {
              level = 'debug';
            }

            const logEntry: LogEntry = {
              timestamp,
              level,
              source: containerIdOrName,
              message,
            };

            callback(logEntry);

            // Emit critical errors as events
            if (level === 'error') {
              this.emit('error-detected', {
                container: containerIdOrName,
                log: logEntry,
              });
            }
          }
        });
      });

      stream.on('end', () => {
        logger.info('Log stream ended', { container: containerIdOrName });
        this.logStreams.delete(containerIdOrName);
      });

      stream.on('error', (error: any) => {
        logger.error('Log stream error', {
          container: containerIdOrName,
          error: error.message,
        });
        (stream as any).destroy(); // Ensure the stream is destroyed on error
        this.logStreams.delete(containerIdOrName);
      });

      logger.info('Log streaming started', { container: containerIdOrName, tail });
    } catch (error) {
      logger.error('Failed to start log stream', {
        container: containerIdOrName,
        error: error instanceof Error ? error.message : String(error),
      });
      throw new Error(`Log streaming failed: ${error instanceof Error ? error.message : String(error)}`);
    }
  }

  /**
   * Stop log streaming for a container
   */
  stopLogStream(containerIdOrName: string): void {
    const stream = this.logStreams.get(containerIdOrName);
    if (stream) {
      (stream as any).destroy();
      this.logStreams.delete(containerIdOrName);
      logger.info('Log stream stopped', { container: containerIdOrName });
    }
  }

  /**
   * Restart a container
   */
  async restartContainer(containerIdOrName: string, timeout: number = 10): Promise<void> {
    try {
      const container = this.docker.getContainer(containerIdOrName);
      await container.restart({ t: timeout });
      logger.info('Container restarted', { container: containerIdOrName, timeout });
    } catch (error) {
      logger.error('Failed to restart container', {
        container: containerIdOrName,
        error: error instanceof Error ? error.message : String(error),
      });
      throw new Error(`Container restart failed: ${error instanceof Error ? error.message : String(error)}`);
    }
  }

  /**
   * Stop a container gracefully
   */
  async stopContainer(containerIdOrName: string, timeout: number = 10): Promise<void> {
    try {
      const container = this.docker.getContainer(containerIdOrName);
      await container.stop({ t: timeout });
      logger.info('Container stopped', { container: containerIdOrName, timeout });
    } catch (error) {
      logger.error('Failed to stop container', {
        container: containerIdOrName,
        error: error instanceof Error ? error.message : String(error),
      });
      throw new Error(`Container stop failed: ${error instanceof Error ? error.message : String(error)}`);
    }
  }

  /**
   * Start a stopped container
   */
  async startContainer(containerIdOrName: string): Promise<void> {
    try {
      const container = this.docker.getContainer(containerIdOrName);
      await container.start();
      logger.info('Container started', { container: containerIdOrName });
    } catch (error) {
      logger.error('Failed to start container', {
        container: containerIdOrName,
        error: error instanceof Error ? error.message : String(error),
      });
      throw new Error(`Container start failed: ${error instanceof Error ? error.message : String(error)}`);
    }
  }

  /**
   * Get container resource stats
   */
  async getContainerStats(containerIdOrName: string): Promise<Record<string, unknown>> {
    try {
      const container = this.docker.getContainer(containerIdOrName);
      const stats = await container.stats({ stream: false });
      
      logger.debug('Container stats retrieved', { container: containerIdOrName });
      return stats as any;
    } catch (error) {
      logger.error('Failed to get container stats', {
        container: containerIdOrName,
        error: error instanceof Error ? error.message : String(error),
      });
      throw new Error(`Stats retrieval failed: ${error instanceof Error ? error.message : String(error)}`);
    }
  }

  /**
   * Clean up all resources
   */
  async cleanup(): Promise<void> {
    // Stop all log streams
    for (const [container, stream] of this.logStreams) {
      (stream as any).destroy();
      logger.info('Cleaned up log stream', { container });
    }
    this.logStreams.clear();
    logger.info('Docker service cleaned up');
  }
}
