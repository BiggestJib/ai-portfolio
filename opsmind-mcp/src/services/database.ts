/**
 * @fileoverview PostgreSQL service for database monitoring and diagnostics
 * @module services/database
 */

import pg from 'pg';
import { config } from '../utils/config.js';
import logger from '../utils/logger.js';
import type { DatabaseHealth } from '../types/index.js';

const { Pool } = pg;

/**
 * Database service for PostgreSQL monitoring
 */
export class DatabaseService {
  private pool: pg.Pool;


  constructor() {
    this.pool = new Pool({
      host: config.postgres.host,
      port: config.postgres.port,
      database: config.postgres.database,
      user: config.postgres.user,
      password: config.postgres.password,
      max: 20,
      idleTimeoutMillis: 30000,
      connectionTimeoutMillis: 2000,
    });

    this.pool.on('error', (err) => {
      logger.error('Unexpected database error', { error: err.message });
    });

    logger.info('Database service initialized', {
      host: config.postgres.host,
      database: config.postgres.database,
    });
  }

  /**
   * Test database connectivity
   */
  async testConnection(): Promise<boolean> {
    try {
      const client = await this.pool.connect();
      await client.query('SELECT 1');
      client.release();
      logger.debug('Database connection test successful');
      return true;
    } catch (error) {
      logger.error('Database connection test failed', {
        error: error instanceof Error ? error.message : String(error),
      });
      return false;
    }
  }

  /**
   * Get comprehensive database health metrics
   */
  async getHealth(): Promise<DatabaseHealth> {
    const startTime = Date.now();
    
    try {
      const client = await this.pool.connect();
      
      // Test latency
      await client.query('SELECT 1');
      const latency = Date.now() - startTime;

      // Get connection stats
      const connectionStats = await client.query(`
        SELECT 
          count(*) as active_connections,
          (SELECT setting::int FROM pg_settings WHERE name = 'max_connections') as max_connections
        FROM pg_stat_activity
        WHERE datname = current_database()
      `);

      // Get database size
      const sizeQuery = await client.query(`
        SELECT pg_size_pretty(pg_database_size(current_database())) as size
      `);

      client.release();

      const health: DatabaseHealth = {
        connected: true,
        latency,
        activeConnections: parseInt(connectionStats.rows[0].active_connections, 10),
        maxConnections: parseInt(connectionStats.rows[0].max_connections, 10),
        databaseSize:sizeQuery.rows[0].size,
      };

      logger.debug('Database health check completed', health);
      return health;
    } catch (error) {
      logger.error('Database health check failed', {
        error: error instanceof Error ? error.message : String(error),
      });
      
      return {
        connected: false,
        latency: Date.now() - startTime,
        activeConnections: 0,
        maxConnections: 0,
        databaseSize: '0 bytes',
        lastError: error instanceof Error ? error.message : String(error),
      };
    }
  }

  /**
   * Execute a diagnostic query safely
   */
  async executeDiagnosticQuery(query: string): Promise<unknown[]> {
    // Safety check: prevent destructive operations
    const dangerousKeywords = ['DROP', 'DELETE', 'TRUNCATE', 'UPDATE', 'INSERT', 'ALTER'];
    const upperQuery = query.toUpperCase();
    
    for (const keyword of dangerousKeywords) {
      if (upperQuery.includes(keyword)) {
        if (!config.safety.dangerousOperationsEnabled) {
          throw new Error(`Safety Protocol: Query contains dangerous keyword '${keyword}'`);
        }
        logger.warn('Executing potentially dangerous query', { query });
      }
    }

    try {
      const client = await this.pool.connect();
      const result = await client.query(query);
      client.release();

      logger.info('Diagnostic query executed', {
        query: query.substring(0, 100),
        rowCount: result.rowCount,
      });

      return result.rows;
    } catch (error) {
      logger.error('Diagnostic query failed', {
        query: query.substring(0, 100),
        error: error instanceof Error ? error.message : String(error),
      });
      throw new Error(`Query execution failed: ${error instanceof Error ? error.message : String(error)}`);
    }
  }

  /**
   * Get slow queries (queries taking longer than threshold)
   */
  async getSlowQueries(thresholdMs: number = 1000): Promise<unknown[]> {
    const query = `
      SELECT 
        pid,
        now() - pg_stat_activity.query_start AS duration,
        query,
        state,
        wait_event_type,
        wait_event
      FROM pg_stat_activity
      WHERE (now() - pg_stat_activity.query_start) > interval '${thresholdMs} milliseconds'
        AND state != 'idle'
        AND query NOT LIKE '%pg_stat_activity%'
      ORDER BY duration DESC
    `;

    try {
      return await this.executeDiagnosticQuery(query);
    } catch (error) {
      logger.error('Failed to retrieve slow queries', {
        error: error instanceof Error ? error.message : String(error),
      });
      throw error;
    }
  }

  /**
   * Get table sizes
   */
  async getTableSizes(): Promise<unknown[]> {
    const query = `
      SELECT 
        schemaname,
        tablename,
        pg_size_pretty(pg_total_relation_size(schemaname||'.'||tablename)) AS size,
        pg_total_relation_size(schemaname||'.'||tablename) AS size_bytes
      FROM pg_tables
      WHERE schemaname NOT IN ('pg_catalog', 'information_schema')
      ORDER BY size_bytes DESC
      LIMIT 20
    `;

    try {
      return await this.executeDiagnosticQuery(query);
    } catch (error) {
      logger.error('Failed to retrieve table sizes', {
        error: error instanceof Error ? error.message : String(error),
      });
      throw error;
    }
  }

  /**
   * Kill a specific query by PID
   */
  async killQuery(pid: number): Promise<void> {
    if (!config.safety.dangerousOperationsEnabled) {
      throw new Error('Safety Protocol: Killing queries requires explicit permission');
    }

    try {
      await this.executeDiagnosticQuery(`SELECT pg_terminate_backend(${pid})`);
      logger.warn('Query terminated', { pid });
    } catch (error) {
      logger.error('Failed to kill query', {
        pid,
        error: error instanceof Error ? error.message : String(error),
      });
      throw error;
    }
  }

  /**
   * Clean up database connections
   */
  async cleanup(): Promise<void> {
    await this.pool.end();
    logger.info('Database service cleaned up');
  }
}
