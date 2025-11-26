/**
 * @fileoverview Main MCP server implementation
 * @module index
 */

import { Server } from '@modelcontextprotocol/sdk/server/index.js';
import { StdioServerTransport } from '@modelcontextprotocol/sdk/server/stdio.js';
import {
  ListResourcesRequestSchema,
  ReadResourceRequestSchema,
  ListToolsRequestSchema,
  CallToolRequestSchema,
  ListPromptsRequestSchema,
  GetPromptRequestSchema,
} from '@modelcontextprotocol/sdk/types.js';

import { DockerService } from './services/docker.js';
import { DatabaseService } from './services/database.js';
import { NotificationService } from './services/notifications.js';
import { AuditLogger } from './services/audit.js';
import { MetricsService } from './services/metrics.js';
import { retryWithBackoff, CircuitBreaker } from './utils/resilience.js';
import { config } from './utils/config.js';
import logger from './utils/logger.js';
import type { LogEntry, IncidentSeverity } from './types/index.js';

/**
 * OpsMind MCP Server
 */
class OpsMindServer {
  private server: Server;
  private docker: DockerService;
  private database: DatabaseService;
  private notifications: NotificationService;
  private audit: AuditLogger;
  private metrics: MetricsService;
  private dockerCircuitBreaker: CircuitBreaker;
  private activeLogs: Map<string, LogEntry[]> = new Map();

  constructor() {
    this.server = new Server(
      {
        name: 'opsmind-sre',
        version: '1.0.0',
      },
      {
        capabilities: {
          resources: {},
          tools: {},
          prompts: {},
        },
      }
    );

    this.docker = new DockerService();
    this.database = new DatabaseService();
    this.notifications = new NotificationService();
    this.audit = new AuditLogger();
    this.metrics = new MetricsService();
    this.dockerCircuitBreaker = new CircuitBreaker('docker', {
      failureThreshold: 5,
      resetTimeoutMs: 30000,
    });

    this.setupHandlers();
    this.setupEventListeners();
    this.setupMetricsCollection();

    logger.info('OpsMind Server initialized with advanced enterprise features');
  }

  /**
   * Set up MCP protocol handlers
   */
  private setupHandlers(): void {
    // List available resources
    this.server.setRequestHandler(ListResourcesRequestSchema, async () => {
      logger.debug('Listing resources');
      
      const containers = await this.docker.listContainers(true);
      
      return {
        resources: [
          {
            uri: 'docker://health',
            name: 'Docker System Health',
            description: 'Overall health status of all containers',
            mimeType: 'application/json',
          },
          {
            uri: 'database://health',
            name: 'Database Health',
            description: 'PostgreSQL connection and performance metrics',
            mimeType: 'application/json',
          },
          ...containers.map((container) => ({
            uri: `docker://container/${container.id}/logs`,
            name: `Logs: ${container.name}`,
            description: `Real-time logs for container ${container.name}`,
            mimeType: 'text/plain',
          })),
        ],
      };
    });

    // Read a specific resource
    this.server.setRequestHandler(ReadResourceRequestSchema, async (request) => {
      const { uri } = request.params;
      logger.debug('Reading resource', { uri });

      if (uri === 'docker://health') {
        const containers = await this.docker.listContainers(true);
        return {
          contents: [
            {
              uri,
              mimeType: 'application/json',
              text: JSON.stringify(containers, null, 2),
            },
          ],
        };
      }

      if (uri === 'database://health') {
        const health = await this.database.getHealth();
        return {
          contents: [
            {
              uri,
              mimeType: 'application/json',
              text: JSON.stringify(health, null, 2),
            },
          ],
        };
      }

      // Container logs
      const logMatch = uri.match(/^docker:\/\/container\/(.+)\/logs$/);
      if (logMatch) {
        const containerId = logMatch[1];
        const logs = this.activeLogs.get(containerId) || [];
        return {
          contents: [
            {
              uri,
              mimeType: 'text/plain',
              text: logs.map((log) => `[${log.timestamp}] [${log.level.toUpperCase()}] ${log.message}`).join('\n'),
            },
          ],
        };
      }

      throw new Error(`Unknown resource: ${uri}`);
    });

    // List available tools
    this.server.setRequestHandler(ListToolsRequestSchema, async () => {
      logger.debug('Listing tools');

      return {
        tools: [
          // Docker Tools
          {
            name: 'check_container_health',
            description: 'Check the health status of a Docker container',
            inputSchema: {
              type: 'object',
              properties: {
                containerId: {
                  type: 'string',
                  description: 'Container ID or name',
                },
              },
              required: ['containerId'],
            },
          },
          {
            name: 'list_containers',
            description: 'List all Docker containers',
            inputSchema: {
              type: 'object',
              properties: {
                all: {
                  type: 'boolean',
                  description: 'Include stopped containers',
                  default: false,
                },
              },
            },
          },
          {
            name: 'restart_container',
            description: 'Restart a Docker container (requires approval for production)',
            inputSchema: {
              type: 'object',
              properties: {
                containerId: {
                  type: 'string',
                  description: 'Container ID or name',
                },
                timeout: {
                  type: 'number',
                  description: 'Graceful shutdown timeout in seconds',
                  default: 10,
                },
              },
              required: ['containerId'],
            },
          },
          {
            name: 'stream_container_logs',
            description: 'Start real-time log streaming for a container',
            inputSchema: {
              type: 'object',
              properties: {
                containerId: {
                  type: 'string',
                  description: 'Container ID or name',
                },
                tail: {
                  type: 'number',
                  description: 'Number of recent lines to retrieve',
                  default: 100,
                },
              },
              required: ['containerId'],
            },
          },
          // Database Tools
          {
            name: 'check_database_health',
            description: 'Check PostgreSQL database health and connectivity',
            inputSchema: {
              type: 'object',
              properties: {},
            },
          },
          {
            name: 'run_diagnostic_query',
            description: 'Execute a safe diagnostic SQL query (SELECT only)',
            inputSchema: {
              type: 'object',
              properties: {
                query: {
                  type: 'string',
                  description: 'SQL query to execute',
                },
              },
              required: ['query'],
            },
          },
          {
            name: 'get_slow_queries',
            description: 'Retrieve currently running slow queries',
            inputSchema: {
              type: 'object',
              properties: {
                thresholdMs: {
                  type: 'number',
                  description: 'Threshold in milliseconds',
                  default: 1000,
                },
              },
            },
          },
          {
            name: 'get_table_sizes',
            description: 'Get size information for all database tables',
            inputSchema: {
              type: 'object',
              properties: {},
            },
          },
          // Notification Tools
          {
            name: 'send_alert',
            description: 'Send an alert notification to configured channels',
            inputSchema: {
              type: 'object',
              properties: {
                title: {
                  type: 'string',
                  description: 'Alert title',
                },
                message: {
                  type: 'string',
                  description: 'Alert message',
                },
                severity: {
                  type: 'string',
                  enum: ['low', 'medium', 'high', 'critical'],
                  description: 'Severity level',
                },
                metadata: {
                  type: 'object',
                  description: 'Additional metadata',
                },
              },
              required: ['title', 'message', 'severity'],
            },
          },
        ],
      };
    });

    // Execute tool
    this.server.setRequestHandler(CallToolRequestSchema, async (request) => {
      const { name, arguments: args } = request.params;
      logger.info('Executing tool', { name, args });

      try {
        switch (name) {
          case 'check_container_health': {
            const { containerId } = args as { containerId: string };
            
            const health = await this.metrics.measureExecutionTime(
              'tool_execution_duration_ms',
              async () => {
                return await retryWithBackoff(
                  () => this.dockerCircuitBreaker.execute(() => this.docker.getContainerHealth(containerId)),
                  'check_container_health',
                  { maxAttempts: 3, retryableErrors: ['ECONNREFUSED', 'ETIMEDOUT'] }
                );
              },
              { tool: 'check_container_health' }
            );
            
            await this.audit.log({
              action: 'check_container_health',
              tool: name,
              parameters: { containerId },
              result: 'success',
            });
            
            this.metrics.incrementCounter('tool_executions_total', { tool: name, status: 'success' });
            
            return {
              content: [
                {
                  type: 'text',
                  text: JSON.stringify(health, null, 2),
                },
              ],
            };
          }

          case 'list_containers': {
            const { all = false } = args as { all?: boolean };
            const containers = await this.docker.listContainers(all);
            return {
              content: [
                {
                  type: 'text',
                  text: JSON.stringify(containers, null, 2),
                },
              ],
            };
          }

          case 'restart_container': {
            const { containerId, timeout = 10 } = args as { containerId: string; timeout?: number };
            
            if (config.safety.requireHumanApproval) {
              logger.warn('Restart requested but requires human approval', { containerId });
              return {
                content: [
                  {
                    type: 'text',
                    text: `⚠️ Safety Protocol: Container restart requires human approval. Please manually approve the restart of container: ${containerId}`,
                  },
                ],
              };
            }

            await this.docker.restartContainer(containerId, timeout);
            await this.notifications.notifyIncident(
              'Container Restarted',
              `Container ${containerId} was automatically restarted`,
              'medium' as IncidentSeverity,
              { containerId, timeout }
            );

            return {
              content: [
                {
                  type: 'text',
                  text: `✅ Container ${containerId} restarted successfully`,
                },
              ],
            };
          }

          case 'stream_container_logs': {
            const { containerId, tail = 100 } = args as { containerId: string; tail?: number };
            
            // Initialize log buffer
            if (!this.activeLogs.has(containerId)) {
              this.activeLogs.set(containerId, []);
            }

            await this.docker.streamLogs(containerId, (logEntry: LogEntry) => {
              const logs = this.activeLogs.get(containerId) || [];
              logs.push(logEntry);
              
              // Keep only last 1000 entries
              if (logs.length > 1000) {
                logs.shift();
              }
              
              this.activeLogs.set(containerId, logs);
            }, tail);

            return {
              content: [
                {
                  type: 'text',
                  text: `✅ Log streaming started for container: ${containerId}. Use resource docker://container/${containerId}/logs to read logs.`,
                },
              ],
            };
          }

          case 'check_database_health': {
            const health = await this.database.getHealth();
            return {
              content: [
                {
                  type: 'text',
                  text: JSON.stringify(health, null, 2),
                },
              ],
            };
          }

          case 'run_diagnostic_query': {
            const { query } = args as { query: string };
            const result = await this.database.executeDiagnosticQuery(query);
            return {
              content: [
                {
                  type: 'text',
                  text: JSON.stringify(result, null, 2),
                },
              ],
            };
          }

          case 'get_slow_queries': {
            const { thresholdMs = 1000 } = args as { thresholdMs?: number };
            const queries = await this.database.getSlowQueries(thresholdMs);
            return {
              content: [
                {
                  type: 'text',
                  text: JSON.stringify(queries, null, 2),
                },
              ],
            };
          }

          case 'get_table_sizes': {
            const sizes = await this.database.getTableSizes();
            return {
              content: [
                {
                  type: 'text',
                  text: JSON.stringify(sizes, null, 2),
                },
              ],
            };
          }

          case 'send_alert': {
            const { title, message, severity, metadata } = args as {
              title: string;
              message: string;
              severity: IncidentSeverity;
              metadata?: Record<string, unknown>;
            };
            
            await this.notifications.notifyIncident(title, message, severity, metadata);
            return {
              content: [
                {
                  type: 'text',
                  text: `✅ Alert sent: "${title}" [${severity.toUpperCase()}]`,
                },
              ],
            };
          }

          default:
            throw new Error(`Unknown tool: ${name}`);
        }
      } catch (error) {
        logger.error('Tool execution failed', {
          tool: name,
          error: error instanceof Error ? error.message : String(error),
        });
        
        return {
          content: [
            {
              type: 'text',
              text: `❌ Error: ${error instanceof Error ? error.message : String(error)}`,
            },
          ],
          isError: true,
        };
      }
    });

    // List prompts
    this.server.setRequestHandler(ListPromptsRequestSchema, async () => {
      logger.debug('Listing prompts');

      return {
        prompts: [
          {
            name: 'diagnose_incident',
            description: 'SRE workflow for diagnosing and resolving incidents',
            arguments: [
              {
                name: 'component',
                description: 'Component experiencing issues (docker/database/system)',
                required: true,
              },
              {
                name: 'symptoms',
                description: 'Observed symptoms of the incident',
                required: true,
              },
            ],
          },
          {
            name: 'health_check_report',
            description: 'Generate comprehensive health check report',
            arguments: [],
          },
        ],
      };
    });

    // Get prompt
    this.server.setRequestHandler(GetPromptRequestSchema, async (request) => {
      const { name, arguments: args } = request.params;
      logger.debug('Getting prompt', { name, args });

      if (name === 'diagnose_incident') {
        const { component, symptoms } = args || {};
        
        return {
          messages: [
            {
              role: 'user',
              content: {
                type: 'text',
                text: `You are OpsMind, a senior Site Reliability Engineer with expertise in Docker, PostgreSQL, and system diagnostics.

**Incident Report:**
- Component: ${component}
- Symptoms: ${symptoms}

**Your Task:**
1. Use available tools to investigate the ${component} component
2. Identify the root cause of the incident
3. Propose a remediation plan
4. If safe, execute the fix autonomously
5. If dangerous, request human approval
6. Send a notification summarizing your actions

**Available Tools:**
- Docker: check_container_health, list_containers, restart_container, stream_container_logs
- Database: check_database_health, run_diagnostic_query, get_slow_queries
- Alerts: send_alert

**Safety Rules:**
- Never execute DROP, DELETE, or TRUNCATE without human approval
- Always check if manual approval is required before restarting production services
- Log all actions for audit trail

Begin your investigation now.`,
              },
            },
          ],
        };
      }

      if (name === 'health_check_report') {
        return {
          messages: [
            {
              role: 'user',
              content: {
                type: 'text',
                text: `Generate a comprehensive health check report for all monitored systems.

**Include:**
1. Docker container health (use list_containers and check_container_health)
2. Database connectivity and performance (use check_database_health)
3. Any detected anomalies or warnings
4. Recommendations for preventive maintenance

Format the report in a clear, structured manner.`,
              },
            },
          ],
        };
      }

      throw new Error(`Unknown prompt: ${name}`);
    });
  }

  /**
   * Set up periodic metrics collection
   */
  private setupMetricsCollection(): void {
    // Update container monitoring metrics every 30 seconds
    setInterval(async () => {
      try {
        const containers = await this.docker.listContainers(true);
        this.metrics.setGauge('containers_monitored', containers.length);
      } catch (error) {
        logger.warn('Failed to update container metrics', {
          error: error instanceof Error ? error.message : String(error),
        });
      }
    }, 30000);

    // Update database metrics every 60 seconds
    setInterval(async () => {
      try {
        const health = await this.database.getHealth();
        this.metrics.setGauge('database_connections_active', health.activeConnections);
      } catch (error) {
        logger.warn('Failed to update database metrics', {
          error: error instanceof Error ? error.message : String(error),
        });
      }
    }, 60000);

    logger.info('Periodic metrics collection started');
  }

  /**
   * Set up event listeners for proactive monitoring
   */
  private setupEventListeners(): void {
    // Listen for Docker errors
    this.docker.on('error-detected', async (data: { container: string; log: LogEntry }) => {
      logger.warn('Error detected in container logs', data);
      
      await this.notifications.notifyIncident(
        `Container Error: ${data.container}`,
        data.log.message,
        'high' as IncidentSeverity,
        { container: data.container, log: data.log }
      );
    });
  }

  /**
   * Start the MCP server
   */
  async start(): Promise<void> {
    const transport = new StdioServerTransport();
    await this.server.connect(transport);
    logger.info('OpsMind MCP Server started successfully');
  }

  /**
   * Graceful shutdown
   */
  async shutdown(): Promise<void> {
    logger.info('Shutting down OpsMind Server...');
    
    // Cleanup services in order
    await this.docker.cleanup();
    await this.database.cleanup();
    await this.audit.cleanup();
    
    logger.info('Shutdown complete');
    process.exit(0);
  }
}

// Main execution
async function main() {
  const server = new OpsMindServer();

  // Handle shutdown signals
  process.on('SIGINT', async () => {
    await server.shutdown();
  });

  process.on('SIGTERM', async () => {
    await server.shutdown();
  });

  await server.start();
}

main().catch((error) => {
  logger.error('Fatal error', {
    error: error instanceof Error ? error.message : String(error),
    stack: error instanceof Error ? error.stack : undefined,
  });
  process.exit(1);
});
