/**
 * @fileoverview Configuration management with validation and type safety
 * @module config
 */

import dotenv from 'dotenv';
import path from 'path';
import { fileURLToPath } from 'url';
import logger from './logger.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// Load environment variables
dotenv.config({ path: path.join(__dirname, '../../.env') });

/**
 * Application configuration interface
 */
export interface AppConfig {
  // Database
  postgres: {
    host: string;
    port: number;
    database: string;
    user: string;
    password: string;
  };
  // Docker
  docker: {
    socketPath: string;
  };
  // Notifications
  notifications: {
    slack?: string;
    discord?: string;
  };
  // Safety
  safety: {
    requireHumanApproval: boolean;
    maxAutoRestarts: number;
    dangerousOperationsEnabled: boolean;
  };
  // Logging
  logging: {
    level: string;
    file: string;
  };
}

/**
 * Validates and returns the application configuration
 */
function loadConfig(): AppConfig {
  const config: AppConfig = {
    postgres: {
      host: process.env.POSTGRES_HOST || 'localhost',
      port: parseInt(process.env.POSTGRES_PORT || '5432', 10),
      database: process.env.POSTGRES_DB || 'opsmind_test',
      user: process.env.POSTGRES_USER || 'postgres',
      password: process.env.POSTGRES_PASSWORD || 'postgres',
    },
    docker: {
      socketPath: process.env.DOCKER_SOCKET_PATH || '/var/run/docker.sock',
    },
    notifications: {
      slack: process.env.SLACK_WEBHOOK_URL,
      discord: process.env.DISCORD_WEBHOOK_URL,
    },
    safety: {
      requireHumanApproval: process.env.REQUIRE_HUMAN_APPROVAL === 'true',
      maxAutoRestarts: parseInt(process.env.MAX_AUTO_RESTARTS || '3', 10),
      dangerousOperationsEnabled: process.env.DANGEROUS_OPERATIONS_ENABLED === 'true',
    },
    logging: {
      level: process.env.LOG_LEVEL || 'info',
      file: process.env.LOG_FILE || './logs/opsmind.log',
    },
  };

  // Validation
  if (!config.postgres.host || !config.postgres.database) {
    throw new Error('Missing required PostgreSQL configuration');
  }

  if (isNaN(config.postgres.port)) {
    throw new Error('Invalid PostgreSQL port');
  }

  logger.info('Configuration loaded successfully', {
    postgres: `${config.postgres.host}:${config.postgres.port}/${config.postgres.database}`,
    docker: config.docker.socketPath,
    safety: config.safety,
  });

  return config;
}

export const config = loadConfig();
