/**
 * @fileoverview Notification service for Slack and Discord webhooks
 * @module services/notifications
 */

import axios from 'axios';
import { config } from '../utils/config.js';
import logger from '../utils/logger.js';
import type { NotificationPayload, IncidentSeverity } from '../types/index.js';

/**
 * Notification service for critical alerts
 */
export class NotificationService {
  private slackWebhook?: string;
  private discordWebhook?: string;

  constructor() {
    this.slackWebhook = config.notifications.slack;
    this.discordWebhook = config.notifications.discord;

    if (!this.slackWebhook && !this.discordWebhook) {
      logger.warn('No notification webhooks configured');
    } else {
      logger.info('Notification service initialized', {
        slack: !!this.slackWebhook,
        discord: !!this.discordWebhook,
      });
    }
  }

  /**
   * Get color based on severity
   */
  private getSeverityColor(severity: IncidentSeverity): string {
    switch (severity) {
      case 'critical':
        return '#FF0000';
      case 'high':
        return '#FF6600';
      case 'medium':
        return '#FFA500';
      case 'low':
        return '#FFFF00';
      default:
        return '#808080';
    }
  }

  /**
   * Get emoji based on severity
   */
  private getSeverityEmoji(severity: IncidentSeverity): string {
    switch (severity) {
      case 'critical':
        return '🚨';
      case 'high':
        return '⚠️';
      case 'medium':
        return '⚡';
      case 'low':
        return 'ℹ️';
      default:
        return '📌';
    }
  }

  /**
   * Send notification to Slack
   */
  private async sendToSlack(payload: NotificationPayload): Promise<void> {
    if (!this.slackWebhook) {
      logger.debug('Slack webhook not configured, skipping');
      return;
    }

    try {
      const slackPayload = {
        text: `${this.getSeverityEmoji(payload.severity)} *${payload.title}*`,
        attachments: [
          {
            color: this.getSeverityColor(payload.severity),
            fields: [
              {
                title: 'Message',
                value: payload.message,
                short: false,
              },
              {
                title: 'Severity',
                value: payload.severity.toUpperCase(),
                short: true,
              },
              {
                title: 'Timestamp',
                value: payload.timestamp.toISOString(),
                short: true,
              },
            ],
            footer: 'OpsMind SRE',
            ts: Math.floor(payload.timestamp.getTime() / 1000),
          },
        ],
      };

      if (payload.metadata) {
        slackPayload.attachments[0].fields.push({
          title: 'Metadata',
          value: `\`\`\`${JSON.stringify(payload.metadata, null, 2)}\`\`\``,
          short: false,
        });
      }

      await axios.post(this.slackWebhook, slackPayload);
      logger.info('Slack notification sent', { title: payload.title });
    } catch (error) {
      logger.error('Failed to send Slack notification', {
        error: error instanceof Error ? error.message : String(error),
      });
    }
  }

  /**
   * Send notification to Discord
   */
  private async sendToDiscord(payload: NotificationPayload): Promise<void> {
    if (!this.discordWebhook) {
      logger.debug('Discord webhook not configured, skipping');
      return;
    }

    try {
      const discordPayload = {
        content: `${this.getSeverityEmoji(payload.severity)} **OpsMind Alert**`,
        embeds: [
          {
            title: payload.title,
            description: payload.message,
            color: parseInt(this.getSeverityColor(payload.severity).replace('#', ''), 16),
            fields: [
              {
                name: 'Severity',
                value: payload.severity.toUpperCase(),
                inline: true,
              },
              {
                name: 'Timestamp',
                value: payload.timestamp.toISOString(),
                inline: true,
              },
            ],
            footer: {
              text: 'OpsMind Autonomous SRE',
            },
            timestamp: payload.timestamp.toISOString(),
          },
        ],
      };

      if (payload.metadata) {
        discordPayload.embeds[0].fields.push({
          name: 'Details',
          value: `\`\`\`json\n${JSON.stringify(payload.metadata, null, 2)}\n\`\`\``,
          inline: false,
        });
      }

      await axios.post(this.discordWebhook, discordPayload);
      logger.info('Discord notification sent', { title: payload.title });
    } catch (error) {
      logger.error('Failed to send Discord notification', {
        error: error instanceof Error ? error.message : String(error),
      });
    }
  }

  /**
   * Send notification to all configured channels
   */
  async notify(payload: NotificationPayload): Promise<void> {
    logger.info('Sending notifications', {
      title: payload.title,
      severity: payload.severity,
    });

    await Promise.allSettled([
      this.sendToSlack(payload),
      this.sendToDiscord(payload),
    ]);
  }

  /**
   * Send incident notification
   */
  async notifyIncident(
    title: string,
    message: string,
    severity: IncidentSeverity,
    metadata?: Record<string, unknown>
  ): Promise<void> {
    await this.notify({
      title,
      message,
      severity,
      timestamp: new Date(),
      metadata,
    });
  }

  /**
   * Send resolution notification
   */
  async notifyResolution(
    title: string,
    message: string,
    actionsTaken: string[],
    metadata?: Record<string, unknown>
  ): Promise<void> {
    await this.notify({
      title: `✅ RESOLVED: ${title}`,
      message: `${message}\n\n**Actions Taken:**\n${actionsTaken.map((action) => `• ${action}`).join('\n')}`,
      severity: 'low' as IncidentSeverity,
      timestamp: new Date(),
      metadata,
    });
  }
}
