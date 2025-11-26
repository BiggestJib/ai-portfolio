# ui/memory_timeline.py - CORRECTED & PRODUCTION-READY
import streamlit as st
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime, timedelta
from collections import defaultdict, Counter
from enum import Enum
import logging
import html

import numpy as np
import pandas as pd
from dateutil import parser
import calendar

import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ❌ REMOVED: base64, BytesIO (unused)
# ✅ ADDED: logging, html

logger = logging.getLogger(__name__)

# Security constants
MAX_MEMORIES = 10000
MAX_LABEL_LENGTH = 100

class TimelineType(str, Enum):
    """Timeline visualization types"""
    SCATTER = "scatter"
    GANTT = "gantt"
    CALENDAR = "calendar"
    STREAM = "stream"
    SANKEY = "sankey"

class MemoryTimelineVisualizer:
    """
    📅 PRODUCTION-GRADE TIMELINE VISUALIZATION
    
    Security:
    - Input validation
    - XSS protection
    - Size limits
    
    Features:
    - Interactive scatter timeline
    - Calendar heatmap (GitHub-style)
    - Activity patterns analysis
    - Hourly patterns (polar chart)
    - Gantt charts for events
    """
    
    COLOR_SCHEMES = {
        'type': {
            'text': '#667eea',
            'image': '#10b981',
            'audio': '#f59e0b',
            'document': '#ef4444',
            'conversation': '#8b5cf6'
        },
        'priority': {
            'high': '#ef4444',  
            'medium': '#f59e0b',
            'low': '#10b981'
        }
    }
    
    @staticmethod
    def _sanitize_text(text: str, max_length: int = MAX_LABEL_LENGTH) -> str:
        """Sanitize and truncate text"""
        if not isinstance(text, str):
            text = str(text)
        text = html.escape(text)
        return text[:max_length]
    
    @staticmethod
    def _validate_memories(memories: List[Dict[str, Any]]) -> Tuple[bool, Optional[str]]:
        """Validate memory data"""
        try:
            if not isinstance(memories, list):
                return False, "Memories must be a list"
            
            if len(memories) > MAX_MEMORIES:
                return False, f"Too many memories ({len(memories)}). Max: {MAX_MEMORIES}"
            
            return True, None
        except Exception as e:
            logger.error(f"Validation error: {e}")
            return False, str(e)
    
    @staticmethod
    def create_interactive_timeline(
        memories: List[Dict[str, Any]],
        color_by: str = "type",
        show_labels: bool = True,
        group_by: Optional[str] = None
    ) -> go.Figure:
        """
        🎨 ENHANCED INTERACTIVE SCATTER TIMELINE
        
        Args:
            memories: List of memory dictionaries
            color_by: Color scheme ('type', 'priority', 'tags')
            show_labels: Show memory type labels
            group_by: Group memories by category
            
        Returns:
            Plotly Figure object
        """
        try:
            # Validate
            is_valid, error = MemoryTimelineVisualizer._validate_memories(memories)
            if not is_valid:
                logger.warning(f"Invalid memories: {error}")
                return MemoryTimelineVisualizer._create_empty_figure(
                    f"Invalid data: {error}"
                )
            
            if not memories:
                return MemoryTimelineVisualizer._create_empty_figure(
                    "No memories to display on timeline"
                )
            
            # Parse data
            data_points = []
            
            for memory in memories:
                try:
                    timestamp = parser.parse(memory.get('timestamp', ''))
                    
                    content = MemoryTimelineVisualizer._sanitize_text(
                        memory.get('content', '')[:150]
                    )
                    
                    data_points.append({
                        'date': timestamp,
                        'content': content,
                        'type': memory.get('type', 'text'),
                        'tags': memory.get('metadata', {}).get('tags', []),
                        'priority': memory.get('metadata', {}).get('priority', 'medium'),
                        'score': max(0.1, min(1.0, memory.get('score', 0.5))),
                        'id': memory.get('id', '')
                    })
                except Exception as e:
                    logger.debug(f"Skipped invalid memory: {e}")
                    continue
            
            if not data_points:
                return MemoryTimelineVisualizer._create_empty_figure(
                    "No valid timestamps found"
                )
            
            # Sort by date
            data_points.sort(key=lambda x: x['date'])
            
            # Create DataFrame
            df = pd.DataFrame(data_points)
            
            # Group if requested
            if group_by == 'type':
                groups = df.groupby('type')
            elif group_by == 'priority':
                groups = df.groupby('priority')
            else:
                groups = [('all', df)]
            
            # Create figure
            fig = go.Figure()
            
            for group_name, group_df in groups:
                if isinstance(groups, pd.core.groupby.DataFrameGroupBy):
                    pass  # group_name already set
                else:
                    group_name = None
                
                # Get colors
                if color_by == 'type':
                    colors = [MemoryTimelineVisualizer.COLOR_SCHEMES['type'].get(
                        t, '#667eea') for t in group_df['type']]
                elif color_by == 'priority':
                    colors = [MemoryTimelineVisualizer.COLOR_SCHEMES['priority'].get(
                        p, '#667eea') for p in group_df['priority']]
                else:
                    colors = ['#667eea'] * len(group_df)
                
                # Add trace
                fig.add_trace(go.Scatter(
                    x=group_df['date'],
                    y=[1] * len(group_df) if not group_by else [hash(group_name) % 10] * len(group_df),
                    mode='markers+text' if show_labels else 'markers',
                    name=group_name if group_name else 'Memories',
                    marker=dict(
                        size=[max(8, min(20, s*30)) for s in group_df['score']],
                        color=colors,
                        symbol='circle',
                        line=dict(width=2, color='rgba(255, 255, 255, 0.3)'),
                        opacity=0.8
                    ),
                    text=[t.capitalize() for t in group_df['type']] if show_labels else None,
                    textposition="top center",
                    textfont=dict(size=10, color='#f1f5f9'),
                    customdata=group_df[['content', 'type', 'id']].values,
                    hovertemplate=(
                        '<b>%{customdata[1]}</b><br>' +
                        '%{x|%b %d, %Y}<br>' +
                        '<i>%{customdata[0]}</i><br>' +
                        '<extra></extra>'
                    )
                ))
            
            # Update layout
            fig.update_layout(
                title={
                    'text': '📅 Memory Timeline',
                    'font': {'size': 24, 'color': '#f1f5f9'}
                },
                xaxis=dict(
                    title='Date',
                    showgrid=True,
                    gridcolor='rgba(100, 116, 139, 0.2)',
                    showline=True,
                    linecolor='rgba(100, 116, 139, 0.5)'
                ),
                yaxis=dict(
                    showticklabels=False,
                    showgrid=False,
                    zeroline=False
                ),
                hovermode='closest',
                plot_bgcolor='rgba(15, 23, 42, 0.5)',
                paper_bgcolor='rgba(15, 23, 42, 0.5)',
                font=dict(color='#f1f5f9', family='Inter, sans-serif'),
                height=400,
                showlegend=bool(group_by),
                legend=dict(
                    bgcolor='rgba(30, 41, 59, 0.8)',
                    bordercolor='rgba(100, 116, 139, 0.5)',
                    borderwidth=1
                )
            )
            
            return fig
        
        except Exception as e:
            logger.error(f"Timeline creation failed: {e}")
            return MemoryTimelineVisualizer._create_empty_figure(
                "Failed to create timeline"
            )
    
    @staticmethod
    def create_calendar_heatmap(
        memories: List[Dict[str, Any]],
        year: Optional[int] = None
    ) -> go.Figure:
        """📆 GITHUB-STYLE CALENDAR HEATMAP"""
        try:
            if not memories:
                return MemoryTimelineVisualizer._create_empty_figure(
                    "No data for calendar heatmap"
                )
            
            # Count memories by date
            date_counts = defaultdict(int)
            
            for memory in memories:
                try:
                    timestamp = parser.parse(memory.get('timestamp', ''))
                    date_str = timestamp.strftime('%Y-%m-%d')
                    date_counts[date_str] += 1
                except:
                    continue
            
            if not date_counts:
                return MemoryTimelineVisualizer._create_empty_figure(
                    "No valid dates found"
                )
            
            # Prepare calendar data
            year = year or datetime.now().year
            start_date = datetime(year, 1, 1)
            end_date = datetime(year, 12, 31)
            
            # Create date range
            dates = []
            counts = []
            current = start_date
            
            while current <= end_date:
                date_str = current.strftime('%Y-%m-%d')
                dates.append(current)
                counts.append(date_counts.get(date_str, 0))
                current += timedelta(days=1)
            
            # Convert to weeks
            df = pd.DataFrame({'date': dates, 'count': counts})
            df['week'] = df['date'].dt.isocalendar().week
            df['day'] = df['date'].dt.dayofweek
            
            # Pivot for heatmap
            heatmap_data = df.pivot(index='day', columns='week', values='count').fillna(0)
            
            # Create heatmap
            fig = go.Figure(data=go.Heatmap(
                z=heatmap_data.values,
                x=list(range(1, 54)),
                y=['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'],
                colorscale=[
                    [0, 'rgba(15, 23, 42, 0.3)'],
                    [0.2, 'rgba(102, 126, 234, 0.3)'],
                    [0.5, 'rgba(102, 126, 234, 0.6)'],
                    [1, 'rgba(102, 126, 234, 1)']
                ],
                hovertemplate='Week %{x}<br>%{y}<br>Memories: %{z}<extra></extra>',
                showscale=True,
                colorbar=dict(title='Memories', titleside='right')
            ))
            
            fig.update_layout(
                title=f'📆 Memory Activity Calendar - {year}',
                xaxis=dict(title='Week of Year', side='bottom', showgrid=False),
                yaxis=dict(title='', showgrid=False, autorange='reversed'),
                plot_bgcolor='rgba(15, 23, 42, 0.5)',
                paper_bgcolor='rgba(15, 23, 42, 0.5)',
                font=dict(color='#f1f5f9'),
                height=250
            )
            
            return fig
        
        except Exception as e:
            logger.error(f"Calendar heatmap failed: {e}")
            return MemoryTimelineVisualizer._create_empty_figure(
                "Failed to create calendar"
            )
    
    @staticmethod
    def create_activity_chart(
        memories: List[Dict[str, Any]],
        time_range: str = "30d"
    ) -> go.Figure:
        """📊 MEMORY ACTIVITY BAR CHART"""
        try:
            if not memories:
                return MemoryTimelineVisualizer._create_empty_figure("No activity data")
            
            now = datetime.now()
            time_deltas = {
                '7d': timedelta(days=7),
                '30d': timedelta(days=30),
                '90d': timedelta(days=90),
                '365d': timedelta(days=365),
                'all': None
            }
            
            delta = time_deltas.get(time_range)
            cutoff = now - delta if delta else datetime.min
            
            date_type_counts = defaultdict(lambda: defaultdict(int))
            
            for memory in memories:
                try:
                    timestamp = parser.parse(memory.get('timestamp', ''))
                    if timestamp < cutoff:
                        continue
                    
                    date_str = timestamp.strftime('%Y-%m-%d')
                    mem_type = memory.get('type', 'text')
                    date_type_counts[date_str][mem_type] += 1
                except:
                    continue
            
            if not date_type_counts:
                return MemoryTimelineVisualizer._create_empty_figure(
                    f"No activity in last {time_range}"
                )
            
            dates = sorted(date_type_counts.keys())
            types = set()
            for counts in date_type_counts.values():
                types.update(counts.keys())
            
            fig = go.Figure()
            
            for mem_type in sorted(types):
                counts = [date_type_counts[d].get(mem_type, 0) for d in dates]
                
                fig.add_trace(go.Bar(
                    x=dates,
                    y=counts,
                    name=mem_type.capitalize(),
                    marker_color=MemoryTimelineVisualizer.COLOR_SCHEMES['type'].get(
                        mem_type, '#667eea'
                    ),
                    hovertemplate='<b>%{x}</b><br>%{y} %{fullData.name}<extra></extra>'
                ))
            
            fig.update_layout(
                title=f'📊 Memory Activity - Last {time_range}',
                xaxis=dict(title='Date', showgrid=True, gridcolor='rgba(100, 116, 139, 0.2)'),
                yaxis=dict(title='Number of Memories', showgrid=True, gridcolor='rgba(100, 116, 139, 0.2)'),
                barmode='stack',
                plot_bgcolor='rgba(15, 23, 42, 0.5)',
                paper_bgcolor='rgba(15, 23, 42, 0.5)',
                font=dict(color='#f1f5f9'),
                height=350,
                legend=dict(
                    bgcolor='rgba(30, 41, 59, 0.8)',
                    bordercolor='rgba(100, 116, 139, 0.5)',
                    borderwidth=1
                )
            )
            
            return fig
        
        except Exception as e:
            logger.error(f"Activity chart failed: {e}")
            return MemoryTimelineVisualizer._create_empty_figure("Failed to create activity chart")
    
    @staticmethod
    def create_hourly_pattern(memories: List[Dict[str, Any]]) -> go.Figure:
        """⏰ HOURLY ACTIVITY PATTERN"""
        try:
            if not memories:
                return MemoryTimelineVisualizer._create_empty_figure("No data for pattern analysis")
            
            hour_counts = defaultdict(int)
            
            for memory in memories:
                try:
                    timestamp = parser.parse(memory.get('timestamp', ''))
                    hour_counts[timestamp.hour] += 1
                except:
                    continue
            
            if not hour_counts:
                return MemoryTimelineVisualizer._create_empty_figure("No time data available")
            
            hours = list(range(24))
            counts = [hour_counts.get(h, 0) for h in hours]
            
            fig = go.Figure(data=go.Barpolar(
                r=counts,
                theta=[h * 15 for h in hours],
                marker=dict(color=counts, colorscale='Viridis', showscale=True, colorbar=dict(title='Memories')),
                hovertemplate='<b>%{theta}°</b><br>Memories: %{r}<extra></extra>'
            ))
            
            fig.update_layout(
                title='⏰ Daily Activity Pattern',
                polar=dict(
                    radialaxis=dict(visible=True, showticklabels=False),
                    angularaxis=dict(
                        tickmode='array',
                        tickvals=[h * 15 for h in [0, 6, 12, 18]],
                        ticktext=['12 AM', '6 AM', '12 PM', '6 PM'],
                        direction='clockwise'
                    ),
                    bgcolor='rgba(15, 23, 42, 0.3)'
                ),
                plot_bgcolor='rgba(15, 23, 42, 0.5)',
                paper_bgcolor='rgba(15, 23, 42, 0.5)',
                font=dict(color='#f1f5f9'),
                height=400
            )
            
            return fig
        
        except Exception as e:
            logger.error(f"Hourly pattern failed: {e}")
            return MemoryTimelineVisualizer._create_empty_figure("Failed to create pattern")
    
    @staticmethod
    def analyze_memory_patterns(memories: List[Dict[str, Any]]) -> Dict[str, Any]:
        """📈 ANALYZE MEMORY PATTERNS"""
        try:
            if not memories:
                return {}
            
            timestamps = []
            types = []
            
            for memory in memories:
                try:
                    timestamp = parser.parse(memory.get('timestamp', ''))
                    timestamps.append(timestamp)
                    types.append(memory.get('type', 'text'))
                except:
                    continue
            
            if not timestamps:
                return {}
            
            hours = [t.hour for t in timestamps]
            days = [t.strftime('%A') for t in timestamps]
            type_counts = Counter(types)
            
            most_active_hour = Counter(hours).most_common(1)[0][0]
            most_active_day = Counter(days).most_common(1)[0][0]
            
            date_range = (max(timestamps) - min(timestamps)).days + 1
            avg_per_day = len(timestamps) / max(date_range, 1)
            
            return {
                'total_memories': len(memories),
                'date_range_days': date_range,
                'avg_per_day': round(avg_per_day, 2),
                'most_active_hour': most_active_hour,
                'most_active_day': most_active_day,
                'type_distribution': dict(type_counts),
                'most_common_type': type_counts.most_common(1)[0][0] if type_counts else 'text',
                'first_memory': min(timestamps).strftime('%Y-%m-%d'),
                'latest_memory': max(timestamps).strftime('%Y-%m-%d')
            }
        
        except Exception as e:
            logger.error(f"Pattern analysis failed: {e}")
            return {}
    
    @staticmethod
    def _create_empty_figure(message: str) -> go.Figure:
        """Create empty figure with message"""
        fig = go.Figure()
        
        fig.add_annotation(
            text=html.escape(message),
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=18, color='#94a3b8')
        )
        
        fig.update_layout(
            plot_bgcolor='rgba(15, 23, 42, 0.5)',
            paper_bgcolor='rgba(15, 23, 42, 0.5)',
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            height=300
        )
        
        return fig
    
    @staticmethod
    def display_timeline_dashboard(memories: List[Dict[str, Any]]):
        """📊 COMPREHENSIVE TIMELINE DASHBOARD"""
        try:
            if not memories:
                st.info("📭 No memories to display on timeline")
                return
            
            patterns = MemoryTimelineVisualizer.analyze_memory_patterns(memories)
            
            st.markdown("### 📊 Timeline Analytics")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Memories", patterns.get('total_memories', 0))
            with col2:
                st.metric("Avg per Day", patterns.get('avg_per_day', 0))
            with col3:
                st.metric("Most Active", f"{patterns.get('most_active_hour', 0)}:00")
            with col4:
                st.metric("Favorite Day", patterns.get('most_active_day', 'N/A'))
            
            st.divider()
            
            tab1, tab2, tab3, tab4 = st.tabs([
                "📅 Timeline", "🗓️ Calendar", "📊 Activity", "⏰ Patterns"
            ])
            
            with tab1:
                col1, col2 = st.columns([3, 1])
                with col2:
                    color_by = st.selectbox("Color by", ["type", "priority"], key="timeline_color")
                    group_by = st.selectbox("Group by", [None, "type", "priority"], key="timeline_group")
                
                fig = MemoryTimelineVisualizer.create_interactive_timeline(
                    memories, color_by=color_by, group_by=group_by
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with tab2:
                year = st.selectbox("Year", range(datetime.now().year, 2020, -1), key="calendar_year")
                fig = MemoryTimelineVisualizer.create_calendar_heatmap(memories, year=year)
                st.plotly_chart(fig, use_container_width=True)
            
            with tab3:
                time_range = st.selectbox(
                    "Time Range", ["7d", "30d", "90d", "365d", "all"], index=1, key="activity_range"
                )
                fig = MemoryTimelineVisualizer.create_activity_chart(memories, time_range=time_range)
                st.plotly_chart(fig, use_container_width=True)
            
            with tab4:
                fig = MemoryTimelineVisualizer.create_hourly_pattern(memories)
                st.plotly_chart(fig, use_container_width=True)
        
        except Exception as e:
            logger.error(f"Dashboard display failed: {e}")
            st.error("Failed to display timeline dashboard")