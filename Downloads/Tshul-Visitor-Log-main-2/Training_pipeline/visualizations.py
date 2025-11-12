"""
Complete Fixed Visualization Module - No NER, Proper Geographic & Concern Type Analysis
Replace your entire visualizations.py with this code
"""

import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from typing import Optional, Dict

class GrievanceVisualizer:
    """Comprehensive visualization suite for grievance analysis"""
    
    # Color schemes
    SENTIMENT_COLORS = {
        'सकारात्मक (Positive)': '#4CAF50',
        'तटस्थ (Neutral)': '#FFC107',
        'नकारात्मक (Negative)': '#F44336'
    }
    
    # ==================== SENTIMENT VISUALIZATIONS ====================
    
    @staticmethod
    def sentiment_distribution(df) -> Optional[go.Figure]:
        """Sentiment pie chart"""
        if 'sentiment_category' not in df.columns:
            return None
        
        sentiment_counts = df['sentiment_category'].value_counts()
        
        fig = go.Figure(data=[go.Pie(
            labels=sentiment_counts.index,
            values=sentiment_counts.values,
            marker=dict(colors=[GrievanceVisualizer.SENTIMENT_COLORS.get(s, '#CCCCCC') 
                               for s in sentiment_counts.index]),
            textinfo='label+percent+value',
            texttemplate='<b>%{label}</b><br>%{value} (%{percent})',
            hovertemplate='<b>%{label}</b><br>Count: %{value}<br>Percentage: %{percent}<extra></extra>'
        )])
        
        fig.update_layout(
            title={
                'text': 'Sentiment Distribution of Grievances',
                'x': 0.5,
                'xanchor': 'center',
                'font': {'size': 18, 'color': '#333'}
            },
            height=450,
            autosize=True,
            margin=dict(l=50, r=150, t=80, b=50, pad=10),
            showlegend=True,
            legend=dict(
                orientation="v",
                yanchor="middle",
                y=0.5,
                xanchor="left",
                x=1.05,
                font=dict(size=12)
            )
        )
        return fig
    
    @staticmethod
    def sentiment_stars_breakdown(df) -> Optional[go.Figure]:
        """Star rating distribution"""
        if 'sentiment_stars' not in df.columns:
            return None
        
        df['sentiment_stars'] = df['sentiment_stars'].fillna(3).astype(int)
        star_counts = df['sentiment_stars'].value_counts().sort_index()
        
        colors = ['#F44336', '#FF9800', '#FFC107', '#8BC34A', '#4CAF50']
        valid_stars = [s for s in star_counts.index if 1 <= s <= 5]
        
        fig = go.Figure(data=[go.Bar(
            x=[f'{star} ⭐' for star in valid_stars],
            y=[star_counts[star] for star in valid_stars],
            marker=dict(
                color=[colors[star-1] for star in valid_stars],
                line=dict(color='white', width=2)
            ),
            text=[star_counts[star] for star in valid_stars],
            textposition='outside',
            textfont=dict(size=14, color='#333', family='Arial Black')
        )])
        
        fig.update_layout(
            title={
                'text': 'Distribution of Star Ratings (1-5)',
                'x': 0.5,
                'xanchor': 'center',
                'font': {'size': 18, 'color': '#333'}
            },
            xaxis_title='Star Rating',
            yaxis_title='Count',
            height=450,
            autosize=True,
            margin=dict(l=80, r=50, t=100, b=80, pad=10),
            showlegend=False,
            xaxis=dict(automargin=True, tickfont=dict(size=13)),
            yaxis=dict(automargin=True, tickfont=dict(size=12))
        )
        return fig
    
    @staticmethod
    def sentiment_confidence_distribution(df) -> Optional[go.Figure]:
        """Confidence score box plot"""
        if 'sentiment_confidence' not in df.columns or 'sentiment_category' not in df.columns:
            return None
        
        fig = go.Figure()
        
        for sentiment in sorted(df['sentiment_category'].unique()):
            data = df[df['sentiment_category'] == sentiment]['sentiment_confidence']
            fig.add_trace(go.Box(
                y=data,
                name=sentiment,
                marker_color=GrievanceVisualizer.SENTIMENT_COLORS.get(sentiment, '#CCCCCC'),
                boxmean='sd'
            ))
        
        fig.update_layout(
            title={
                'text': 'Sentiment Confidence Score Distribution',
                'x': 0.5,
                'xanchor': 'center',
                'font': {'size': 18, 'color': '#333'}
            },
            yaxis_title='Confidence Score',
            height=450,
            autosize=True,
            margin=dict(l=80, r=50, t=100, b=100, pad=10),
            showlegend=True,
            legend=dict(
                orientation="v",
                yanchor="top",
                y=0.99,
                xanchor="right",
                x=0.99,
                font=dict(size=11)
            ),
            xaxis=dict(automargin=True, tickfont=dict(size=11)),
            yaxis=dict(automargin=True, tickfont=dict(size=12))
        )
        return fig
    
    @staticmethod
    def sentiment_by_gender(df) -> Optional[go.Figure]:
        """Sentiment distribution by gender"""
        if 'gender' not in df.columns or 'sentiment_category' not in df.columns:
            return None
        
        ct = pd.crosstab(df['gender'], df['sentiment_category'], normalize='index') * 100
        ct_counts = pd.crosstab(df['gender'], df['sentiment_category'])
        
        fig = go.Figure()
        
        for sentiment in sorted(ct.columns):
            fig.add_trace(go.Bar(
                name=sentiment,
                x=ct.index,
                y=ct[sentiment],
                marker_color=GrievanceVisualizer.SENTIMENT_COLORS.get(sentiment, '#CCCCCC'),
                text=[f'{pct:.1f}%<br>({cnt})' for pct, cnt in zip(ct[sentiment], ct_counts[sentiment])],
                textposition='auto',
                textfont=dict(size=11)
            ))
        
        fig.update_layout(
            barmode='group',
            title={
                'text': 'Sentiment Distribution by Gender',
                'x': 0.5,
                'xanchor': 'center',
                'font': {'size': 18, 'color': '#333'}
            },
            xaxis_title='Gender',
            yaxis_title='Percentage (%)',
            height=450,
            autosize=True,
            margin=dict(l=80, r=50, t=100, b=120, pad=10),
            legend_title='Sentiment',
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=-0.25,
                xanchor="center",
                x=0.5,
                font=dict(size=11)
            ),
            xaxis=dict(automargin=True, tickfont=dict(size=12)),
            yaxis=dict(automargin=True, tickfont=dict(size=12))
        )
        return fig
    
    # ==================== CATEGORY VISUALIZATIONS ====================
    
    @staticmethod
    def category_distribution(df) -> Optional[go.Figure]:
        """Top categories - horizontal bar"""
        if 'top_category' not in df.columns:
            return None
        
        category_counts = df['top_category'].value_counts().head(10)
        percentages = (category_counts / len(df) * 100).round(1)
        
        fig = go.Figure(data=[go.Bar(
            y=category_counts.index[::-1],  # Reverse for top-to-bottom
            x=category_counts.values[::-1],
            orientation='h',
            marker=dict(
                color=category_counts.values[::-1],
                colorscale='Blues',
                showscale=True,
                colorbar=dict(title="Count", len=0.5, y=0.5, x=1.15)
            ),
            text=[f'{count} ({pct}%)' for count, pct in zip(category_counts.values[::-1], percentages[::-1])],
            textposition='outside',
            textfont=dict(size=13, color='#333', family='Arial'),
            hovertemplate='<b>%{y}</b><br>Count: %{x}<extra></extra>'
        )])
        
        fig.update_layout(
            title={
                'text': 'Top 10 Categories',
                'x': 0.5,
                'xanchor': 'center',
                'font': {'size': 18, 'color': '#333'}
            },
            xaxis_title='Count',
            yaxis_title='',
            height=500,
            autosize=True,
            margin=dict(l=280, r=120, t=80, b=80, pad=10),
            showlegend=False,
            xaxis=dict(automargin=True, tickfont=dict(size=12)),
            yaxis=dict(automargin=True, tickfont=dict(size=12))
        )
        return fig
    
    @staticmethod
    def sentiment_by_category(df) -> Optional[go.Figure]:
        """Sentiment breakdown by top categories"""
        if 'top_category' not in df.columns or 'sentiment_category' not in df.columns:
            return None
        
        top_cats = df['top_category'].value_counts().head(10).index
        df_filtered = df[df['top_category'].isin(top_cats)]
        
        ct = pd.crosstab(df_filtered['top_category'], df_filtered['sentiment_category'])
        
        # Reverse order for better display
        ct = ct.iloc[::-1]
        
        fig = go.Figure()
        
        for sentiment in sorted(ct.columns):
            fig.add_trace(go.Bar(
                name=sentiment,
                y=ct.index,
                x=ct[sentiment],
                orientation='h',
                marker_color=GrievanceVisualizer.SENTIMENT_COLORS.get(sentiment, '#CCCCCC'),
                text=ct[sentiment],
                textposition='auto',
                textfont=dict(size=11)
            ))
        
        fig.update_layout(
            barmode='group',
            title={
                'text': 'Sentiment Distribution by Top 10 Categories',
                'x': 0.5,
                'xanchor': 'center',
                'font': {'size': 18, 'color': '#333'}
            },
            xaxis_title='Count',
            yaxis_title='',
            height=550,
            autosize=True,
            margin=dict(l=280, r=50, t=100, b=120, pad=10),
            legend_title='Sentiment',
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=-0.18,
                xanchor="center",
                x=0.5,
                font=dict(size=11)
            ),
            xaxis=dict(automargin=True, tickfont=dict(size=12)),
            yaxis=dict(automargin=True, tickfont=dict(size=12))
        )
        return fig
    
    # ==================== CONCERN TYPE VISUALIZATIONS ====================
    
    @staticmethod
    def concerntype_distribution(df) -> Optional[go.Figure]:
        """Concern type distribution from original data"""
        if 'concerntype' not in df.columns:
            return None
        
        concern_counts = df['concerntype'].value_counts()
        percentages = (concern_counts / len(df) * 100).round(1)
        
        fig = go.Figure(data=[go.Bar(
            x=concern_counts.index,
            y=concern_counts.values,
            marker=dict(
                color=concern_counts.values,
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title="Count", len=0.5, y=0.5)
            ),
            text=[f'{count}<br>({pct}%)' for count, pct in zip(concern_counts.values, percentages)],
            textposition='outside',
            textfont=dict(size=13, color='#333'),
            hovertemplate='<b>%{x}</b><br>Count: %{y}<extra></extra>'
        )])
        
        fig.update_layout(
            title={
                'text': 'Concern Type Distribution',
                'x': 0.5,
                'xanchor': 'center',
                'font': {'size': 18, 'color': '#333'}
            },
            xaxis_title='Concern Type',
            yaxis_title='Count',
            height=450,
            autosize=True,
            margin=dict(l=80, r=50, t=100, b=150, pad=10),
            xaxis=dict(
                tickangle=-45,
                automargin=True,
                tickfont=dict(size=12)
            ),
            yaxis=dict(automargin=True, tickfont=dict(size=12))
        )
        return fig
    
    @staticmethod
    def sentiment_by_concerntype(df) -> Optional[go.Figure]:
        """Sentiment breakdown by concern type"""
        if 'concerntype' not in df.columns or 'sentiment_category' not in df.columns:
            return None
        
        ct = pd.crosstab(df['concerntype'], df['sentiment_category'])
        
        fig = go.Figure()
        
        for sentiment in sorted(ct.columns):
            fig.add_trace(go.Bar(
                name=sentiment,
                x=ct.index,
                y=ct[sentiment],
                marker_color=GrievanceVisualizer.SENTIMENT_COLORS.get(sentiment, '#CCCCCC'),
                text=ct[sentiment],
                textposition='auto',
                textfont=dict(size=11)
            ))
        
        fig.update_layout(
            barmode='stack',
            title={
                'text': 'Sentiment Distribution by Concern Type',
                'x': 0.5,
                'xanchor': 'center',
                'font': {'size': 18, 'color': '#333'}
            },
            xaxis_title='Concern Type',
            yaxis_title='Count',
            height=500,
            autosize=True,
            margin=dict(l=80, r=50, t=100, b=150, pad=10),
            legend_title='Sentiment',
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=-0.3,
                xanchor="center",
                x=0.5,
                font=dict(size=11)
            ),
            xaxis=dict(
                tickangle=-45,
                automargin=True,
                tickfont=dict(size=12)
            ),
            yaxis=dict(automargin=True, tickfont=dict(size=12))
        )
        return fig
    
    @staticmethod
    def category_by_concerntype(df) -> Optional[go.Figure]:
        """Category vs Concern Type heatmap"""
        if 'concerntype' not in df.columns or 'top_category' not in df.columns:
            return None
        
        top_categories = df['top_category'].value_counts().head(10).index
        df_filtered = df[df['top_category'].isin(top_categories)]
        
        ct = pd.crosstab(df_filtered['concerntype'], df_filtered['top_category'])
        
        fig = go.Figure(data=go.Heatmap(
            z=ct.values,
            x=ct.columns,
            y=ct.index,
            colorscale='Oranges',
            text=ct.values,
            texttemplate='%{text}',
            textfont={"size": 12, "color": "#333"},
            hovertemplate='<b>Concern:</b> %{y}<br><b>Category:</b> %{x}<br><b>Count:</b> %{z}<extra></extra>',
            colorbar=dict(title="Count", len=0.7, y=0.5)
        ))
        
        fig.update_layout(
            title={
                'text': 'Model Category × Original Concern Type Heatmap',
                'x': 0.5,
                'xanchor': 'center',
                'font': {'size': 18, 'color': '#333'}
            },
            xaxis_title='Model Predicted Category',
            yaxis_title='Original Concern Type',
            height=500,
            autosize=True,
            margin=dict(l=150, r=100, t=100, b=180, pad=10),
            xaxis=dict(
                tickangle=-45,
                automargin=True,
                side='bottom',
                tickfont=dict(size=11)
            ),
            yaxis=dict(
                automargin=True,
                tickfont=dict(size=12)
            )
        )
        return fig
    
    # ==================== GEOGRAPHIC VISUALIZATIONS ====================
    
    @staticmethod
    def grievances_by_province(df) -> Optional[go.Figure]:
        """Province distribution from original data"""
        if 'province' not in df.columns:
            return None
        
        province_counts = df['province'].value_counts()
        
        fig = go.Figure(data=[go.Bar(
            x=province_counts.index,
            y=province_counts.values,
            marker=dict(
                color=province_counts.values,
                colorscale='Reds',
                showscale=True,
                colorbar=dict(title="Count", len=0.5, y=0.5)
            ),
            text=province_counts.values,
            textposition='outside',
            textfont=dict(size=13, color='#333')
        )])
        
        fig.update_layout(
            title={
                'text': 'Grievances by Province',
                'x': 0.5,
                'xanchor': 'center',
                'font': {'size': 18, 'color': '#333'}
            },
            xaxis_title='Province',
            yaxis_title='Count',
            height=450,
            autosize=True,
            margin=dict(l=80, r=50, t=100, b=150, pad=10),
            xaxis=dict(
                tickangle=-45,
                automargin=True,
                tickfont=dict(size=12)
            ),
            yaxis=dict(automargin=True, tickfont=dict(size=12))
        )
        return fig
    
    @staticmethod
    def grievances_by_district(df) -> Optional[go.Figure]:
        """Top districts from original data"""
        if 'district' not in df.columns:
            return None
        
        district_counts = df['district'].value_counts().head(20)
        
        fig = go.Figure(data=[go.Bar(
            y=district_counts.index[::-1],
            x=district_counts.values[::-1],
            orientation='h',
            marker=dict(
                color=district_counts.values[::-1],
                colorscale='Greens',
                showscale=True,
                colorbar=dict(title="Count", len=0.5, y=0.5, x=1.15)
            ),
            text=district_counts.values[::-1],
            textposition='outside',
            textfont=dict(size=12, color='#333')
        )])
        
        fig.update_layout(
            title={
                'text': 'Top 20 Districts by Grievance Count',
                'x': 0.5,
                'xanchor': 'center',
                'font': {'size': 18, 'color': '#333'}
            },
            xaxis_title='Count',
            yaxis_title='',
            height=650,
            autosize=True,
            margin=dict(l=180, r=120, t=80, b=80, pad=10),
            xaxis=dict(automargin=True, tickfont=dict(size=12)),
            yaxis=dict(automargin=True, tickfont=dict(size=11))
        )
        return fig
    
    @staticmethod
    def sentiment_by_province(df) -> Optional[go.Figure]:
        """Sentiment distribution per province"""
        if 'province' not in df.columns or 'sentiment_category' not in df.columns:
            return None
        
        ct = pd.crosstab(df['province'], df['sentiment_category'])
        
        fig = go.Figure()
        
        for sentiment in sorted(ct.columns):
            fig.add_trace(go.Bar(
                name=sentiment,
                x=ct.index,
                y=ct[sentiment],
                marker_color=GrievanceVisualizer.SENTIMENT_COLORS.get(sentiment, '#CCCCCC'),
                text=ct[sentiment],
                textposition='auto'
            ))
        
        fig.update_layout(
            barmode='group',
            title={
                'text': 'Sentiment Distribution by Province',
                'x': 0.5,
                'xanchor': 'center',
                'font': {'size': 18, 'color': '#333'}
            },
            xaxis_title='Province',
            yaxis_title='Count',
            height=450,
            autosize=True,
            margin=dict(l=80, r=50, t=100, b=150, pad=10),
            legend_title='Sentiment',
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=-0.35,
                xanchor="center",
                x=0.5,
                font=dict(size=11)
            ),
            xaxis=dict(
                tickangle=-45,
                automargin=True,
                tickfont=dict(size=12)
            ),
            yaxis=dict(automargin=True, tickfont=dict(size=12))
        )
        return fig
    
    @staticmethod
    def sentiment_by_district(df) -> Optional[go.Figure]:
        """Sentiment in top districts - stacked percentage"""
        if 'district' not in df.columns or 'sentiment_category' not in df.columns:
            return None
        
        top_districts = df['district'].value_counts().head(15).index
        df_filtered = df[df['district'].isin(top_districts)]
        
        ct = pd.crosstab(df_filtered['district'], df_filtered['sentiment_category'], normalize='index') * 100
        ct = ct.iloc[::-1]  # Reverse
        
        fig = go.Figure()
        
        for sentiment in sorted(ct.columns):
            fig.add_trace(go.Bar(
                name=sentiment,
                y=ct.index,
                x=ct[sentiment],
                orientation='h',
                marker_color=GrievanceVisualizer.SENTIMENT_COLORS.get(sentiment, '#CCCCCC'),
                text=[f'{val:.1f}%' for val in ct[sentiment]],
                textposition='inside',
                textfont=dict(size=11, color='white')
            ))
        
        fig.update_layout(
            barmode='stack',
            title={
                'text': 'Sentiment Distribution by Top 15 Districts (%)',
                'x': 0.5,
                'xanchor': 'center',
                'font': {'size': 18, 'color': '#333'}
            },
            xaxis_title='Percentage (%)',
            yaxis_title='',
            height=600,
            autosize=True,
            margin=dict(l=180, r=50, t=100, b=120, pad=10),
            legend_title='Sentiment',
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=-0.15,
                xanchor="center",
                x=0.5,
                font=dict(size=11)
            ),
            xaxis=dict(automargin=True, tickfont=dict(size=12)),
            yaxis=dict(automargin=True, tickfont=dict(size=11))
        )
        return fig
    
    @staticmethod
    def province_district_heatmap(df) -> Optional[go.Figure]:
        """Province × District heatmap"""
        if 'province' not in df.columns or 'district' not in df.columns:
            return None
        
        top_districts = df['district'].value_counts().head(20).index
        df_filtered = df[df['district'].isin(top_districts)]
        
        ct = pd.crosstab(df_filtered['district'], df_filtered['province'])
        ct = ct.iloc[::-1]  # Reverse
        
        fig = go.Figure(data=go.Heatmap(
            z=ct.values,
            x=ct.columns,
            y=ct.index,
            colorscale='Blues',
            text=ct.values,
            texttemplate='%{text}',
            textfont={"size": 11, "color": "#333"},
            hovertemplate='<b>District:</b> %{y}<br><b>Province:</b> %{x}<br><b>Count:</b> %{z}<extra></extra>',
            colorbar=dict(title="Count", len=0.7, y=0.5)
        ))
        
        fig.update_layout(
            title={
                'text': 'Top 20 Districts × Provinces Distribution',
                'x': 0.5,
                'xanchor': 'center',
                'font': {'size': 18, 'color': '#333'}
            },
            xaxis_title='Province',
            yaxis_title='District',
            height=750,
            autosize=True,
            margin=dict(l=180, r=100, t=100, b=150, pad=10),
            xaxis=dict(
                tickangle=-45,
                automargin=True,
                side='bottom',
                tickfont=dict(size=11)
            ),
            yaxis=dict(
                automargin=True,
                tickfont=dict(size=11)
            )
        )
        return fig
    
    # ==================== DEMOGRAPHIC VISUALIZATIONS ====================
    
    @staticmethod
    def gender_distribution(df) -> Optional[go.Figure]:
        """Gender distribution from original data"""
        if 'gender' not in df.columns:
            return None
        
        gender_counts = df['gender'].value_counts()
        
        fig = go.Figure(data=[go.Pie(
            labels=gender_counts.index,
            values=gender_counts.values,
            hole=0.3,
            marker=dict(colors=['#2196F3', '#E91E63', '#9C27B0'][:len(gender_counts)]),
            textinfo='label+percent+value',
            texttemplate='<b>%{label}</b><br>%{value} (%{percent})',
            textfont=dict(size=13)
        )])
        
        fig.update_layout(
            title={
                'text': 'Gender Distribution',
                'x': 0.5,
                'xanchor': 'center',
                'font': {'size': 18, 'color': '#333'}
            },
            height=450,
            autosize=True,
            margin=dict(l=50, r=150, t=80, b=50, pad=10),
            showlegend=True,
            legend=dict(
                orientation="v",
                yanchor="middle",
                y=0.5,
                xanchor="left",
                x=1.05,
                font=dict(size=12)
            )
        )
        return fig
    
    @staticmethod
    def top_locations(df) -> Optional[go.Figure]:
        """Top locations from original data"""
        if 'location' not in df.columns:
            return None
        
        location_counts = df['location'].value_counts().head(20)
        
        fig = go.Figure(data=[go.Bar(
            x=location_counts.values[::-1],
            y=location_counts.index[::-1],
            orientation='h',
            marker=dict(
                color=location_counts.values[::-1],
                colorscale='Teal',
                showscale=True,
                colorbar=dict(title="Count", len=0.5, y=0.5, x=1.15)
            ),
            text=location_counts.values[::-1],
            textposition='outside',
            textfont=dict(size=12, color='#333')
        )])
        
        fig.update_layout(
            title={
                'text': 'Top 20 Locations by Grievance Count',
                'x': 0.5,
                'xanchor': 'center',
                'font': {'size': 18, 'color': '#333'}
            },
            xaxis_title='Count',
            yaxis_title='',
            height=650,
            autosize=True,
            margin=dict(l=220, r=120, t=80, b=80, pad=10),
            showlegend=False,
            xaxis=dict(automargin=True, tickfont=dict(size=12)),
            yaxis=dict(
                automargin=True,
                tickfont=dict(size=11)
            )
        )
        return fig
    
    # ==================== ADVANCED ANALYTICS ====================
    
    @staticmethod
    def sentiment_category_matrix(df) -> Optional[go.Figure]:
        """Sentiment × Category comparison matrix"""
        if 'sentiment_category' not in df.columns or 'top_category' not in df.columns:
            return None
        
        top_cats = df['top_category'].value_counts().head(10).index
        df_filtered = df[df['top_category'].isin(top_cats)]
        
        ct = pd.crosstab(df_filtered['top_category'], df_filtered['sentiment_category'])
        ct_pct = pd.crosstab(df_filtered['top_category'], df_filtered['sentiment_category'], 
                            normalize='index') * 100
        
        ct = ct.iloc[::-1]
        ct_pct = ct_pct.iloc[::-1]
        
        annotations = []
        for i, row in enumerate(ct.index):
            for j, col in enumerate(ct.columns):
                annotations.append(
                    dict(
                        text=f"{ct.loc[row, col]}<br>({ct_pct.loc[row, col]:.1f}%)",
                        x=col,
                        y=row,
                        showarrow=False,
                        font=dict(size=11, color='#333')
                    )
                )
        
        fig = go.Figure(data=go.Heatmap(
            z=ct.values,
            x=ct.columns,
            y=ct.index,
            colorscale='RdYlGn',
            hovertemplate='<b>Category:</b> %{y}<br><b>Sentiment:</b> %{x}<br><b>Count:</b> %{z}<extra></extra>',
            colorbar=dict(title="Count", len=0.7, y=0.5)
        ))
        
        fig.update_layout(
            annotations=annotations,
            title={
                'text': 'Model Sentiment × Category Analysis Matrix',
                'x': 0.5,
                'xanchor': 'center',
                'font': {'size': 18, 'color': '#333'}
            },
            xaxis_title='Model Predicted Sentiment',
            yaxis_title='Model Predicted Category',
            height=650,
            autosize=True,
            margin=dict(l=280, r=100, t=100, b=120, pad=10),
            xaxis=dict(
                automargin=True,
                side='bottom',
                tickfont=dict(size=12)
            ),
            yaxis=dict(
                automargin=True,
                tickfont=dict(size=11)
            )
        )
        return fig


def generate_all_visualizations(df: pd.DataFrame) -> Dict[str, str]:
    """
    Generate all visualizations and return as HTML strings
    This is the main function to call from Flask
    
    Args:
        df: Processed DataFrame with sentiment and category analysis
        
    Returns:
        Dictionary mapping visualization names to HTML strings
    """
    viz = GrievanceVisualizer()
    visualizations = {}
    
    # Sentiment Analysis
    if (fig := viz.sentiment_distribution(df)) is not None:
        visualizations['sentiment_pie'] = fig.to_html(include_plotlyjs=False, div_id='sentiment_pie')
    
    if (fig := viz.sentiment_stars_breakdown(df)) is not None:
        visualizations['star_bar'] = fig.to_html(include_plotlyjs=False, div_id='star_bar')
    
    if (fig := viz.sentiment_confidence_distribution(df)) is not None:
        visualizations['sentiment_confidence_box'] = fig.to_html(include_plotlyjs=False, div_id='conf_box')
    
    if (fig := viz.sentiment_by_gender(df)) is not None:
        visualizations['sentiment_by_gender'] = fig.to_html(include_plotlyjs=False, div_id='gender_sent')
    
    # Category Analysis
    if (fig := viz.category_distribution(df)) is not None:
        visualizations['category_bar'] = fig.to_html(include_plotlyjs=False, div_id='cat_bar')
    
    if (fig := viz.sentiment_by_category(df)) is not None:
        visualizations['sentiment_by_category'] = fig.to_html(include_plotlyjs=False, div_id='sent_cat')
    
    # Concern Type Analysis (from original data)
    if (fig := viz.concerntype_distribution(df)) is not None:
        visualizations['concerntype_bar'] = fig.to_html(include_plotlyjs=False, div_id='concern_bar')
    
    if (fig := viz.sentiment_by_concerntype(df)) is not None:
        visualizations['sentiment_by_concerntype'] = fig.to_html(include_plotlyjs=False, div_id='sent_concern')
    
    if (fig := viz.category_by_concerntype(df)) is not None:
        visualizations['category_concerntype_heatmap'] = fig.to_html(include_plotlyjs=False, div_id='cat_concern_heat')
    
    # Geographic Analysis (from original data)
    if (fig := viz.grievances_by_province(df)) is not None:
        visualizations['province_bar'] = fig.to_html(include_plotlyjs=False, div_id='province_bar')
    
    if (fig := viz.grievances_by_district(df)) is not None:
        visualizations['district_bar'] = fig.to_html(include_plotlyjs=False, div_id='district_bar')
    
    if (fig := viz.sentiment_by_province(df)) is not None:
        visualizations['sentiment_by_province'] = fig.to_html(include_plotlyjs=False, div_id='sent_province')
    
    if (fig := viz.sentiment_by_district(df)) is not None:
        visualizations['sentiment_by_district'] = fig.to_html(include_plotlyjs=False, div_id='sent_district')
    
    if (fig := viz.province_district_heatmap(df)) is not None:
        visualizations['province_district_heatmap'] = fig.to_html(include_plotlyjs=False, div_id='prov_dist_heat')
    
    # Demographics (from original data)
    if (fig := viz.gender_distribution(df)) is not None:
        visualizations['gender_pie'] = fig.to_html(include_plotlyjs=False, div_id='gender_pie')
    
    if (fig := viz.top_locations(df)) is not None:
        visualizations['location_bar'] = fig.to_html(include_plotlyjs=False, div_id='location_bar')
    
    # Advanced Analytics
    if (fig := viz.sentiment_category_matrix(df)) is not None:
        visualizations['sentiment_category_matrix'] = fig.to_html(include_plotlyjs=False, div_id='sent_cat_matrix')
    
    return visualizations