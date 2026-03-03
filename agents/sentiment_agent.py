"""
Sentiment Analysis Agent
Analyzes market sentiment from news, social media, and other sources
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List
import yfinance as yf
from datetime import datetime, timedelta


class SentimentAgent:
    """Agent that performs sentiment analysis on stocks"""
    
    def __init__(self, confidence_weight: float = 0.25):
        self.name = "Sentiment Agent"
        self.confidence_weight = confidence_weight
        self.description = "Analyzes market sentiment from news, social media, and trading patterns"
        
    def analyze(self, ticker: str, period: str = "1y") -> Dict[str, Any]:
        """
        Perform sentiment analysis on a stock
        
        Args:
            ticker: Stock ticker symbol
            period: Time period for analysis
            
        Returns:
            Dictionary containing analysis results
        """
        try:
            stock = yf.Ticker(ticker)
            info = stock.info
            df = stock.history(period=period)
            
            # Analyze various sentiment indicators
            sentiment_metrics = self._analyze_sentiment(ticker, info, df)
            score = self._calculate_sentiment_score(sentiment_metrics)
            recommendation = self._generate_recommendation(score)
            
            return {
                "agent": self.name,
                "ticker": ticker,
                "score": score,
                "confidence": min(abs(score) / 10, 1.0),
                "recommendation": recommendation,
                "metrics": sentiment_metrics,
                "reasoning": self._generate_reasoning(sentiment_metrics, score)
            }
        except Exception as e:
            return {
                "agent": self.name,
                "ticker": ticker,
                "score": 0,
                "confidence": 0.3,
                "recommendation": "HOLD",
                "metrics": {},
                "reasoning": f"Error analyzing sentiment: {str(e)}",
                "error": str(e)
            }
    
    def _analyze_sentiment(self, ticker: str, info: Dict, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze various sentiment indicators"""
        metrics = {}
        
        # 1. Price momentum as sentiment proxy
        metrics['momentum_5d'] = (df['Close'].iloc[-1] - df['Close'].iloc[-5]) / df['Close'].iloc[-5] * 100
        metrics['momentum_10d'] = (df['Close'].iloc[-1] - df['Close'].iloc[-10]) / df['Close'].iloc[-10] * 100
        metrics['momentum_20d'] = (df['Close'].iloc[-1] - df['Close'].iloc[-20]) / df['Close'].iloc[-20] * 100
        
        # 2. Volume trends (high volume = strong sentiment)
        metrics['avg_volume_20d'] = df['Volume'].rolling(window=20).mean().iloc[-1]
        metrics['avg_volume_5d'] = df['Volume'].rolling(window=5).mean().iloc[-1]
        metrics['volume_trend'] = (metrics['avg_volume_5d'] - metrics['avg_volume_20d']) / metrics['avg_volume_20d'] * 100
        
        # 3. Volatility as uncertainty measure
        metrics['volatility_20d'] = df['Close'].rolling(window=20).std().iloc[-1] / df['Close'].rolling(window=20).mean().iloc[-1] * 100
        metrics['volatility_5d'] = df['Close'].rolling(window=5).std().iloc[-1] / df['Close'].rolling(window=5).mean().iloc[-1] * 100
        
        # 4. Intraday sentiment (using Open/Close relationship)
        recent_days = df.tail(10)
        bullish_days = (recent_days['Close'] > recent_days['Open']).sum()
        metrics['bullish_day_ratio'] = bullish_days / len(recent_days)
        
        # 5. Gap analysis (overnight sentiment)
        if len(df) > 1:
            gaps = []
            for i in range(1, min(10, len(df))):
                gap = (df['Open'].iloc[-i] - df['Close'].iloc[-i-1]) / df['Close'].iloc[-i-1] * 100
                gaps.append(gap)
            metrics['avg_gap'] = np.mean(gaps) if gaps else 0
        else:
            metrics['avg_gap'] = 0
        
        # 6. 52-week position (investor psychology)
        if 'fiftyTwoWeekLow' in info and 'fiftyTwoWeekHigh' in info:
            low = info['fiftyTwoWeekLow']
            high = info['fiftyTwoWeekHigh']
            current = info.get('currentPrice', df['Close'].iloc[-1])
            if high > low:
                metrics['position_52w'] = (current - low) / (high - low) * 100
            else:
                metrics['position_52w'] = 50
        else:
            metrics['position_52w'] = 50
        
        # 7. Analyst recommendations (if available)
        if 'recommendationKey' in info:
            rec_map = {
                'strong_buy': 2,
                'buy': 1,
                'hold': 0,
                'sell': -1,
                'strong_sell': -2
            }
            metrics['analyst_rec'] = rec_map.get(info['recommendationKey'], 0)
        else:
            metrics['analyst_rec'] = 0
        
        # 8. Short interest proxy (using volume spikes on down days)
        down_days = df[df['Close'] < df['Open']].tail(20)
        if len(down_days) > 0:
            metrics['down_volume_ratio'] = down_days['Volume'].mean() / df['Volume'].tail(20).mean()
        else:
            metrics['down_volume_ratio'] = 1.0
        
        return metrics
    
    def _calculate_sentiment_score(self, metrics: Dict) -> float:
        """
        Calculate overall sentiment score (-10 to +10)
        Positive = bullish sentiment, Negative = bearish sentiment
        """
        score = 0.0
        
        # Momentum score (recent performance influences sentiment)
        if metrics['momentum_5d'] > 5:
            score += 2
        elif metrics['momentum_5d'] > 0:
            score += 1
        elif metrics['momentum_5d'] < -5:
            score -= 2
        elif metrics['momentum_5d'] < 0:
            score -= 1
        
        # Volume trend (increasing volume = stronger sentiment)
        if metrics['volume_trend'] > 20 and metrics['momentum_5d'] > 0:
            score += 1.5  # High volume on up move
        elif metrics['volume_trend'] > 20 and metrics['momentum_5d'] < 0:
            score -= 1.5  # High volume on down move
        
        # Volatility (high volatility = uncertain sentiment)
        if metrics['volatility_20d'] < 2:
            score += 0.5  # Low volatility = confident sentiment
        elif metrics['volatility_20d'] > 5:
            score -= 0.5  # High volatility = uncertain
        
        # Bullish day ratio
        if metrics['bullish_day_ratio'] > 0.7:
            score += 2
        elif metrics['bullish_day_ratio'] > 0.5:
            score += 1
        elif metrics['bullish_day_ratio'] < 0.3:
            score -= 2
        elif metrics['bullish_day_ratio'] < 0.5:
            score -= 1
        
        # Gap analysis (positive gaps = bullish overnight sentiment)
        if metrics['avg_gap'] > 1:
            score += 1
        elif metrics['avg_gap'] < -1:
            score -= 1
        
        # 52-week position
        if metrics['position_52w'] > 80:
            score += 1  # Near highs - bullish
        elif metrics['position_52w'] < 20:
            score -= 1  # Near lows - bearish
        
        # Analyst recommendations
        score += metrics['analyst_rec'] * 0.5
        
        # Short interest proxy
        if metrics['down_volume_ratio'] > 1.5:
            score -= 1  # High volume on down days = selling pressure
        
        return max(-10, min(10, score))
    
    def _generate_recommendation(self, score: float) -> str:
        """Generate trading recommendation based on score"""
        if score >= 5:
            return "STRONG_BUY"
        elif score >= 2:
            return "BUY"
        elif score >= -2:
            return "HOLD"
        elif score >= -5:
            return "SELL"
        else:
            return "STRONG_SELL"
    
    def _generate_reasoning(self, metrics: Dict, score: float) -> str:
        """Generate human-readable reasoning for the analysis"""
        reasons = []
        
        # Momentum
        if metrics['momentum_5d'] > 5:
            reasons.append(f"Strong 5-day momentum: +{metrics['momentum_5d']:.1f}%")
        elif metrics['momentum_5d'] < -5:
            reasons.append(f"Weak 5-day momentum: {metrics['momentum_5d']:.1f}%")
        
        # Volume
        if metrics['volume_trend'] > 20:
            reasons.append(f"Volume surge: +{metrics['volume_trend']:.1f}% vs 20-day avg")
        
        # Bullish days
        if metrics['bullish_day_ratio'] > 0.6:
            reasons.append(f"{metrics['bullish_day_ratio']*100:.0f}% bullish days in last 10 sessions")
        elif metrics['bullish_day_ratio'] < 0.4:
            reasons.append(f"Only {metrics['bullish_day_ratio']*100:.0f}% bullish days recently")
        
        # 52-week position
        if metrics['position_52w'] > 70:
            reasons.append(f"Trading near 52-week highs ({metrics['position_52w']:.0f}% of range)")
        elif metrics['position_52w'] < 30:
            reasons.append(f"Trading near 52-week lows ({metrics['position_52w']:.0f}% of range)")
        
        # Analyst sentiment
        if metrics['analyst_rec'] > 0:
            reasons.append("Analyst recommendations are positive")
        elif metrics['analyst_rec'] < 0:
            reasons.append("Analyst recommendations are negative")
        
        sentiment = "bullish" if score > 0 else "bearish" if score < 0 else "neutral"
        return f"Market sentiment is {sentiment}. " + "; ".join(reasons)
