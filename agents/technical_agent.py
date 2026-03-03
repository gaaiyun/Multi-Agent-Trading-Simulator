"""
Technical Analysis Agent
Analyzes price patterns, trends, and technical indicators
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional
import yfinance as yf


class TechnicalAgent:
    """Agent that performs technical analysis on stocks"""
    
    def __init__(self, confidence_weight: float = 0.25):
        self.name = "Technical Agent"
        self.confidence_weight = confidence_weight
        self.description = "Analyzes price patterns, trends, and technical indicators"
        
    def analyze(self, ticker: str, period: str = "1y") -> Dict[str, Any]:
        """
        Perform technical analysis on a stock
        
        Args:
            ticker: Stock ticker symbol
            period: Time period for analysis
            
        Returns:
            Dictionary containing analysis results
        """
        try:
            stock = yf.Ticker(ticker)
            df = stock.history(period=period)
            
            if len(df) < 50:
                return {
                    "agent": self.name,
                    "ticker": ticker,
                    "score": 0,
                    "confidence": 0.3,
                    "recommendation": "HOLD",
                    "metrics": {},
                    "reasoning": "Insufficient historical data for technical analysis"
                }
            
            # Calculate technical indicators
            indicators = self._calculate_indicators(df)
            score = self._calculate_technical_score(df, indicators)
            recommendation = self._generate_recommendation(score)
            
            return {
                "agent": self.name,
                "ticker": ticker,
                "score": score,
                "confidence": min(abs(score) / 10, 1.0),
                "recommendation": recommendation,
                "metrics": indicators,
                "reasoning": self._generate_reasoning(df, indicators, score)
            }
        except Exception as e:
            return {
                "agent": self.name,
                "ticker": ticker,
                "score": 0,
                "confidence": 0.3,
                "recommendation": "HOLD",
                "metrics": {},
                "reasoning": f"Error analyzing technicals: {str(e)}",
                "error": str(e)
            }
    
    def _calculate_indicators(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Calculate technical indicators"""
        indicators = {}
        
        # Moving averages
        indicators['sma_20'] = df['Close'].rolling(window=20).mean().iloc[-1]
        indicators['sma_50'] = df['Close'].rolling(window=50).mean().iloc[-1]
        indicators['sma_200'] = df['Close'].rolling(window=200).mean().iloc[-1] if len(df) >= 200 else None
        indicators['ema_12'] = df['Close'].ewm(span=12).mean().iloc[-1]
        indicators['ema_26'] = df['Close'].ewm(span=26).mean().iloc[-1]
        
        # Current price
        current_price = df['Close'].iloc[-1]
        indicators['current_price'] = current_price
        
        # Price vs moving averages
        indicators['price_vs_sma20'] = (current_price - indicators['sma_20']) / indicators['sma_20'] * 100
        indicators['price_vs_sma50'] = (current_price - indicators['sma_50']) / indicators['sma_50'] * 100
        
        # MACD
        indicators['macd'] = indicators['ema_12'] - indicators['ema_26']
        indicators['macd_signal'] = df['Close'].ewm(span=9).mean().iloc[-1]
        
        # RSI
        indicators['rsi'] = self._calculate_rsi(df['Close'], 14)
        
        # Bollinger Bands
        bb_middle = df['Close'].rolling(window=20).mean().iloc[-1]
        bb_std = df['Close'].rolling(window=20).std().iloc[-1]
        indicators['bb_upper'] = bb_middle + 2 * bb_std
        indicators['bb_lower'] = bb_middle - 2 * bb_std
        indicators['bb_position'] = (current_price - indicators['bb_lower']) / (indicators['bb_upper'] - indicators['bb_lower'])
        
        # Volume analysis
        indicators['avg_volume'] = df['Volume'].rolling(window=20).mean().iloc[-1]
        indicators['current_volume'] = df['Volume'].iloc[-1]
        indicators['volume_ratio'] = indicators['current_volume'] / indicators['avg_volume']
        
        # Trend indicators
        indicators['trend_5d'] = (df['Close'].iloc[-1] - df['Close'].iloc[-5]) / df['Close'].iloc[-5] * 100
        indicators['trend_10d'] = (df['Close'].iloc[-1] - df['Close'].iloc[-10]) / df['Close'].iloc[-10] * 100
        indicators['trend_20d'] = (df['Close'].iloc[-1] - df['Close'].iloc[-20]) / df['Close'].iloc[-20] * 100
        
        # Support/Resistance
        indicators['support'] = df['Close'].rolling(window=20).min().iloc[-1]
        indicators['resistance'] = df['Close'].rolling(window=20).max().iloc[-1]
        
        return indicators
    
    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> float:
        """Calculate RSI indicator"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi.iloc[-1]
    
    def _calculate_technical_score(self, df: pd.DataFrame, indicators: Dict) -> float:
        """
        Calculate overall technical score (-10 to +10)
        Positive = bullish, Negative = bearish
        """
        score = 0.0
        
        # Moving average signals
        if indicators['price_vs_sma20'] > 5:
            score += 1.5
        elif indicators['price_vs_sma20'] > 0:
            score += 0.5
        elif indicators['price_vs_sma20'] < -5:
            score -= 1.5
        elif indicators['price_vs_sma20'] < 0:
            score -= 0.5
        
        if indicators['price_vs_sma50'] > 5:
            score += 2
        elif indicators['price_vs_sma50'] > 0:
            score += 1
        elif indicators['price_vs_sma50'] < -5:
            score -= 2
        elif indicators['price_vs_sma50'] < 0:
            score -= 1
        
        # MACD signal
        if indicators['macd'] > 0:
            score += 1.5
        else:
            score -= 1.5
        
        # RSI signals
        rsi = indicators['rsi']
        if 40 <= rsi <= 60:
            score += 0  # Neutral
        elif rsi < 30:
            score += 2  # Oversold - bullish
        elif rsi > 70:
            score -= 2  # Overbought - bearish
        elif rsi < 40:
            score += 1
        elif rsi > 60:
            score -= 1
        
        # Bollinger Bands
        bb_pos = indicators['bb_position']
        if bb_pos < 0.2:
            score += 1.5  # Near lower band - potential bounce
        elif bb_pos > 0.8:
            score -= 1.5  # Near upper band - potential pullback
        
        # Trend signals
        if indicators['trend_5d'] > 0 and indicators['trend_10d'] > 0:
            score += 1
        if indicators['trend_5d'] < 0 and indicators['trend_10d'] < 0:
            score -= 1
        
        # Volume confirmation
        if indicators['volume_ratio'] > 1.5 and indicators['trend_5d'] > 0:
            score += 1  # High volume on uptrend
        elif indicators['volume_ratio'] > 1.5 and indicators['trend_5d'] < 0:
            score -= 1  # High volume on downtrend
        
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
    
    def _generate_reasoning(self, df: pd.DataFrame, indicators: Dict, score: float) -> str:
        """Generate human-readable reasoning for the analysis"""
        reasons = []
        
        # Price position
        if indicators['price_vs_sma20'] > 5:
            reasons.append(f"Price trading {indicators['price_vs_sma20']:.1f}% above SMA20 (bullish)")
        elif indicators['price_vs_sma20'] < -5:
            reasons.append(f"Price trading {indicators['price_vs_sma20']:.1f}% below SMA20 (bearish)")
        
        # RSI
        rsi = indicators['rsi']
        if rsi < 30:
            reasons.append(f"RSI at {rsi:.1f} indicates oversold conditions")
        elif rsi > 70:
            reasons.append(f"RSI at {rsi:.1f} indicates overbought conditions")
        else:
            reasons.append(f"RSI at {rsi:.1f} in neutral territory")
        
        # MACD
        if indicators['macd'] > 0:
            reasons.append("MACD showing bullish momentum")
        else:
            reasons.append("MACD showing bearish momentum")
        
        # Trend
        if indicators['trend_5d'] > 0:
            reasons.append(f"Uptrend: +{indicators['trend_5d']:.1f}% over 5 days")
        else:
            reasons.append(f"Downtrend: {indicators['trend_5d']:.1f}% over 5 days")
        
        sentiment = "bullish" if score > 0 else "bearish" if score < 0 else "neutral"
        return f"Technical analysis is {sentiment}. " + "; ".join(reasons)
