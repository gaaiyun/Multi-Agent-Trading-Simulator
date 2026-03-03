"""
Fundamental Analysis Agent
Analyzes company fundamentals: P/E, P/B, EPS, revenue growth, debt ratios, etc.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional
import yfinance as yf


class FundamentalAgent:
    """Agent that performs fundamental analysis on stocks"""
    
    def __init__(self, confidence_weight: float = 0.25):
        self.name = "Fundamental Agent"
        self.confidence_weight = confidence_weight
        self.description = "Analyzes company financial health and valuation metrics"
        
    def analyze(self, ticker: str, period: str = "1y") -> Dict[str, Any]:
        """
        Perform fundamental analysis on a stock
        
        Args:
            ticker: Stock ticker symbol
            period: Time period for analysis
            
        Returns:
            Dictionary containing analysis results
        """
        try:
            stock = yf.Ticker(ticker)
            info = stock.info
            
            # Get financial data
            fundamentals = self._extract_fundamentals(info)
            score = self._calculate_fundamental_score(fundamentals)
            recommendation = self._generate_recommendation(score, fundamentals)
            
            return {
                "agent": self.name,
                "ticker": ticker,
                "score": score,
                "confidence": min(abs(score) / 10, 1.0),
                "recommendation": recommendation,
                "metrics": fundamentals,
                "reasoning": self._generate_reasoning(fundamentals, score)
            }
        except Exception as e:
            return {
                "agent": self.name,
                "ticker": ticker,
                "score": 0,
                "confidence": 0.3,
                "recommendation": "HOLD",
                "metrics": {},
                "reasoning": f"Error analyzing fundamentals: {str(e)}",
                "error": str(e)
            }
    
    def _extract_fundamentals(self, info: Dict) -> Dict[str, Any]:
        """Extract key fundamental metrics"""
        metrics = {}
        
        # Valuation metrics
        metrics['pe_ratio'] = info.get('trailingPE', None)
        metrics['forward_pe'] = info.get('forwardPE', None)
        metrics['pb_ratio'] = info.get('priceToBook', None)
        metrics['ps_ratio'] = info.get('priceToSalesTrailing12Months', None)
        metrics['peg_ratio'] = info.get('pegRatio', None)
        
        # Profitability metrics
        metrics['profit_margin'] = info.get('profitMargins', None)
        metrics['operating_margin'] = info.get('operatingMargins', None)
        metrics['roe'] = info.get('returnOnEquity', None)
        metrics['roa'] = info.get('returnOnAssets', None)
        
        # Growth metrics
        metrics['revenue_growth'] = info.get('revenueGrowth', None)
        metrics['earnings_growth'] = info.get('earningsGrowth', None)
        
        # Financial health
        metrics['debt_to_equity'] = info.get('debtToEquity', None)
        metrics['current_ratio'] = info.get('currentRatio', None)
        metrics['quick_ratio'] = info.get('quickRatio', None)
        
        # Dividend metrics
        metrics['dividend_yield'] = info.get('dividendYield', None)
        metrics['payout_ratio'] = info.get('payoutRatio', None)
        
        return metrics
    
    def _calculate_fundamental_score(self, metrics: Dict) -> float:
        """
        Calculate overall fundamental score (-10 to +10)
        Positive = bullish, Negative = bearish
        """
        score = 0.0
        components = 0
        
        # Valuation score (lower P/E, P/B is better)
        if metrics.get('pe_ratio'):
            pe = metrics['pe_ratio']
            if pe < 15:
                score += 2
            elif pe < 25:
                score += 1
            elif pe > 40:
                score -= 2
            elif pe > 30:
                score -= 1
            components += 1
        
        if metrics.get('pb_ratio'):
            pb = metrics['pb_ratio']
            if pb < 2:
                score += 1.5
            elif pb < 4:
                score += 0.5
            elif pb > 8:
                score -= 1.5
            components += 1
        
        # Profitability score
        if metrics.get('profit_margin'):
            margin = metrics['profit_margin']
            if margin > 0.2:
                score += 2
            elif margin > 0.1:
                score += 1
            elif margin < 0:
                score -= 2
            components += 1
        
        if metrics.get('roe'):
            roe = metrics['roe']
            if roe > 0.2:
                score += 2
            elif roe > 0.1:
                score += 1
            elif roe < 0:
                score -= 1
            components += 1
        
        # Growth score
        if metrics.get('revenue_growth'):
            growth = metrics['revenue_growth']
            if growth > 0.2:
                score += 2
            elif growth > 0.1:
                score += 1
            elif growth < 0:
                score -= 2
            components += 1
        
        # Financial health score
        if metrics.get('debt_to_equity'):
            dte = metrics['debt_to_equity']
            if dte < 50:
                score += 1
            elif dte > 200:
                score -= 1.5
            components += 1
        
        if metrics.get('current_ratio'):
            cr = metrics['current_ratio']
            if cr > 2:
                score += 1
            elif cr < 1:
                score -= 1.5
            components += 1
        
        # Normalize score to -10 to +10 range
        if components > 0:
            score = (score / components) * (10 / 2)  # Scale appropriately
        
        return max(-10, min(10, score))
    
    def _generate_recommendation(self, score: float, metrics: Dict) -> str:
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
        
        if metrics.get('pe_ratio'):
            pe = metrics['pe_ratio']
            if pe < 15:
                reasons.append(f"Attractive P/E ratio of {pe:.2f}")
            elif pe > 30:
                reasons.append(f"High P/E ratio of {pe:.2f} suggests overvaluation")
        
        if metrics.get('profit_margin'):
            margin = metrics['profit_margin'] * 100
            if margin > 15:
                reasons.append(f"Strong profit margin of {margin:.1f}%")
            elif margin < 0:
                reasons.append(f"Negative profit margin of {margin:.1f}%")
        
        if metrics.get('revenue_growth'):
            growth = metrics['revenue_growth'] * 100
            if growth > 15:
                reasons.append(f"Strong revenue growth of {growth:.1f}%")
            elif growth < 0:
                reasons.append(f"Declining revenue ({growth:.1f}%)")
        
        if metrics.get('debt_to_equity'):
            dte = metrics['debt_to_equity']
            if dte > 150:
                reasons.append(f"High debt-to-equity ratio of {dte:.1f}")
        
        if not reasons:
            reasons.append("Insufficient data for detailed analysis")
        
        sentiment = "bullish" if score > 0 else "bearish" if score < 0 else "neutral"
        return f"Fundamental analysis is {sentiment}. " + "; ".join(reasons)
