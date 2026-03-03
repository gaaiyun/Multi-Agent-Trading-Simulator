"""
Risk Management Agent
Analyzes risk factors and provides risk-adjusted recommendations
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional
import yfinance as yf
from scipy import stats


class RiskAgent:
    """Agent that performs risk analysis on stocks"""
    
    def __init__(self, confidence_weight: float = 0.25):
        self.name = "Risk Agent"
        self.confidence_weight = confidence_weight
        self.description = "Analyzes risk factors and provides risk-adjusted recommendations"
        
    def analyze(self, ticker: str, period: str = "1y") -> Dict[str, Any]:
        """
        Perform risk analysis on a stock
        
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
                    "reasoning": "Insufficient historical data for risk analysis"
                }
            
            # Calculate risk metrics
            risk_metrics = self._calculate_risk_metrics(df, stock)
            score = self._calculate_risk_score(risk_metrics)
            recommendation = self._generate_recommendation(score)
            
            return {
                "agent": self.name,
                "ticker": ticker,
                "score": score,
                "confidence": min(abs(score) / 10, 1.0),
                "recommendation": recommendation,
                "metrics": risk_metrics,
                "reasoning": self._generate_reasoning(risk_metrics, score)
            }
        except Exception as e:
            return {
                "agent": self.name,
                "ticker": ticker,
                "score": 0,
                "confidence": 0.3,
                "recommendation": "HOLD",
                "metrics": {},
                "reasoning": f"Error analyzing risk: {str(e)}",
                "error": str(e)
            }
    
    def _calculate_risk_metrics(self, df: pd.DataFrame, stock: yf.Ticker) -> Dict[str, Any]:
        """Calculate comprehensive risk metrics"""
        metrics = {}
        
        # 1. Volatility measures
        daily_returns = df['Close'].pct_change().dropna()
        metrics['daily_volatility'] = daily_returns.std() * 100
        metrics['annualized_volatility'] = daily_returns.std() * np.sqrt(252) * 100
        
        # 2. Beta (market risk)
        try:
            info = stock.info
            metrics['beta'] = info.get('beta', None)
        except:
            metrics['beta'] = None
        
        # Calculate beta from price data if not available
        if metrics['beta'] is None and len(df) > 200:
            # Use SPY as market proxy
            try:
                spy = yf.Ticker('SPY')
                spy_df = spy.history(period='1y')
                # Align dates
                common_dates = df.index.intersection(spy_df.index)
                if len(common_dates) > 50:
                    df_aligned = df.loc[common_dates]
                    spy_aligned = spy_df.loc[common_dates]
                    stock_returns = df_aligned['Close'].pct_change().dropna()
                    market_returns = spy_aligned['Close'].pct_change().dropna()
                    common_idx = stock_returns.index.intersection(market_returns.index)
                    if len(common_idx) > 50:
                        covariance = np.cov(stock_returns.loc[common_idx], 
                                          market_returns.loc[common_idx])[0, 1]
                        variance = np.var(market_returns.loc[common_idx])
                        metrics['beta'] = covariance / variance if variance > 0 else 1.0
            except:
                metrics['beta'] = 1.0
        
        if metrics['beta'] is None:
            metrics['beta'] = 1.0
        
        # 3. Value at Risk (VaR)
        metrics['var_95'] = daily_returns.quantile(0.05) * 100  # 5th percentile
        metrics['var_99'] = daily_returns.quantile(0.01) * 100  # 1st percentile
        
        # 4. Maximum Drawdown
        cumulative = (1 + daily_returns).cumprod()
        running_max = cumulative.cummax()
        drawdown = (cumulative - running_max) / running_max
        metrics['max_drawdown'] = drawdown.min() * 100
        
        # 5. Sharpe Ratio (assuming 2% risk-free rate)
        risk_free_rate = 0.02 / 252
        excess_returns = daily_returns - risk_free_rate
        if daily_returns.std() > 0:
            metrics['sharpe_ratio'] = np.sqrt(252) * excess_returns.mean() / daily_returns.std()
        else:
            metrics['sharpe_ratio'] = 0
        
        # 6. Sortino Ratio (downside deviation)
        downside_returns = daily_returns[daily_returns < 0]
        if len(downside_returns) > 0 and downside_returns.std() > 0:
            metrics['sortino_ratio'] = np.sqrt(252) * excess_returns.mean() / downside_returns.std()
        else:
            metrics['sortino_ratio'] = metrics['sharpe_ratio']
        
        # 7. Skewness and Kurtosis
        metrics['skewness'] = daily_returns.skew()
        metrics['kurtosis'] = daily_returns.kurtosis()
        
        # 8. Downside capture
        negative_days = daily_returns < 0
        if negative_days.sum() > 0:
            metrics['downside_deviation'] = daily_returns[negative_days].std() * 100
        else:
            metrics['downside_deviation'] = 0
        
        # 9. Average true range (ATR)
        high = df['High']
        low = df['Low']
        close = df['Close'].shift(1)
        tr1 = high - low
        tr2 = abs(high - close)
        tr3 = abs(low - close)
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        metrics['atr_14'] = tr.rolling(window=14).mean().iloc[-1] / df['Close'].iloc[-1] * 100
        
        # 10. Risk-adjusted return
        total_return = (df['Close'].iloc[-1] - df['Close'].iloc[0]) / df['Close'].iloc[0]
        metrics['total_return'] = total_return * 100
        if metrics['annualized_volatility'] > 0:
            metrics['return_to_risk'] = total_return / (metrics['annualized_volatility'] / 100)
        else:
            metrics['return_to_risk'] = 0
        
        # 11. Liquidity risk (using volume)
        metrics['avg_daily_volume'] = df['Volume'].mean()
        volume_volatility = df['Volume'].std() / df['Volume'].mean()
        metrics['volume_volatility'] = volume_volatility * 100
        
        return metrics
    
    def _calculate_risk_score(self, metrics: Dict) -> float:
        """
        Calculate overall risk score (-10 to +10)
        Positive = low risk (good), Negative = high risk (bad)
        """
        score = 0.0
        
        # Volatility score (lower is better)
        if metrics['annualized_volatility'] < 20:
            score += 2
        elif metrics['annualized_volatility'] < 30:
            score += 1
        elif metrics['annualized_volatility'] > 50:
            score -= 2
        elif metrics['annualized_volatility'] > 40:
            score -= 1
        
        # Beta score (closer to 1 is neutral, <1 is defensive, >1 is aggressive)
        beta = metrics['beta']
        if beta is not None:
            if 0.5 <= beta <= 1.2:
                score += 1  # Moderate risk
            elif beta < 0.5:
                score += 2  # Low risk
            elif beta > 1.5:
                score -= 1  # High risk
            if beta > 2:
                score -= 1  # Very high risk
        
        # Maximum drawdown score
        max_dd = metrics['max_drawdown']
        if max_dd > -15:
            score += 2
        elif max_dd > -25:
            score += 1
        elif max_dd < -50:
            score -= 2
        elif max_dd < -35:
            score -= 1
        
        # Sharpe ratio score
        sharpe = metrics['sharpe_ratio']
        if sharpe > 1.5:
            score += 2
        elif sharpe > 1:
            score += 1
        elif sharpe > 0:
            score += 0.5
        elif sharpe < -1:
            score -= 1
        
        # VaR score
        var_95 = metrics['var_95']
        if var_95 > -3:
            score += 1
        elif var_95 < -5:
            score -= 1
        
        # Skewness (positive skew is better)
        skew = metrics['skewness']
        if skew > 0:
            score += 0.5
        elif skew < -1:
            score -= 0.5
        
        # Return to risk ratio
        rtr = metrics['return_to_risk']
        if rtr > 1:
            score += 1
        elif rtr < 0:
            score -= 1
        
        # Volume volatility (lower is better for liquidity)
        if metrics['volume_volatility'] < 50:
            score += 0.5
        elif metrics['volume_volatility'] > 100:
            score -= 0.5
        
        return max(-10, min(10, score))
    
    def _generate_recommendation(self, score: float) -> str:
        """Generate trading recommendation based on risk score"""
        if score >= 5:
            return "STRONG_BUY"  # Very low risk
        elif score >= 2:
            return "BUY"  # Low risk
        elif score >= -2:
            return "HOLD"  # Moderate risk
        elif score >= -5:
            return "SELL"  # High risk
        else:
            return "STRONG_SELL"  # Very high risk
    
    def _generate_reasoning(self, metrics: Dict, score: float) -> str:
        """Generate human-readable reasoning for the analysis"""
        reasons = []
        
        # Volatility assessment
        if metrics['annualized_volatility'] < 25:
            reasons.append(f"Low volatility: {metrics['annualized_volatility']:.1f}% annualized")
        elif metrics['annualized_volatility'] > 40:
            reasons.append(f"High volatility: {metrics['annualized_volatility']:.1f}% annualized")
        
        # Beta
        if metrics['beta']:
            if metrics['beta'] > 1.5:
                reasons.append(f"High beta ({metrics['beta']:.2f}) - more volatile than market")
            elif metrics['beta'] < 0.8:
                reasons.append(f"Low beta ({metrics['beta']:.2f}) - defensive stock")
        
        # Max drawdown
        reasons.append(f"Maximum drawdown: {metrics['max_drawdown']:.1f}%")
        
        # Sharpe ratio
        if metrics['sharpe_ratio'] > 1:
            reasons.append(f"Good risk-adjusted returns (Sharpe: {metrics['sharpe_ratio']:.2f})")
        elif metrics['sharpe_ratio'] < 0:
            reasons.append(f"Poor risk-adjusted returns (Sharpe: {metrics['sharpe_ratio']:.2f})")
        
        # VaR
        reasons.append(f"95% VaR: {metrics['var_95']:.2f}% daily loss")
        
        risk_level = "low" if score > 2 else "high" if score < -2 else "moderate"
        return f"Risk profile is {risk_level}. " + "; ".join(reasons)
