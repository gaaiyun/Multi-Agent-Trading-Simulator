"""
Voting System - Multi-Agent Decision Making
Implements weighted voting mechanism for agent consensus
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum


class Recommendation(Enum):
    STRONG_SELL = -2
    SELL = -1
    HOLD = 0
    BUY = 1
    STRONG_BUY = 2


@dataclass
class AgentVote:
    """Represents a single agent's vote"""
    agent_name: str
    recommendation: str
    score: float
    confidence: float
    weight: float
    reasoning: str


@dataclass
class VotingResult:
    """Result of the voting process"""
    final_recommendation: str
    final_score: float
    consensus_strength: float
    agent_votes: List[AgentVote]
    weighted_scores: Dict[str, float]
    reasoning_summary: str


class VotingSystem:
    """
    Implements weighted voting mechanism for multi-agent decision making
    
    Features:
    - Confidence-weighted voting
    - Consensus detection
    - Disagreement flagging
    - Transparent reasoning aggregation
    """
    
    def __init__(self, default_weights: Optional[Dict[str, float]] = None):
        """
        Initialize voting system
        
        Args:
            default_weights: Default weights for each agent type
        """
        self.default_weights = default_weights or {
            'Fundamental Agent': 0.25,
            'Technical Agent': 0.25,
            'Sentiment Agent': 0.25,
            'Risk Agent': 0.25
        }
        
        self.recommendation_map = {
            'STRONG_BUY': 2,
            'BUY': 1,
            'HOLD': 0,
            'SELL': -1,
            'STRONG_SELL': -2
        }
        
        self.score_to_rec = {v: k for k, v in self.recommendation_map.items()}
    
    def vote(self, agent_results: List[Dict[str, Any]], 
             custom_weights: Optional[Dict[str, float]] = None) -> VotingResult:
        """
        Conduct voting among agents
        
        Args:
            agent_results: List of analysis results from each agent
            custom_weights: Optional custom weights for agents
            
        Returns:
            VotingResult with final decision and details
        """
        weights = custom_weights or self.default_weights
        
        # Collect votes
        votes = []
        for result in agent_results:
            agent_name = result.get('agent', 'Unknown')
            vote = AgentVote(
                agent_name=agent_name,
                recommendation=result.get('recommendation', 'HOLD'),
                score=result.get('score', 0),
                confidence=result.get('confidence', 0.5),
                weight=weights.get(agent_name, 0.25),
                reasoning=result.get('reasoning', '')
            )
            votes.append(vote)
        
        # Calculate weighted scores
        weighted_scores = {}
        total_weight = 0
        weighted_sum = 0
        
        for vote in votes:
            rec_value = self.recommendation_map.get(vote.recommendation, 0)
            # Weight = base weight * confidence
            effective_weight = vote.weight * vote.confidence
            weighted_score = rec_value * effective_weight
            weighted_scores[vote.agent_name] = weighted_score
            weighted_sum += weighted_score
            total_weight += effective_weight
        
        # Normalize final score
        if total_weight > 0:
            final_score = weighted_sum / total_weight
        else:
            final_score = 0
        
        # Determine final recommendation
        final_recommendation = self._score_to_recommendation(final_score)
        
        # Calculate consensus strength
        consensus_strength = self._calculate_consensus(votes)
        
        # Generate reasoning summary
        reasoning_summary = self._aggregate_reasoning(votes, final_recommendation)
        
        return VotingResult(
            final_recommendation=final_recommendation,
            final_score=final_score,
            consensus_strength=consensus_strength,
            agent_votes=votes,
            weighted_scores=weighted_scores,
            reasoning_summary=reasoning_summary
        )
    
    def _score_to_recommendation(self, score: float) -> str:
        """Convert numeric score to recommendation string"""
        if score >= 1.5:
            return "STRONG_BUY"
        elif score >= 0.5:
            return "BUY"
        elif score >= -0.5:
            return "HOLD"
        elif score >= -1.5:
            return "SELL"
        else:
            return "STRONG_SELL"
    
    def _calculate_consensus(self, votes: List[AgentVote]) -> float:
        """
        Calculate consensus strength (0 to 1)
        1 = perfect agreement, 0 = complete disagreement
        """
        if len(votes) < 2:
            return 1.0
        
        # Convert recommendations to numeric values
        rec_values = [self.recommendation_map.get(v.recommendation, 0) for v in votes]
        
        # Calculate standard deviation
        std_dev = np.std(rec_values)
        
        # Convert to consensus score (lower std = higher consensus)
        # Max std_dev is 2 (from -2 to +2), so normalize
        consensus = 1 - (std_dev / 2)
        
        return max(0, min(1, consensus))
    
    def _aggregate_reasoning(self, votes: List[AgentVote], final_rec: str) -> str:
        """Aggregate reasoning from all agents"""
        summaries = []
        
        for vote in votes:
            agent_summary = f"{vote.agent_name} ({vote.recommendation}): {vote.reasoning[:100]}..."
            summaries.append(agent_summary)
        
        # Add consensus information
        consensus_pct = self._calculate_consensus(votes) * 100
        
        header = f"Final Decision: {final_rec} (Consensus: {consensus_pct:.0f}%)\n\n"
        return header + "\n".join(summaries)
    
    def get_vote_breakdown(self, voting_result: VotingResult) -> pd.DataFrame:
        """
        Get detailed vote breakdown as DataFrame
        
        Args:
            voting_result: Result from vote() method
            
        Returns:
            DataFrame with vote details
        """
        data = []
        for vote in voting_result.agent_votes:
            data.append({
                'Agent': vote.agent_name,
                'Recommendation': vote.recommendation,
                'Score': vote.score,
                'Confidence': vote.confidence,
                'Weight': vote.weight,
                'Effective Weight': vote.weight * vote.confidence,
                'Weighted Score': voting_result.weighted_scores.get(vote.agent_name, 0)
            })
        
        return pd.DataFrame(data)
    
    def detect_disagreement(self, voting_result: VotingResult) -> Tuple[bool, str]:
        """
        Detect significant disagreement among agents
        
        Returns:
            Tuple of (has_disagreement, explanation)
        """
        if voting_result.consensus_strength < 0.5:
            return True, "Low consensus among agents - significant disagreement detected"
        
        # Check for extreme disagreement (some say buy, some say sell)
        recs = [v.recommendation for v in voting_result.agent_votes]
        has_buy = any(r in ['BUY', 'STRONG_BUY'] for r in recs)
        has_sell = any(r in ['SELL', 'STRONG_SELL'] for r in recs)
        
        if has_buy and has_sell:
            return True, "Agents are split between bullish and bearish views"
        
        return False, "Agents show reasonable agreement"
    
    def get_confidence_adjusted_weights(self, agent_results: List[Dict[str, Any]]) -> Dict[str, float]:
        """
        Calculate confidence-adjusted weights for agents
        
        Args:
            agent_results: List of analysis results from each agent
            
        Returns:
            Dictionary of adjusted weights
        """
        adjusted = {}
        total = 0
        
        for result in agent_results:
            agent_name = result.get('agent', 'Unknown')
            base_weight = self.default_weights.get(agent_name, 0.25)
            confidence = result.get('confidence', 0.5)
            
            # Adjust weight by confidence
            adj_weight = base_weight * confidence
            adjusted[agent_name] = adj_weight
            total += adj_weight
        
        # Normalize to sum to 1
        if total > 0:
            adjusted = {k: v/total for k, v in adjusted.items()}
        
        return adjusted
