"""
Unit tests for voting system
"""

import pytest
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from voting_system import VotingSystem, AgentVote, VotingResult, Recommendation


class TestVotingSystem:
    """Tests for VotingSystem"""
    
    def setup_method(self):
        """Set up test fixtures"""
        self.voting_system = VotingSystem()
    
    def test_initialization(self):
        """Test voting system initializes correctly"""
        assert self.voting_system.default_weights is not None
        assert len(self.voting_system.default_weights) == 4
    
    def test_vote_with_sample_results(self):
        """Test voting with sample agent results"""
        agent_results = [
            {
                'agent': 'Fundamental Agent',
                'recommendation': 'BUY',
                'score': 3.5,
                'confidence': 0.8,
                'reasoning': 'Strong fundamentals'
            },
            {
                'agent': 'Technical Agent',
                'recommendation': 'BUY',
                'score': 4.0,
                'confidence': 0.7,
                'reasoning': 'Bullish technicals'
            },
            {
                'agent': 'Sentiment Agent',
                'recommendation': 'HOLD',
                'score': 0.5,
                'confidence': 0.6,
                'reasoning': 'Mixed sentiment'
            },
            {
                'agent': 'Risk Agent',
                'recommendation': 'BUY',
                'score': 2.0,
                'confidence': 0.75,
                'reasoning': 'Moderate risk'
            }
        ]
        
        result = self.voting_system.vote(agent_results)
        
        assert isinstance(result, VotingResult)
        assert result.final_recommendation in ['STRONG_BUY', 'BUY', 'HOLD', 'SELL', 'STRONG_SELL']
        assert isinstance(result.final_score, float)
        assert 0 <= result.consensus_strength <= 1
    
    def test_vote_returns_voting_result(self):
        """Test that vote returns proper VotingResult"""
        agent_results = [
            {'agent': 'Fundamental Agent', 'recommendation': 'BUY', 'score': 2, 'confidence': 0.8, 'reasoning': 'Test'},
            {'agent': 'Technical Agent', 'recommendation': 'BUY', 'score': 3, 'confidence': 0.7, 'reasoning': 'Test'},
        ]
        
        result = self.voting_system.vote(agent_results)
        
        assert hasattr(result, 'final_recommendation')
        assert hasattr(result, 'final_score')
        assert hasattr(result, 'consensus_strength')
        assert hasattr(result, 'agent_votes')
        assert hasattr(result, 'weighted_scores')
        assert hasattr(result, 'reasoning_summary')
    
    def test_unanimous_vote(self):
        """Test voting when all agents agree"""
        agent_results = [
            {'agent': 'Fundamental Agent', 'recommendation': 'STRONG_BUY', 'score': 8, 'confidence': 0.9, 'reasoning': 'Test'},
            {'agent': 'Technical Agent', 'recommendation': 'STRONG_BUY', 'score': 7, 'confidence': 0.9, 'reasoning': 'Test'},
            {'agent': 'Sentiment Agent', 'recommendation': 'STRONG_BUY', 'score': 6, 'confidence': 0.9, 'reasoning': 'Test'},
            {'agent': 'Risk Agent', 'recommendation': 'STRONG_BUY', 'score': 5, 'confidence': 0.9, 'reasoning': 'Test'},
        ]
        
        result = self.voting_system.vote(agent_results)
        
        assert result.final_recommendation == 'STRONG_BUY'
        assert result.consensus_strength == 1.0  # Perfect consensus
    
    def test_disagreement_detection(self):
        """Test detection of agent disagreement"""
        agent_results = [
            {'agent': 'Fundamental Agent', 'recommendation': 'STRONG_BUY', 'score': 8, 'confidence': 0.9, 'reasoning': 'Test'},
            {'agent': 'Technical Agent', 'recommendation': 'STRONG_SELL', 'score': -8, 'confidence': 0.9, 'reasoning': 'Test'},
            {'agent': 'Sentiment Agent', 'recommendation': 'HOLD', 'score': 0, 'confidence': 0.9, 'reasoning': 'Test'},
            {'agent': 'Risk Agent', 'recommendation': 'HOLD', 'score': 0, 'confidence': 0.9, 'reasoning': 'Test'},
        ]
        
        result = self.voting_system.vote(agent_results)
        
        has_disagreement, explanation = self.voting_system.detect_disagreement(result)
        assert has_disagreement == True
    
    def test_custom_weights(self):
        """Test voting with custom weights"""
        agent_results = [
            {'agent': 'Fundamental Agent', 'recommendation': 'BUY', 'score': 2, 'confidence': 0.8, 'reasoning': 'Test'},
            {'agent': 'Technical Agent', 'recommendation': 'SELL', 'score': -2, 'confidence': 0.8, 'reasoning': 'Test'},
        ]
        
        custom_weights = {
            'Fundamental Agent': 0.8,
            'Technical Agent': 0.2
        }
        
        result = self.voting_system.vote(agent_results, custom_weights=custom_weights)
        
        # Fundamental should dominate
        assert result.final_recommendation in ['BUY', 'HOLD']
    
    def test_get_vote_breakdown(self):
        """Test vote breakdown DataFrame generation"""
        agent_results = [
            {'agent': 'Fundamental Agent', 'recommendation': 'BUY', 'score': 2, 'confidence': 0.8, 'reasoning': 'Test'},
            {'agent': 'Technical Agent', 'recommendation': 'BUY', 'score': 3, 'confidence': 0.7, 'reasoning': 'Test'},
        ]
        
        result = self.voting_system.vote(agent_results)
        breakdown_df = self.voting_system.get_vote_breakdown(result)
        
        assert len(breakdown_df) == 2
        assert 'Agent' in breakdown_df.columns
        assert 'Recommendation' in breakdown_df.columns
        assert 'Score' in breakdown_df.columns
    
    def test_confidence_adjusted_weights(self):
        """Test confidence-adjusted weight calculation"""
        agent_results = [
            {'agent': 'Fundamental Agent', 'recommendation': 'BUY', 'score': 2, 'confidence': 1.0, 'reasoning': 'Test'},
            {'agent': 'Technical Agent', 'recommendation': 'BUY', 'score': 3, 'confidence': 0.5, 'reasoning': 'Test'},
        ]
        
        adjusted = self.voting_system.get_confidence_adjusted_weights(agent_results)
        
        # Fundamental should have higher adjusted weight due to higher confidence
        assert adjusted['Fundamental Agent'] > adjusted['Technical Agent']
    
    def test_score_to_recommendation_mapping(self):
        """Test score to recommendation conversion"""
        assert self.voting_system._score_to_recommendation(2.0) == 'STRONG_BUY'
        assert self.voting_system._score_to_recommendation(1.0) == 'BUY'
        assert self.voting_system._score_to_recommendation(0.0) == 'HOLD'
        assert self.voting_system._score_to_recommendation(-1.0) == 'SELL'
        assert self.voting_system._score_to_recommendation(-2.0) == 'STRONG_SELL'
    
    def test_consensus_calculation(self):
        """Test consensus strength calculation"""
        # Perfect agreement
        votes = [
            AgentVote('Agent1', 'BUY', 2, 0.8, 0.25, 'Test'),
            AgentVote('Agent2', 'BUY', 3, 0.8, 0.25, 'Test'),
            AgentVote('Agent3', 'BUY', 2, 0.8, 0.25, 'Test'),
        ]
        consensus = self.voting_system._calculate_consensus(votes)
        assert consensus == 1.0
        
        # Complete disagreement
        votes_mixed = [
            AgentVote('Agent1', 'STRONG_BUY', 8, 0.8, 0.25, 'Test'),
            AgentVote('Agent2', 'STRONG_SELL', -8, 0.8, 0.25, 'Test'),
        ]
        consensus_mixed = self.voting_system._calculate_consensus(votes_mixed)
        assert consensus_mixed < 1.0
    
    def test_reasoning_aggregation(self):
        """Test reasoning aggregation"""
        votes = [
            AgentVote('Fundamental Agent', 'BUY', 2, 0.8, 0.25, 'Strong earnings'),
            AgentVote('Technical Agent', 'BUY', 3, 0.7, 0.25, 'Bullish pattern'),
        ]
        
        result = VotingResult(
            final_recommendation='BUY',
            final_score=2.5,
            consensus_strength=1.0,
            agent_votes=votes,
            weighted_scores={'Fundamental Agent': 0.4, 'Technical Agent': 0.42},
            reasoning_summary=''
        )
        
        summary = self.voting_system._aggregate_reasoning(votes, 'BUY')
        assert 'BUY' in summary
        assert 'Fundamental Agent' in summary
        assert 'Technical Agent' in summary


class TestRecommendationEnum:
    """Tests for Recommendation enum"""
    
    def test_recommendation_values(self):
        """Test recommendation enum values"""
        assert Recommendation.STRONG_BUY.value == 2
        assert Recommendation.BUY.value == 1
        assert Recommendation.HOLD.value == 0
        assert Recommendation.SELL.value == -1
        assert Recommendation.STRONG_SELL.value == -2


class TestAgentVote:
    """Tests for AgentVote dataclass"""
    
    def test_agent_vote_creation(self):
        """Test AgentVote creation"""
        vote = AgentVote(
            agent_name='Test Agent',
            recommendation='BUY',
            score=3.5,
            confidence=0.8,
            weight=0.25,
            reasoning='Test reasoning'
        )
        
        assert vote.agent_name == 'Test Agent'
        assert vote.recommendation == 'BUY'
        assert vote.score == 3.5
        assert vote.confidence == 0.8
        assert vote.weight == 0.25


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
