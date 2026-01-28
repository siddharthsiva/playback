"""
San Francisco 49ers Playcalling Engine
Advanced Analytics & Play Recommendations
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import logging

class PlayType(Enum):
    """Play type classifications"""
    RUN_INSIDE = "run_inside"
    RUN_OUTSIDE = "run_outside"
    RUN_POWER = "run_power"
    PASS_SHORT = "pass_short"
    PASS_INTERMEDIATE = "pass_intermediate"
    PASS_DEEP = "pass_deep"
    PLAY_ACTION = "play_action"
    SCREEN = "screen"
    DRAW = "draw"

class Formation(Enum):
    """49ers Formation Types"""
    I_FORM = "i_formation"
    SINGLEBACK = "singleback"
    SHOTGUN = "shotgun"
    PISTOL = "pistol"
    EMPTY = "empty"
    HEAVY = "heavy"

@dataclass
class GameSituation:
    """Current game situation context"""
    down: int
    distance: int
    field_position: int  # Yards from goal line
    time_remaining: int  # Seconds left in half/game
    score_differential: int  # Positive if leading
    quarter: int
    timeouts_remaining: int
    red_zone: bool = False
    two_minute_warning: bool = False
    
    def __post_init__(self):
        self.red_zone = self.field_position <= 20
        self.two_minute_warning = self.time_remaining <= 120

@dataclass
class PlayRecommendation:
    """Recommended play with analytics"""
    play_type: PlayType
    formation: Formation
    success_probability: float
    expected_yards: float
    confidence_score: float
    reasoning: str
    alternative_plays: List[Tuple[PlayType, float]]

class NinersPlaycallEngine:
    """
    San Francisco 49ers Playcalling Engine
    
    Uses advanced analytics to recommend optimal play calls based on:
    - Game situation (down, distance, time, score)
    - Historical 49ers performance data
    - Opponent defensive tendencies
    - Kyle Shanahan's offensive philosophy
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.setup_models()
        self.load_historical_data()
        
    def setup_models(self):
        """Initialize predictive models"""
        # Placeholder for actual ML models
        # In production, these would be trained sklearn/tensorflow models
        self.success_model = None
        self.yards_model = None
        self.logger.info("Models initialized")
        
    def load_historical_data(self):
        """Load 49ers historical performance data"""
        # This would load actual data in production
        self.historical_data = {
            'run_success_rates': {
                1: 0.45,  # 1st down
                2: 0.38,  # 2nd down
                3: 0.25,  # 3rd down
                4: 0.15   # 4th down
            },
            'pass_success_rates': {
                1: 0.52,
                2: 0.48,
                3: 0.35,
                4: 0.28
            },
            'play_action_boost': 0.15,  # PA increases success rate by 15%
            'red_zone_multiplier': 1.2
        }
        
    def recommend_play(self, situation: GameSituation, 
                      opponent_defense: Optional[Dict] = None) -> PlayRecommendation:
        """
        Generate optimal play recommendation for given situation
        
        Args:
            situation: Current game situation
            opponent_defense: Opponent defensive stats (optional)
            
        Returns:
            PlayRecommendation with optimal play and analytics
        """
        
        # Calculate success probabilities for all play types
        play_scores = self._evaluate_all_plays(situation, opponent_defense)
        
        # Apply 49ers-specific adjustments
        adjusted_scores = self._apply_niners_philosophy(play_scores, situation)
        
        # Select optimal play
        best_play_type = max(adjusted_scores.keys(), 
                           key=lambda x: adjusted_scores[x]['composite_score'])
        
        best_play_data = adjusted_scores[best_play_type]
        
        # Generate recommendation
        recommendation = PlayRecommendation(
            play_type=best_play_type,
            formation=self._select_formation(best_play_type, situation),
            success_probability=best_play_data['success_prob'],
            expected_yards=best_play_data['expected_yards'],
            confidence_score=best_play_data['confidence'],
            reasoning=self._generate_reasoning(best_play_type, situation),
            alternative_plays=self._get_alternatives(adjusted_scores, best_play_type)
        )
        
        return recommendation
    
    def _evaluate_all_plays(self, situation: GameSituation, 
                           opponent_defense: Optional[Dict]) -> Dict:
        """Evaluate success probability and expected yards for all play types"""
        
        scores = {}
        
        for play_type in PlayType:
            # Base success rate from historical data
            base_success = self._get_base_success_rate(play_type, situation.down)
            
            # Situational adjustments
            success_prob = self._adjust_for_situation(base_success, play_type, situation)
            
            # Expected yards calculation
            expected_yards = self._calculate_expected_yards(play_type, situation)
            
            # Confidence based on data quality and sample size
            confidence = self._calculate_confidence(play_type, situation)
            
            scores[play_type] = {
                'success_prob': success_prob,
                'expected_yards': expected_yards,
                'confidence': confidence,
                'composite_score': self._composite_score(success_prob, expected_yards, situation)
            }
            
        return scores
    
    def _apply_niners_philosophy(self, scores: Dict, situation: GameSituation) -> Dict:
        """Apply Kyle Shanahan's offensive philosophy adjustments"""
        
        # 49ers love play action - boost PA on early downs
        if situation.down <= 2:
            if PlayType.PLAY_ACTION in scores:
                scores[PlayType.PLAY_ACTION]['success_prob'] *= 1.15
                scores[PlayType.PLAY_ACTION]['expected_yards'] *= 1.1
        
        # Outside zone emphasis
        if PlayType.RUN_OUTSIDE in scores:
            scores[PlayType.RUN_OUTSIDE]['success_prob'] *= 1.05
        
        # Intermediate passing game strength
        if PlayType.PASS_INTERMEDIATE in scores:
            scores[PlayType.PASS_INTERMEDIATE]['success_prob'] *= 1.08
        
        # Red zone adjustments
        if situation.red_zone:
            # 49ers excel at red zone creativity
            if PlayType.PLAY_ACTION in scores:
                scores[PlayType.PLAY_ACTION]['success_prob'] *= 1.2
            if PlayType.SCREEN in scores:
                scores[PlayType.SCREEN]['success_prob'] *= 1.15
        
        # Recalculate composite scores
        for play_type in scores:
            scores[play_type]['composite_score'] = self._composite_score(
                scores[play_type]['success_prob'],
                scores[play_type]['expected_yards'],
                situation
            )
        
        return scores
    
    def _get_base_success_rate(self, play_type: PlayType, down: int) -> float:
        """Get base success rate for play type and down"""
        
        if play_type in [PlayType.RUN_INSIDE, PlayType.RUN_OUTSIDE, PlayType.RUN_POWER, PlayType.DRAW]:
            return self.historical_data['run_success_rates'].get(down, 0.3)
        else:
            return self.historical_data['pass_success_rates'].get(down, 0.4)
    
    def _adjust_for_situation(self, base_rate: float, play_type: PlayType, 
                            situation: GameSituation) -> float:
        """Apply situational adjustments to success rate"""
        
        adjusted_rate = base_rate
        
        # Distance adjustments
        if situation.distance >= 15:  # Long distance
            if play_type in [PlayType.PASS_DEEP, PlayType.PLAY_ACTION]:
                adjusted_rate *= 1.1
            elif play_type in [PlayType.RUN_INSIDE, PlayType.RUN_POWER]:
                adjusted_rate *= 0.7
        
        elif situation.distance <= 3:  # Short distance
            if play_type in [PlayType.RUN_POWER, PlayType.RUN_INSIDE]:
                adjusted_rate *= 1.2
            elif play_type == PlayType.PASS_DEEP:
                adjusted_rate *= 0.8
        
        # Field position adjustments
        if situation.field_position <= 10:  # Goal line
            if play_type in [PlayType.RUN_POWER, PlayType.PLAY_ACTION]:
                adjusted_rate *= 1.15
        
        # Time/score adjustments
        if situation.time_remaining < 120:  # Two-minute drill
            if play_type in [PlayType.PASS_INTERMEDIATE, PlayType.PASS_DEEP]:
                adjusted_rate *= 1.1
            elif play_type in [PlayType.RUN_INSIDE, PlayType.RUN_OUTSIDE]:
                adjusted_rate *= 0.8
        
        return min(adjusted_rate, 0.95)  # Cap at 95%
    
    def _calculate_expected_yards(self, play_type: PlayType, situation: GameSituation) -> float:
        """Calculate expected yards for play type in situation"""
        
        # Base expected yards by play type
        base_yards = {
            PlayType.RUN_INSIDE: 4.2,
            PlayType.RUN_OUTSIDE: 4.8,
            PlayType.RUN_POWER: 3.9,
            PlayType.PASS_SHORT: 6.1,
            PlayType.PASS_INTERMEDIATE: 8.7,
            PlayType.PASS_DEEP: 12.3,
            PlayType.PLAY_ACTION: 9.4,
            PlayType.SCREEN: 5.2,
            PlayType.DRAW: 4.5
        }
        
        expected = base_yards.get(play_type, 5.0)
        
        # Situational adjustments
        if situation.down >= 3:  # Passing down
            if play_type in [PlayType.PASS_INTERMEDIATE, PlayType.PASS_DEEP]:
                expected *= 1.1
        
        if situation.red_zone:  # Red zone compression
            expected *= 0.7
        
        return round(expected, 1)
    
    def _calculate_confidence(self, play_type: PlayType, situation: GameSituation) -> float:
        """Calculate confidence in recommendation based on data quality"""
        
        base_confidence = 0.8
        
        # Higher confidence for common situations
        if situation.down in [1, 2] and 3 <= situation.distance <= 12:
            base_confidence = 0.9
        
        # Lower confidence for unusual situations
        if situation.distance > 20 or situation.down == 4:
            base_confidence = 0.6
        
        return base_confidence
    
    def _composite_score(self, success_prob: float, expected_yards: float, 
                        situation: GameSituation) -> float:
        """Calculate composite score balancing success and expected yards"""
        
        # Weight success probability more heavily on 3rd/4th down
        if situation.down >= 3:
            success_weight = 0.8
            yards_weight = 0.2
        else:
            success_weight = 0.6
            yards_weight = 0.4
        
        # Normalize expected yards (assume max realistic is 15 yards)
        normalized_yards = min(expected_yards / 15.0, 1.0)
        
        return (success_prob * success_weight) + (normalized_yards * yards_weight)
    
    def _select_formation(self, play_type: PlayType, situation: GameSituation) -> Formation:
        """Select optimal formation for play type and situation"""
        
        formation_map = {
            PlayType.RUN_INSIDE: Formation.I_FORM,
            PlayType.RUN_OUTSIDE: Formation.SINGLEBACK,
            PlayType.RUN_POWER: Formation.HEAVY,
            PlayType.PASS_SHORT: Formation.SHOTGUN,
            PlayType.PASS_INTERMEDIATE: Formation.SHOTGUN,
            PlayType.PASS_DEEP: Formation.SHOTGUN,
            PlayType.PLAY_ACTION: Formation.SINGLEBACK,
            PlayType.SCREEN: Formation.SHOTGUN,
            PlayType.DRAW: Formation.SHOTGUN
        }
        
        # Situational overrides
        if situation.two_minute_warning:
            return Formation.SHOTGUN
        
        if situation.distance <= 2:
            return Formation.HEAVY
        
        return formation_map.get(play_type, Formation.SINGLEBACK)
    
    def _generate_reasoning(self, play_type: PlayType, situation: GameSituation) -> str:
        """Generate human-readable reasoning for play selection"""
        
        reasons = []
        
        # Down and distance reasoning
        if situation.down == 1:
            reasons.append("First down - establish rhythm")
        elif situation.down == 2:
            reasons.append("Second down - stay ahead of chains")
        elif situation.down == 3:
            reasons.append("Third down - must convert")
        else:
            reasons.append("Fourth down - go for it")
        
        # Distance reasoning
        if situation.distance <= 3:
            reasons.append(f"Short yardage ({situation.distance} yards)")
        elif situation.distance >= 10:
            reasons.append(f"Long distance ({situation.distance} yards)")
        
        # Situational reasoning
        if situation.red_zone:
            reasons.append("Red zone opportunity")
        
        if situation.two_minute_warning:
            reasons.append("Two-minute drill tempo")
        
        # Play-specific reasoning
        play_reasoning = {
            PlayType.RUN_OUTSIDE: "Outside zone fits 49ers scheme",
            PlayType.PLAY_ACTION: "Play action off strong run game",
            PlayType.PASS_INTERMEDIATE: "Attack intermediate coverage",
            PlayType.RUN_POWER: "Power run in short yardage",
            PlayType.PASS_DEEP: "Take shot downfield"
        }
        
        if play_type in play_reasoning:
            reasons.append(play_reasoning[play_type])
        
        return " | ".join(reasons)
    
    def _get_alternatives(self, scores: Dict, best_play: PlayType) -> List[Tuple[PlayType, float]]:
        """Get alternative play recommendations"""
        
        sorted_plays = sorted(
            scores.items(), 
            key=lambda x: x[1]['composite_score'], 
            reverse=True
        )
        
        # Return top 3 alternatives (excluding the best play)
        alternatives = []
        count = 0
        for play_type, data in sorted_plays:
            if play_type != best_play and count < 3:
                alternatives.append((play_type, data['composite_score']))
                count += 1
        
        return alternatives

# Utility functions
def create_game_situation(down: int, distance: int, field_position: int,
                         time_remaining: int = 900, score_differential: int = 0,
                         quarter: int = 1, timeouts: int = 3) -> GameSituation:
    """Helper function to create GameSituation object"""
    return GameSituation(
        down=down,
        distance=distance,
        field_position=field_position,
        time_remaining=time_remaining,
        score_differential=score_differential,
        quarter=quarter,
        timeouts_remaining=timeouts
    )

if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    engine = NinersPlaycallEngine()
    
    # Example situation: 2nd and 7, midfield, late in game
    situation = create_game_situation(
        down=2, 
        distance=7, 
        field_position=50,
        time_remaining=420,
        score_differential=-3
    )
    
    recommendation = engine.recommend_play(situation)
    
    print(f"Recommended Play: {recommendation.play_type.value}")
    print(f"Formation: {recommendation.formation.value}")
    print(f"Success Probability: {recommendation.success_probability:.1%}")
    print(f"Expected Yards: {recommendation.expected_yards}")
    print(f"Reasoning: {recommendation.reasoning}")
    print("\nAlternatives:")
    for alt_play, score in recommendation.alternative_plays:
        print(f"  {alt_play.value}: {score:.3f}")