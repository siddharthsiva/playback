#!/usr/bin/env python3
"""
Test script for the San Francisco 49ers Playcalling Engine
Validates all components and provides example usage
"""

import sys
import os

def test_imports():
    """Test that all required modules can be imported"""
    print("🧪 Testing imports...")
    
    try:
        import pandas as pd
        import numpy as np
        from niners_playcaller import NinersPlaycallEngine, create_game_situation, PlayType
        from data_analysis import NinersDataAnalyzer
        print("✅ All imports successful")
        return True
    except Exception as e:
        print(f"❌ Import failed: {e}")
        return False

def test_playcalling_engine():
    """Test the core playcalling engine functionality"""
    print("\n🏈 Testing playcalling engine...")
    
    try:
        from niners_playcaller import NinersPlaycallEngine, create_game_situation
        
        # Initialize engine
        engine = NinersPlaycallEngine()
        
        # Test basic recommendation
        situation = create_game_situation(
            down=3,
            distance=6,
            field_position=35,
            time_remaining=300,
            score_differential=-3
        )
        
        recommendation = engine.recommend_play(situation)
        
        print(f"✅ Generated recommendation: {recommendation.play_type.value}")
        print(f"   Success rate: {recommendation.success_probability:.1%}")
        print(f"   Expected yards: {recommendation.expected_yards}")
        
        return True
        
    except Exception as e:
        print(f"❌ Playcalling engine test failed: {e}")
        return False

def test_data_analyzer():
    """Test the data analysis module"""
    print("\n📊 Testing data analyzer...")
    
    try:
        from data_analysis import NinersDataAnalyzer
        
        analyzer = NinersDataAnalyzer()
        
        # Generate sample data
        df = analyzer.load_historical_data()
        print(f"✅ Generated {len(df)} sample plays")
        
        # Test analysis
        analysis = analyzer.analyze_play_tendencies(df)
        
        best_play = max(analysis['success_by_play_type'], 
                       key=analysis['success_by_play_type'].get)
        best_rate = analysis['success_by_play_type'][best_play]
        
        print(f"✅ Analysis complete - Best play: {best_play} ({best_rate:.1%} success)")
        
        return True
        
    except Exception as e:
        print(f"❌ Data analyzer test failed: {e}")
        return False

def test_interactive_scenarios():
    """Test various game scenarios"""
    print("\n🎯 Testing game scenarios...")
    
    try:
        from niners_playcaller import NinersPlaycallEngine, create_game_situation
        
        engine = NinersPlaycallEngine()
        
        scenarios = [
            ("Goal Line Stand", 4, 1, 2, 180, -3),
            ("Red Zone First", 1, 10, 15, 720, 7),
            ("Two-Minute Drill", 2, 8, 45, 95, -4),
            ("Third and Long", 3, 12, 55, 420, 0)
        ]
        
        for name, down, distance, field_pos, time_rem, score_diff in scenarios:
            situation = create_game_situation(
                down=down,
                distance=distance,
                field_position=field_pos,
                time_remaining=time_rem,
                score_differential=score_diff
            )
            
            recommendation = engine.recommend_play(situation)
            
            print(f"✅ {name}: {recommendation.play_type.value} "
                  f"({recommendation.success_probability:.1%} success)")
        
        return True
        
    except Exception as e:
        print(f"❌ Scenario testing failed: {e}")
        return False

def demo_usage():
    """Demonstrate typical usage of the system"""
    print("\n🚀 Demo: 49ers vs Cardinals, 4th Quarter")
    print("=" * 50)
    
    try:
        from niners_playcaller import NinersPlaycallEngine, create_game_situation
        
        engine = NinersPlaycallEngine()
        
        # Late game scenario
        situation = create_game_situation(
            down=3,
            distance=7,
            field_position=42,  # Opponent 42 yard line
            time_remaining=125,  # 2:05 left
            score_differential=-3,  # Down by 3
            quarter=4,
            timeouts=2
        )
        
        recommendation = engine.recommend_play(situation)
        
        print(f"Situation: 3rd & {situation.distance} at opponent {situation.field_position}")
        print(f"Time: Q4, {situation.time_remaining//60}:{situation.time_remaining%60:02d}")
        print(f"Score: Trailing by 3")
        print(f"Red Zone: {'Yes' if situation.red_zone else 'No'}")
        print(f"Two-Minute: {'Yes' if situation.two_minute_warning else 'No'}")
        
        print(f"\n🎯 RECOMMENDATION:")
        print(f"Play: {recommendation.play_type.value.replace('_', ' ').title()}")
        print(f"Formation: {recommendation.formation.value.replace('_', ' ').title()}")
        print(f"Success Rate: {recommendation.success_probability:.1%}")
        print(f"Expected Yards: {recommendation.expected_yards:.1f}")
        print(f"Confidence: {recommendation.confidence_score:.1%}")
        print(f"Reasoning: {recommendation.reasoning}")
        
        print(f"\n🥈 ALTERNATIVES:")
        for alt_play, score in recommendation.alternative_plays[:2]:
            print(f"   {alt_play.value.replace('_', ' ').title()}: {score:.3f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        return False

def main():
    """Run all tests"""
    print("🏈 San Francisco 49ers Playcalling Engine - Test Suite")
    print("=" * 60)
    
    tests = [
        test_imports,
        test_playcalling_engine,
        test_data_analyzer,
        test_interactive_scenarios,
        demo_usage
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
    
    print(f"\n📊 TEST RESULTS:")
    print(f"   Passed: {passed}/{total}")
    
    if passed == total:
        print("🎉 All tests passed! The 49ers Playcalling Engine is ready!")
        print("\nNext steps:")
        print("1. Run the Jupyter notebook: niners_analytics.ipynb")
        print("2. Start the dashboard: streamlit run dashboard.py")
        print("3. Explore the interactive features")
        print("\nGo Niners! 🔴⚡")
    else:
        print(f"⚠️ {total-passed} test(s) failed. Check the output above.")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())