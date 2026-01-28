"""
Data Analysis Module for 49ers Playcalling Engine
Handles data processing, model training, and statistical analysis
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
import pickle
import warnings
warnings.filterwarnings('ignore')

class NinersDataAnalyzer:
    """
    Data analysis and model training for 49ers playcalling engine
    """
    
    def __init__(self):
        self.success_model = None
        self.yards_model = None
        self.encoders = {}
        self.feature_importance = {}
        
    def load_historical_data(self, file_path: str = None) -> pd.DataFrame:
        """Load historical 49ers play data"""
        
        if file_path:
            return pd.read_csv(file_path)
        
        # Generate synthetic data for demonstration
        np.random.seed(42)
        n_plays = 1000
        
        data = []
        for _ in range(n_plays):
            down = np.random.choice([1, 2, 3, 4], p=[0.4, 0.3, 0.2, 0.1])
            distance = np.random.normal(8, 3) if down <= 2 else np.random.normal(7, 4)
            distance = max(1, min(25, int(distance)))
            
            field_pos = np.random.randint(1, 100)
            quarter = np.random.randint(1, 5)
            time_remaining = np.random.randint(0, 900)
            score_diff = np.random.randint(-21, 22)
            
            # Play type selection based on situation
            if down >= 3 and distance > 5:
                play_type = np.random.choice(['pass_short', 'pass_intermediate', 'pass_deep'], 
                                           p=[0.4, 0.4, 0.2])
            elif distance <= 3:
                play_type = np.random.choice(['run_inside', 'run_power', 'run_outside'], 
                                           p=[0.5, 0.3, 0.2])
            else:
                play_type = np.random.choice(['run_outside', 'pass_short', 'play_action', 'run_inside'],
                                           p=[0.3, 0.25, 0.25, 0.2])
            
            formation = self._select_formation_for_play(play_type)
            
            # Simulate yards gained and success
            yards_gained = self._simulate_play_outcome(play_type, down, distance, field_pos)
            success = self._determine_success(down, distance, yards_gained)
            
            data.append({
                'down': down,
                'distance': distance,
                'field_position': field_pos,
                'quarter': quarter,
                'time_remaining': time_remaining,
                'score_differential': score_diff,
                'play_type': play_type,
                'formation': formation,
                'yards_gained': yards_gained,
                'success': success
            })
        
        return pd.DataFrame(data)
    
    def _select_formation_for_play(self, play_type: str) -> str:
        """Select realistic formation for play type"""
        formation_map = {
            'run_inside': 'i_formation',
            'run_outside': 'singleback',
            'run_power': 'heavy',
            'pass_short': 'shotgun',
            'pass_intermediate': 'shotgun',
            'pass_deep': 'shotgun',
            'play_action': 'singleback',
            'screen': 'shotgun',
            'draw': 'shotgun'
        }
        return formation_map.get(play_type, 'singleback')
    
    def _simulate_play_outcome(self, play_type: str, down: int, distance: int, field_pos: int) -> int:
        """Simulate realistic play outcome"""
        
        base_yards = {
            'run_inside': 4.2,
            'run_outside': 4.8,
            'run_power': 3.9,
            'pass_short': 6.1,
            'pass_intermediate': 8.7,
            'pass_deep': 12.3,
            'play_action': 9.4,
            'screen': 5.2,
            'draw': 4.5
        }
        
        expected = base_yards.get(play_type, 5.0)
        
        # Add realistic variance
        variance = {
            'run_inside': 2.5,
            'run_outside': 3.0,
            'run_power': 2.0,
            'pass_short': 3.5,
            'pass_intermediate': 5.0,
            'pass_deep': 8.0,
            'play_action': 6.0,
            'screen': 4.0,
            'draw': 3.0
        }.get(play_type, 4.0)
        
        yards = np.random.normal(expected, variance)
        
        # Situational adjustments
        if down >= 3:  # Passing situations
            if 'pass' in play_type:
                yards *= 1.1
            else:
                yards *= 0.8
        
        if field_pos <= 20:  # Red zone
            yards *= 0.7
        
        # Ensure realistic bounds
        yards = max(-5, min(25, int(yards)))
        
        return yards
    
    def _determine_success(self, down: int, distance: int, yards_gained: int) -> bool:
        """Determine if play was successful based on down and distance"""
        
        if down == 1:
            return yards_gained >= max(1, distance * 0.4)
        elif down == 2:
            return yards_gained >= max(1, distance * 0.6)
        else:  # 3rd or 4th down
            return yards_gained >= distance
    
    def prepare_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
        """Prepare features for model training"""
        
        # Create derived features
        df_features = df.copy()
        df_features['red_zone'] = (df_features['field_position'] <= 20).astype(int)
        df_features['two_minute'] = (df_features['time_remaining'] <= 120).astype(int)
        df_features['long_distance'] = (df_features['distance'] >= 10).astype(int)
        df_features['short_distance'] = (df_features['distance'] <= 3).astype(int)
        df_features['trailing'] = (df_features['score_differential'] < 0).astype(int)
        df_features['leading'] = (df_features['score_differential'] > 7).astype(int)
        
        # Encode categorical variables
        categorical_cols = ['play_type', 'formation']
        for col in categorical_cols:
            if col not in self.encoders:
                self.encoders[col] = LabelEncoder()
                df_features[col] = self.encoders[col].fit_transform(df_features[col])
            else:
                df_features[col] = self.encoders[col].transform(df_features[col])
        
        # Select features for modeling
        feature_cols = ['down', 'distance', 'field_position', 'quarter', 'time_remaining',
                       'score_differential', 'play_type', 'formation', 'red_zone', 
                       'two_minute', 'long_distance', 'short_distance', 'trailing', 'leading']
        
        X = df_features[feature_cols]
        y_success = df['success'].astype(int)
        y_yards = df['yards_gained']
        
        return X, y_success, y_yards
    
    def train_models(self, df: pd.DataFrame) -> Dict:
        """Train success probability and expected yards models"""
        
        X, y_success, y_yards = self.prepare_features(df)
        
        # Split data
        X_train, X_test, y_success_train, y_success_test, y_yards_train, y_yards_test = \
            train_test_split(X, y_success, y_yards, test_size=0.2, random_state=42, stratify=y_success)
        
        # Train success probability model
        self.success_model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.success_model.fit(X_train, y_success_train)
        
        # Train expected yards model
        self.yards_model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.yards_model.fit(X_train, y_yards_train)
        
        # Evaluate models
        success_pred = self.success_model.predict(X_test)
        success_accuracy = accuracy_score(y_success_test, success_pred)
        
        yards_pred = self.yards_model.predict(X_test)
        yards_rmse = np.sqrt(np.mean((y_yards_test - yards_pred) ** 2))
        
        # Feature importance
        feature_names = X.columns
        self.feature_importance['success'] = dict(zip(
            feature_names, 
            self.success_model.feature_importances_
        ))
        self.feature_importance['yards'] = dict(zip(
            feature_names,
            self.yards_model.feature_importances_
        ))
        
        results = {
            'success_accuracy': success_accuracy,
            'yards_rmse': yards_rmse,
            'feature_importance': self.feature_importance
        }
        
        return results
    
    def predict_play_success(self, situation_features: Dict) -> float:
        """Predict success probability for a play situation"""
        
        if not self.success_model:
            return 0.5  # Default probability
        
        # Convert situation to feature vector
        feature_vector = self._situation_to_features(situation_features)
        
        # Get prediction
        prob = self.success_model.predict_proba([feature_vector])[0][1]
        return prob
    
    def predict_expected_yards(self, situation_features: Dict) -> float:
        """Predict expected yards for a play situation"""
        
        if not self.yards_model:
            return 5.0  # Default expected yards
        
        # Convert situation to feature vector
        feature_vector = self._situation_to_features(situation_features)
        
        # Get prediction
        yards = self.yards_model.predict([feature_vector])[0]
        return max(0, yards)  # Ensure non-negative
    
    def _situation_to_features(self, situation: Dict) -> List:
        """Convert game situation to model feature vector"""
        
        # Create feature vector matching training data
        features = [
            situation.get('down', 1),
            situation.get('distance', 10),
            situation.get('field_position', 50),
            situation.get('quarter', 1),
            situation.get('time_remaining', 900),
            situation.get('score_differential', 0),
            self.encoders['play_type'].transform([situation.get('play_type', 'run_outside')])[0],
            self.encoders['formation'].transform([situation.get('formation', 'singleback')])[0],
            int(situation.get('field_position', 50) <= 20),  # red_zone
            int(situation.get('time_remaining', 900) <= 120),  # two_minute
            int(situation.get('distance', 10) >= 10),  # long_distance
            int(situation.get('distance', 10) <= 3),  # short_distance
            int(situation.get('score_differential', 0) < 0),  # trailing
            int(situation.get('score_differential', 0) > 7),  # leading
        ]
        
        return features
    
    def analyze_play_tendencies(self, df: pd.DataFrame) -> Dict:
        """Analyze 49ers play tendencies by situation"""
        
        analysis = {}
        
        # Success rates by down
        analysis['success_by_down'] = df.groupby('down')['success'].mean().to_dict()
        
        # Success rates by play type
        analysis['success_by_play_type'] = df.groupby('play_type')['success'].mean().to_dict()
        
        # Average yards by play type
        analysis['avg_yards_by_play_type'] = df.groupby('play_type')['yards_gained'].mean().to_dict()
        
        # Play type usage by down
        analysis['play_usage_by_down'] = df.groupby(['down', 'play_type']).size().unstack(fill_value=0)
        analysis['play_usage_by_down'] = analysis['play_usage_by_down'].div(
            analysis['play_usage_by_down'].sum(axis=1), axis=0
        ).to_dict()
        
        # Red zone analysis
        red_zone_df = df[df['field_position'] <= 20]
        if not red_zone_df.empty:
            analysis['red_zone_success'] = red_zone_df.groupby('play_type')['success'].mean().to_dict()
            analysis['red_zone_usage'] = red_zone_df['play_type'].value_counts(normalize=True).to_dict()
        
        return analysis
    
    def generate_insights(self, df: pd.DataFrame, analysis: Dict) -> List[str]:
        """Generate actionable insights from data analysis"""
        
        insights = []
        
        # Best performing plays
        best_plays = sorted(analysis['success_by_play_type'].items(), 
                          key=lambda x: x[1], reverse=True)[:3]
        insights.append(f"Most successful play types: {', '.join([play for play, _ in best_plays])}")
        
        # Down-specific insights
        down_success = analysis['success_by_down']
        worst_down = min(down_success, key=down_success.get)
        insights.append(f"Lowest success rate on {worst_down} down ({down_success[worst_down]:.1%})")
        
        # Yardage analysis
        best_yardage_plays = sorted(analysis['avg_yards_by_play_type'].items(),
                                  key=lambda x: x[1], reverse=True)[:2]
        insights.append(f"Highest yardage plays: {', '.join([play for play, _ in best_yardage_plays])}")
        
        # Red zone insights
        if 'red_zone_success' in analysis:
            red_zone_best = max(analysis['red_zone_success'], key=analysis['red_zone_success'].get)
            insights.append(f"Most effective red zone play: {red_zone_best}")
        
        return insights
    
    def save_models(self, filepath: str):
        """Save trained models to disk"""
        model_data = {
            'success_model': self.success_model,
            'yards_model': self.yards_model,
            'encoders': self.encoders,
            'feature_importance': self.feature_importance
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
    
    def load_models(self, filepath: str):
        """Load trained models from disk"""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.success_model = model_data['success_model']
        self.yards_model = model_data['yards_model']
        self.encoders = model_data['encoders']
        self.feature_importance = model_data['feature_importance']
    
    def create_visualizations(self, df: pd.DataFrame, analysis: Dict):
        """Create visualizations of play analysis"""
        
        # Set up the plotting style
        plt.style.use('seaborn-v0_8')
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('49ers Play Analysis Dashboard', fontsize=16, fontweight='bold')
        
        # Success rate by down
        downs = list(analysis['success_by_down'].keys())
        success_rates = [analysis['success_by_down'][d] for d in downs]
        
        axes[0, 0].bar(downs, success_rates, color=['#AA0000', '#B3995D', '#AA0000', '#B3995D'])
        axes[0, 0].set_title('Success Rate by Down')
        axes[0, 0].set_xlabel('Down')
        axes[0, 0].set_ylabel('Success Rate')
        axes[0, 0].set_ylim(0, 1)
        
        # Average yards by play type
        play_types = list(analysis['avg_yards_by_play_type'].keys())
        avg_yards = [analysis['avg_yards_by_play_type'][pt] for pt in play_types]
        
        axes[0, 1].barh(play_types, avg_yards, color='#B3995D')
        axes[0, 1].set_title('Average Yards by Play Type')
        axes[0, 1].set_xlabel('Average Yards')
        
        # Success rate by play type
        success_by_play = [analysis['success_by_play_type'][pt] for pt in play_types]
        
        axes[1, 0].barh(play_types, success_by_play, color='#AA0000')
        axes[1, 0].set_title('Success Rate by Play Type')
        axes[1, 0].set_xlabel('Success Rate')
        axes[1, 0].set_xlim(0, 1)
        
        # Play distribution
        play_counts = df['play_type'].value_counts()
        axes[1, 1].pie(play_counts.values, labels=play_counts.index, autopct='%1.1f%%',
                      colors=plt.cm.Set3.colors)
        axes[1, 1].set_title('Play Type Distribution')
        
        plt.tight_layout()
        plt.savefig('niners_play_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()

if __name__ == "__main__":
    # Example usage
    analyzer = NinersDataAnalyzer()
    
    # Load/generate data
    df = analyzer.load_historical_data()
    print(f"Loaded {len(df)} plays")
    
    # Train models
    results = analyzer.train_models(df)
    print(f"Success Model Accuracy: {results['success_accuracy']:.3f}")
    print(f"Yards Model RMSE: {results['yards_rmse']:.3f}")
    
    # Analyze tendencies
    analysis = analyzer.analyze_play_tendencies(df)
    
    # Generate insights
    insights = analyzer.generate_insights(df, analysis)
    print("\nKey Insights:")
    for insight in insights:
        print(f"- {insight}")
    
    # Create visualizations
    analyzer.create_visualizations(df, analysis)
    
    # Save models
    analyzer.save_models('niners_models.pkl')
    print("\nModels saved successfully!")