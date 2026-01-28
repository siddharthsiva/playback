#!/usr/bin/env python3
"""
Setup script for San Francisco 49ers Playcalling Engine
"""

import os
import sys
import subprocess

def check_python_version():
    """Ensure Python 3.8+ is being used"""
    if sys.version_info < (3, 8):
        print("Error: Python 3.8 or higher is required")
        return False
    print(f"✓ Python {sys.version.split()[0]} detected")
    return True

def install_requirements():
    """Install required packages"""
    print("Installing required packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✓ All packages installed successfully")
        return True
    except subprocess.CalledProcessError:
        print("Error: Failed to install requirements")
        return False

def create_directories():
    """Create necessary directories"""
    directories = [
        "data",
        "data/historical",
        "data/opponents", 
        "models",
        "notebooks",
        "output",
        "tests"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✓ Created directory: {directory}")

def create_sample_data():
    """Create sample data files"""
    
    # Sample historical 49ers data
    historical_data = """# San Francisco 49ers Historical Play Data
# This file contains sample data for the playcalling engine
# In production, this would be populated with actual NFL data

down,distance,play_type,yards_gained,success,formation,field_position
1,10,run_outside,5,1,singleback,75
1,10,pass_short,8,1,shotgun,45
2,5,run_inside,3,0,i_formation,30
2,7,play_action,12,1,singleback,65
3,4,pass_intermediate,6,1,shotgun,35
3,8,pass_deep,3,0,shotgun,55
4,2,run_power,3,1,heavy,15
"""
    
    with open("data/historical/niners_plays_2023.csv", "w") as f:
        f.write(historical_data)
    
    print("✓ Created sample historical data")

def run_test():
    """Run a quick test of the playcalling engine"""
    print("\nTesting the playcalling engine...")
    
    try:
        from niners_playcaller import NinersPlaycallEngine, create_game_situation
        
        engine = NinersPlaycallEngine()
        
        # Test situation
        situation = create_game_situation(
            down=3,
            distance=6,
            field_position=35,
            time_remaining=300,
            score_differential=0
        )
        
        recommendation = engine.recommend_play(situation)
        
        print(f"✓ Test successful!")
        print(f"  Situation: 3rd and {situation.distance} at opponent {situation.field_position}")
        print(f"  Recommended: {recommendation.play_type.value}")
        print(f"  Success Rate: {recommendation.success_probability:.1%}")
        
        return True
        
    except Exception as e:
        print(f"✗ Test failed: {e}")
        return False

def main():
    """Main setup function"""
    print("🏈 San Francisco 49ers Playcalling Engine Setup")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        return
    
    # Install requirements
    if not install_requirements():
        return
    
    # Create directories
    create_directories()
    
    # Create sample data
    create_sample_data()
    
    # Run test
    if run_test():
        print("\n🎉 Setup completed successfully!")
        print("\nNext steps:")
        print("1. Run: python niners_playcaller.py")
        print("2. Open Jupyter notebook: jupyter notebook")
        print("3. Start web interface: streamlit run dashboard.py")
        print("\nGo Niners! 🔴⚡")
    else:
        print("\n⚠️ Setup completed with warnings. Check the test output above.")

if __name__ == "__main__":
    main()