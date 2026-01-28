# San Francisco 49ers Playcalling Engine
## Advanced Analytics & Play Recommendations

**Gold Rush Analytics - Better Playcalling Through Data**

## Overview
This project recommends play concepts based on game situation, opponent context, and model-based outcomes specifically tailored for the San Francisco 49ers offensive philosophy. It is designed to surface the best call and explain why it wins, incorporating the 49ers' zone-blocking scheme, play-action concepts, and Kyle Shanahan's offensive system.

## How It Works
The engine uses two core models:
1. **Success Probability Model**: Predicts play success based on 49ers historical performance
2. **Expected Yards Model**: Estimates yardage outcomes for each play type

A policy layer blends these scores based on:
- Game context (down, distance, clock, score)
- Field position and weather conditions
- Opponent defensive tendencies
- 49ers personnel groupings and formations

## 49ers-Specific Features
- **Zone Blocking Concepts**: Optimizes run play selection based on gap schemes
- **Play-Action Integration**: Leverages 49ers' strong running game for PA success
- **Motion and Misdirection**: Incorporates pre-snap motion analytics
- **Red Zone Specialization**: Focuses on 49ers' red zone efficiency
- **Situational Packages**: Third down, two-minute drill, and goal line scenarios

## Success Definition (49ers Optimized)
- **1st down**: Gain at least 40% of yards to go (optimize for 2nd and manageable)
- **2nd down**: Gain at least 60% of yards to go (set up favorable 3rd down)
- **3rd/4th down**: Convert the full distance (maintain drives)

## Installation & Setup
```bash
pip install -r requirements.txt
python setup.py
```

## Usage
```python
from niners_playcaller import PlaycallEngine

engine = PlaycallEngine()
recommendation = engine.recommend_play(
    down=2, 
    distance=7, 
    field_position=35,
    time_remaining=420,
    score_differential=-3
)
```

## Data Sources
- NFL Play-by-Play Data (2018-2024)
- 49ers Formation Tendencies
- Opponent Defensive Analytics
- Weather and Field Conditions

## Limitations
True NFL play calls are proprietary. This version relies on public data and focuses on:
- Play concepts rather than specific named plays
- Formation tendencies and personnel groupings
- Down and distance optimization
- Game situation awareness

*Built for the Faithful - Go Niners!*