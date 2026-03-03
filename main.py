import os
from dotenv import load_dotenv
from mission_control import MissionControl

def main():
    load_dotenv()
    print("Initializing Self-Evolving Lottery System...")
    
    # Initialize Mission Control
    mc = MissionControl()
    
    # Get iterations from .env, default to 10
    iterations = int(os.getenv('EVOLUTION_ITERATIONS', 10))
    print(f"Global Evolution Setting: {iterations} iterations per model.")
    
    # --- PHASE 1: LOGIC GEMINI (NUMBER PREDICTION) ---
    # DISABLED: User requested full pivot to Range Prediction
    # print("Starting Evolution for 'logic_gemini.py'...")
    # mc.evolve(model_name='logic_gemini.py', iterations=iterations)
    
    # --- PHASE 2: LOGIC XGBOOST (RANGE PREDICTION) ---
    print("Starting Evolution for 'logic_xgboost.py' (RANGE MASKS)...")
    mc.evolve(model_name='logic_xgboost.py', iterations=iterations)
    
    print("\nSystem Check Complete.")

if __name__ == '__main__':
    main()
