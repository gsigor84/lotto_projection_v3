import os
import logging
from arena import Arena
from mirage import MirageGuard
from bouncer import Bouncer
# LLM Client import would go here (e.g., openai, google-generativeai)

class MissionControl:
    def __init__(self):
        self.arena = Arena()
        self.mirage = MirageGuard()
        self.bouncer = Bouncer()
        
        # Setup Logger
        logging.basicConfig(
            filename='evolution.log', 
            level=logging.INFO,
            format='%(asctime)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        # Also print to console
        console = logging.StreamHandler()
        console.setLevel(logging.INFO)
        formatter = logging.Formatter('%(message)s')
        console.setFormatter(formatter)
        logging.getLogger('').addHandler(console)
        self.log = logging.info
        
        # Setup CSV History
        self.history_file = 'evolution_history.csv'
        if not os.path.exists(self.history_file):
            with open(self.history_file, 'w') as f:
                f.write("Timestamp,Model,Iteration,Score,Avg_Matches,Status\n")

    def save_history(self, model, iteration, score, avg, status):
        import time
        from datetime import datetime
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        with open(self.history_file, 'a') as f:
            f.write(f"{timestamp},{model},{iteration},{score},{avg},{status}\n")
        
    def read_model_code(self, model_path):
        with open(model_path, 'r') as f:
            return f.read()
            
    def call_llm_optimizer(self, current_code, failure_report, memory_context=[]):
        from openai import OpenAI
        from dotenv import load_dotenv
        
        load_dotenv()
        client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
        model = os.getenv('OPENAI_MODEL', 'gpt-4')

        self.log(f">>> Calling {model} to Optimize Strategy...")
        
        # Format memory to show recent failures  
        memory_log = "\n".join(memory_context) if memory_context else "None"  

        prompt = f"""  
        You are an Expert Python Data Scientist optimizing a RANGE PREDICTION MODEL (XGBoost Gatekeeper).  
          
        === MISSION CONTEXT ===  
        Current Score: Pattern Accuracy (0-6).
        GOAL: Predict strictly the STRUCTURE of the draw (which ranges are Active/Empty).
        
        **STRATEGY HINT:** 
        The Baseline (Score ~3.8) likely comes from predicting [1, 1, 1, 1, 1, 1].
        To BEAT the baseline, you must successfully ID valid ZEROs (Empty Ranges).
        A perfect score of 6 requires knowing exactly which ~2 ranges will be empty.
          
        === YOUR ASSIGNMENT: OPTIMIZE THE GATEKEEPER ===
        You must rewrite the `predict` function (and `train` if needed) to output a BINARY MASK.
          
        1. **Ranges:** 1-10, 11-20, 21-30, 31-40, 41-50, 51-59.
        2. **Input:** `history` DataFrame with N1...N6.
        3. **Output:** A list of exactly 6 integers (0 or 1).
           - 1 = This range contains at least one number.
           - 0 = This range is empty.
           - Example: [1, 0, 1, 1, 0, 1]
  
        === CRITICAL CODING RULES ===  
        1. **Imports**: You MUST use `import xgboost as xgb`.
        2. **Safety**: Wrap logic in try/except. Returns `[1,1,1,1,1,1]` on error.
        3. **Constraints**: 
           - DO NOT output lotto numbers (e.g. [5, 12, 45]).
           - OUTPUT ONLY THE MASK (e.g. [1, 0, 1, 0, 1, 1]).
  
        === MEMORY (AVOID THESE ERRORS) ===  
        {memory_log}  
          
        === CURRENT CODE ===  
        ```python  
        {current_code}  
        ```  
        """
        
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "You are a superior coding AI. Write raw python code without markdown formatting."},
                    {"role": "user", "content": prompt}
                ]
            )
            
            new_code = response.choices[0].message.content.strip()
            
            # Basic cleanup if LLM ignores instructions and adds markdown
            if new_code.startswith("```python"):
                new_code = new_code.replace("```python", "").replace("```", "")
            if new_code.startswith("```"):
                new_code = new_code.replace("```", "")
            
            new_code = new_code.strip()
            
            # SELF-HEALING: Ensure Core Imports exist
            if "from models.base_model import BaseModel" not in new_code:
                # Check if it puts it differently
                if "import BaseModel" not in new_code:
                    self.log("Auto-Injecting missing 'BaseModel' import.")
                    new_code = "from models.base_model import BaseModel\n" + new_code

            # Ensure standardized imports for the Ensemble strategy AND XGBoost
            required_imports = [
                "import pandas as pd",
                "import numpy as np", 
                "import random",
                "import itertools",
                "import collections",
                "import xgboost as xgb"  # <--- CRITICAL FIX
            ]
            
            combined_imports = []
            for req in required_imports:
                if req not in new_code:
                    combined_imports.append(req)
                    
            if combined_imports:
                new_code = "\n".join(combined_imports) + "\n" + new_code

            return new_code
            
        except Exception as e:
            self.log(f"LLM Call Failed: {e}")
            return current_code

    def evolve(self, model_name='logic_gemini.py', iterations=1):
        model_path = os.path.join('models', model_name)
        candidate_path = os.path.join('models', 'candidate_' + model_name)
        
        # 1. Baseline Benchmark
        self.log(f"--- Running Baseline for {model_name} ---")
        
        try:
            import importlib
            import inspect
            from models.base_model import BaseModel
            
            # Convert filename to module name: models.logic_xgboost
            module_name = f"models.{model_name.replace('.py', '')}"
            module = importlib.import_module(module_name)
            
            ModelClass = None
            for name, obj in inspect.getmembers(module):
                if inspect.isclass(obj) and issubclass(obj, BaseModel) and obj is not BaseModel:
                    ModelClass = obj
                    break
            
            if not ModelClass:
                self.log(f"Error: No valid BaseModel found in {model_name}")
                return

            result = self.arena.backtest(ModelClass, start_year=2020, end_year=2021)
            if isinstance(result, int) and result == -1:
                self.log("Baseline Model Crashed during Backtest.")
                self.save_history(model_name, 0, 0, 0, "Baseline Crash")
                return

            total_score, avg_score = result
            self.log(f"Baseline Score: {total_score} (Avg: {avg_score})")
            self.save_history(model_name, 0, total_score, avg_score, "Baseline")
            
            best_score = total_score
            
        except ImportError as e:
            self.log(f"Failed to import baseline model {model_name}: {e}")
            return
        except Exception as e:
            self.log(f"Baseline Crash: {e}")
            return
        
        last_error = None
        memory = [] # Active Memory buffer
        
        for i in range(iterations):
            self.log(f"\n--- Iteration {i+1}/{iterations} ---")
            
            # 2. Get Code & Failure Report
            current_code = self.read_model_code(model_path)
            if last_error:
                report = f"Previous attempt crashed with error: {last_error}. Fix this error."
                self.log(f"Feedback to LLM: {report}")
            else:
                report = f"Score: {best_score}. Goal: Maximize matches."
            
            # Reset error for this run
            last_error = None
            
            # 3. Mutate (LLM Call)
            # Pass the memory (last 5 attempts) to prevent repetition
            new_code = self.call_llm_optimizer(current_code, report, memory_context=memory[-5:])
            
            # 4. Save Candidate
            with open(candidate_path, 'w') as f:
                f.write(new_code)
                
            # 5. Bouncer Check
            if not self.bouncer.verify_syntax(candidate_path):
                self.log("Bouncer: Syntax Error. Reverting.")
                self.save_history(model_name, i+1, 0, 0, "Syntax Error")
                memory.append(f"Iteration {i+1}: FAILED - Syntax Error")
                continue
                
            if not self.bouncer.dry_run(candidate_path):
                self.log("Bouncer: Runtime Crash. Reverting.")
                last_error = "Runtime Crash during import/init (Bouncer)."
                self.save_history(model_name, i+1, 0, 0, "Bouncer Crash")
                memory.append(f"Iteration {i+1}: FAILED - Runtime Crash (Bouncer)")
                continue
                
            # 6. Arena Re-Test
            self.log("Candidate passed Bouncer. Analyzing performance...")
            
            try:
                # Dynamic import of the candidate file
                import importlib
                spec = importlib.util.spec_from_file_location("candidate_model", candidate_path)
                candidate_module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(candidate_module)
                
                # Assuming the class name is still LogicGemini (or whatever matches the expected interface)
                # We need to find the class that inherits from BaseModel
                import inspect
                from models.base_model import BaseModel
                
                CandidateClass = None
                for name, obj in inspect.getmembers(candidate_module):
                    # Validations (Same as Bouncer):
                    if inspect.isclass(obj) and name != "BaseModel":
                        if hasattr(obj, 'predict') and callable(getattr(obj, 'predict')):
                            CandidateClass = obj
                            break
                
                if not CandidateClass:
                    self.log("Candidate has no valid BaseModel class (predict method missing). Reverting.")
                    memory.append(f"Iteration {i+1}: FAILED - No Model Class Found")
                    continue
                    
                result = self.arena.backtest(CandidateClass, start_year=2020, end_year=2021)
                if isinstance(result, int) and result == -1:
                    self.log("Arena Testing Failed (Model Crashed).")
                    last_error = "Model crashed during backtest (Arena)."
                    self.save_history(model_name, i+1, 0, 0, "Arena Crash")
                    memory.append(f"Iteration {i+1}: FAILED - Arena Crash (Runtime Error)")
                    continue
                
                new_score, new_avg = result
                self.log(f"Candidate Score: {new_score} (Avg: {new_avg})")
                
                # 7. Mirage Check — real holdout validation
                mirage = False
                try:
                    holdout_result = self.arena.backtest(CandidateClass, start_year=2021, end_year=2022)
                    if not isinstance(holdout_result, int):
                        _, holdout_avg = holdout_result
                        mirage = self.mirage.detect_mirage(new_avg, holdout_avg)
                        if mirage:
                            self.log(f"Mirage Detected! Train Avg: {new_avg:.2f}, Holdout Avg: {holdout_avg:.2f}")
                except Exception as e:
                    self.log(f"Holdout check failed (skipping mirage): {e}")
                
                if not mirage and new_score > best_score:
                    self.log(f"New Champion! Score: {new_score}")
                    self.bouncer.promote_candidate(candidate_path, model_path)
                    memory.append(f"Iteration {i+1}: SUCCESS - Score improved to {new_score}")
                    best_score = new_score
                    self.save_history(model_name, i+1, new_score, new_avg, "Promoted")
                else:
                    reason = "Mirage" if mirage else f"did not beat {best_score}"
                    self.log(f"Candidate ({new_score}) rejected: {reason}.")
                    status = "Mirage" if mirage else "Rejected"
                    self.save_history(model_name, i+1, new_score, new_avg, status)
                    memory.append(f"Iteration {i+1}: REJECTED - Score {new_score} ({reason})")
                    
            except Exception as e:
                self.log(f"Arena Testing Failed: {e}")
                last_error = f"Exception during Arena execution: {e}"
                memory.append(f"Iteration {i+1}: FAILED - Exception {e}")
