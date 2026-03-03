import ast
import shutil
import os
import importlib.util

class Bouncer:
    def verify_syntax(self, file_path):
        """Checks if the python file has valid syntax and passes security checks."""
        try:
            with open(file_path, 'r') as f:
                source = f.read()
            tree = ast.parse(source)
            
            if not self.check_security(tree):
                return False
                
            return True
        except SyntaxError as e:
            print(f"Syntax Error in {file_path}: {e}")
            return False

    def check_security(self, tree):
        """
        Scans AST for banned usage (file I/O, dangerous imports).
        """
        for node in ast.walk(tree):
            # 1. Imports
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                if isinstance(node, ast.Import):
                    names = [n.name for n in node.names]
                else:
                    names = [node.module]
                
                for name in names:
                    # Whitelist Safe Libraries (Explicit Override)
                    if name in ['xgboost', 'xgb', 'pandas', 'numpy', 'random']:
                        continue

                    # Blacklist Checks
                    banned_list = ['os', 'sys', 'subprocess', 'shutil', 'pickle', 'importlib']
                    for banned in banned_list:
                        if name == banned or name.startswith(banned + '.'):
                             print(f"Security Violation: Import '{name}' is banned.")
                             return False
            
            # 2. Function Calls (open, eval, exec)
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    if node.func.id in ['open', 'eval', 'exec', 'globals', 'locals']:
                        print(f"Security Violation: Function '{node.func.id}' is banned.")
                        return False
                
                # 3. Attribute Access (read_csv, to_csv)
                if isinstance(node.func, ast.Attribute):
                    if node.func.attr in ['read_csv', 'to_csv', 'read_excel', 'to_pickle']:
                        print(f"Security Violation: Method '{node.func.attr}' is banned.")
                        return False
        return True
            
    def dry_run(self, file_path):
        """
        Attempts to load the module and instantiate the class 
        to ensure no import errors or immediate runtime crashes.
        """
        try:
            # Dynamic import
            spec = importlib.util.spec_from_file_location("candidate_module", file_path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            
            # Find the class that inherits from BaseModel
            import inspect
            from models.base_model import BaseModel
            
            ModelClass = None
            for name, obj in inspect.getmembers(module):
                # Validations:
                # 1. Must be a class
                # 2. Must not be the imported BaseModel (if present)
                # 3. Must have a 'predict' method (Duck Typing > Strict Inheritance)
                if inspect.isclass(obj) and name != "BaseModel":
                    if hasattr(obj, 'predict') and callable(getattr(obj, 'predict')):
                        ModelClass = obj
                        print(f"Bouncer: Found valid model class '{name}'")
                        break
            
            if not ModelClass:
                print(f"Bouncer Error: No valid class with 'predict' method found in {file_path}")
                # Debug info
                print("Classes found:", [n for n, o in inspect.getmembers(module) if inspect.isclass(o)])
                return False

            # Try to start the class
            model_instance = ModelClass()
            return True
        except Exception as e:
            print(f"Dry Run Crashed: {e}")
            return False

    def promote_candidate(self, candidate_path, target_path):
        """Overwrites the target with the candidate, archiving the old one first."""
        try:
            # Archive the current champion if it exists
            if os.path.exists(target_path):
                import time
                timestamp = int(time.time())
                filename = os.path.basename(target_path)
                archive_name = f"{filename.replace('.py', '')}_{timestamp}.py"
                archive_path = os.path.join('archive', archive_name)
                
                shutil.copy(target_path, archive_path)
                print(f"Archived previous champion to {archive_path}")

            shutil.copy(candidate_path, target_path)
            print(f"Promoted {candidate_path} to {target_path}")
            return True
        except Exception as e:
            print(f"Promotion Failed: {e}")
            return False
