import pandas as pd
import os
import argparse

HISTORY_FILE = 'evolution_history.csv'

def load_history():
    if not os.path.exists(HISTORY_FILE):
        print("No history file found. Run 'main.py' first.")
        return None
    try:
        df = pd.read_csv(HISTORY_FILE)
        return df
    except Exception as e:
        print(f"Error reading history: {e}")
        return None

def show_top_winners(df):
    print("\n=== 🏆 Top 3 Best Performing Models ===")
    if df.empty:
        print("No data available.")
        return

    # Filter for valid scores (ignore crashes)
    valid = df[df['Score'] > 0].copy()
    if valid.empty:
        print("No valid scores yet.")
        return

    # Sort by Score desc
    top = valid.sort_values(by='Score', ascending=False).head(3)
    
    rank = 1
    for _, row in top.iterrows():
        model = row['Model']
        score = row['Score']
        timestamp = row['Timestamp']
        
        # Find the relevant baseline (most recent Baseline for this model before this timestamp)
        # Convert timestamp strings to datetime if needed, or just rely on row ordering if CSV is appended
        # Assuming CSV is chronological
        
        # Get all records for this model before this run
        past_records = df[(df['Model'] == model) & (df.index < row.name)]
        
        # Find last 'Baseline' status
        baselines = past_records[past_records['Status'] == 'Baseline']
        
        if not baselines.empty:
            base_score = baselines.iloc[-1]['Score']
            improvement = score - base_score
            imp_str = f"+{improvement}" if improvement >= 0 else f"{improvement}"
        else:
            base_score = "N/A"
            imp_str = "?"

        print(f"{rank}. {model} | Score: {score} | Improvement: {imp_str} (vs Baseline {base_score})")
        print(f"   (Date: {timestamp}, Iteration: {row['Iteration']}, Status: {row['Status']})")
        rank += 1


def analyze_progress(df):
    print("\n=== 📈 Evolution Progress ===")
    if df.empty:
        return

    for model in df['Model'].unique():
        print(f"\nModel: {model}")
        model_data = df[df['Model'] == model].sort_values(by='Timestamp')
        
        # Calculate improvement
        baseline = model_data.iloc[0]['Score'] if not model_data.empty else 0
        current = model_data['Score'].max()
        
        print(f"  Starts: {baseline}")
        print(f"  Best  : {current}")
        print(f"  Gain  : {current - baseline}")
        
        # Show recent promotions
        promotions = model_data[model_data['Status'] == 'Promoted']
        if not promotions.empty:
            print(f"  Promotions ({len(promotions)}):")
            for _, row in promotions.tail(5).iterrows():
                print(f"    - Iter {row['Iteration']}: Score {row['Score']} ({row['Timestamp']})")
        else:
            print("  No promotions yet.")


def plot_ascii_trend(df, model_name=None):
    print(f"\n=== 📊 Score Trend ({model_name if model_name else 'All'}) ===")
    if df.empty: return

    if model_name:
        data = df[df['Model'] == model_name].copy()
    else:
        data = df.copy()

    if data.empty:
        print(f"No data for model {model_name}")
        return

    data['Score'] = pd.to_numeric(data['Score'], errors='coerce').fillna(0)
    scores = data['Score'].values
    if len(scores) == 0: return

    min_s, max_s = min(scores), max(scores)
    max_s = max(max_s, 1) # avoid div by zero
    width = 50
    
    print(f"Min: {min_s}, Max: {max_s}")

    # Binning if too many points? Just tail 20 for now
    recent = data.tail(20)
    for _, row in recent.iterrows():
        score = row['Score']
        # Normalize to width
        bar_len = int((score / max_s) * width)
        bar = '█' * bar_len
        print(f"{row['Iteration']:3} | {score:4.0f} | {bar}")

def compare_last_change(model_name):
    print(f"\n=== 🔍 Code Comparison: {model_name} ===")
    import glob
    import difflib
    
    current_path = os.path.join('models', model_name)
    if not os.path.exists(current_path):
        print(f"Current model {current_path} not found.")
        return

    # Find latest archive
    archives = glob.glob(os.path.join('archive', f"{model_name.replace('.py','')}*.py"))
    if not archives:
        print("No archived versions found to compare.")
        return
        
    latest_archive = max(archives, key=os.path.getctime)
    print(f"Comparing current vs {os.path.basename(latest_archive)}")
    
    with open(current_path, 'r') as f: current_lines = f.readlines()
    with open(latest_archive, 'r') as f: archive_lines = f.readlines()
    
    diff = difflib.unified_diff(archive_lines, current_lines, fromfile='Archive', tofile='Current', lineterm='')
    
    for line in diff:
        if line.startswith('+'):
            print(f"\033[92m{line}\033[0m") # Green
        elif line.startswith('-'):
            print(f"\033[91m{line}\033[0m") # Red
        else:
            print(line)

def main():
    parser = argparse.ArgumentParser(description="Analyze Lottery Evolution Results")
    parser.add_argument('--tail', type=int, default=10, help="Show last N entries")
    parser.add_argument('--plot', type=str, help="Plot trend for specific model (e.g. logic_gemini.py)")
    parser.add_argument('--compare', type=str, help="Compare current code of model with latest archive")
    args = parser.parse_args()
    
    df = load_history()
    
    if args.compare:
        compare_last_change(args.compare)
        return

    if df is not None:
        if args.plot:
            plot_ascii_trend(df, args.plot)
        else:
            show_top_winners(df)
            # analyze_progress(df) # Optional: keep or remove. User asked for top 3 specifically.
            
            print(f"\n=== 📝 Last {args.tail} Log Entries ===")
            print(df.tail(args.tail)[['Timestamp', 'Model', 'Iteration', 'Status']].to_string(index=False))

if __name__ == "__main__":
    main()
